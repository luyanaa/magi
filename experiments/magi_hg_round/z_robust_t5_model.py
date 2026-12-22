"""Wave-2 Z-Robust-T5 model: dual-scale global InvGamma + local obs Student-t SSM & Section 5.2 audits."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import math
import multiprocessing as mp
import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import gammaln, gammaincinv
from scipy.stats import t as student_t

from . import s2_companion_audit_model as scam
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm


# ---------------------------------------------------------------------------
# 1. Dual-Scale T5 Exact Marginal Likelihood, Path Scoring & Generation
# ---------------------------------------------------------------------------


def _batched_multivariate_t_logpdf(
    e: np.ndarray,
    cov_batch: np.ndarray,
    s_hat: float,
    nu_global: float,
) -> np.ndarray:
    """Exact log t_{nu_global}(e; 0, s_hat * cov_batch[k]) for cov_batch shape (B, D, D)."""
    b_cnt, dim = cov_batch.shape[0], cov_batch.shape[1]
    eye = 1e-12 * np.eye(dim, dtype=np.float64)[None, :, :]
    chols = np.linalg.cholesky(cov_batch + eye)
    diag = np.diagonal(chols, axis1=-2, axis2=-1)
    logdet_base = 2.0 * np.sum(np.log(np.maximum(diag, 1e-18)), axis=-1)
    rhs = np.broadcast_to(e[None, :, None], (b_cnt, dim, 1))
    white = np.linalg.solve(chols, rhs)[:, :, 0] / math.sqrt(max(float(s_hat), 1e-18))
    quad = np.sum(np.square(white), axis=-1)
    log_c = float(
        gammaln(0.5 * (nu_global + float(dim)))
        - gammaln(0.5 * nu_global)
        - 0.5 * float(dim) * math.log(nu_global * math.pi)
    )
    logdet_s = logdet_base + float(dim) * math.log(max(float(s_hat), 1e-18))
    return log_c - 0.5 * logdet_s - 0.5 * (nu_global + float(dim)) * np.log1p(quad / nu_global)


def _score_t5_path(
    err_seq: np.ndarray,
    sigma_lat_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    nu_global_o: float,
    normals: np.ndarray,
    gamma_mc: np.ndarray,
    gamma_es: np.ndarray,
    rng_invgamma: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Score T5 dual-scale path: global Student-t_{nu_global_o} + local Gamma(nu_obs/2) obs scales."""
    e = err_seq.reshape(-1)
    n_h = r_held.shape[0]
    ph = err_seq.shape[0]
    dim = len(e)
    r_diag = np.tile(np.diag(r_held), ph)[None, :]

    inv_lam = np.clip(1.0 / np.maximum(gamma_mc, 1e-6), 1e-6, 1e6)
    diag_add = np.repeat(inv_lam, n_h, axis=1) * r_diag
    cov_batch = np.broadcast_to(sigma_lat_base[None, :, :], (gamma_mc.shape[0], dim, dim)).copy()
    idx = np.arange(dim)
    cov_batch[:, idx, idx] += diag_add
    logp = _batched_multivariate_t_logpdf(e, cov_batch, s_hat_o, nu_global_o)
    nll = float(-rsm._logsumexp_mean(logp) / float(dim))

    l_lat = np.linalg.cholesky(0.5 * (sigma_lat_base + sigma_lat_base.T) + 1e-12 * np.eye(dim, dtype=np.float64))
    n_es = normals.shape[1]
    chi0 = np.clip(rng_invgamma.chisquare(df=nu_global_o, size=(n_es, 1)) / nu_global_o, 1e-6, 1e6)
    chi1 = np.clip(rng_invgamma.chisquare(df=nu_global_o, size=(n_es, 1)) / nu_global_o, 1e-6, 1e6)
    sq_s = math.sqrt(max(float(s_hat_o), 1e-18))
    inv_lam0 = np.clip(1.0 / np.maximum(gamma_es[0], 1e-6), 1e-6, 1e6)
    inv_lam1 = np.clip(1.0 / np.maximum(gamma_es[1], 1e-6), 1e-6, 1e6)
    inv_sq0 = np.sqrt(np.repeat(inv_lam0, n_h, axis=1) * r_diag)
    inv_sq1 = np.sqrt(np.repeat(inv_lam1, n_h, axis=1) * r_diag)

    a_draws = (normals[0] @ l_lat.T + normals[2] * inv_sq0) * (sq_s / np.sqrt(chi0))
    b_draws = (normals[1] @ l_lat.T + normals[3] * inv_sq1) * (sq_s / np.sqrt(chi1))
    es, cov90 = rsm._crn_energy_and_cov90(e, a_draws, b_draws)
    sym = np.concatenate([a_draws, -a_draws], axis=0)
    q95 = np.quantile(np.abs(sym), 0.95, axis=0)
    cov95 = float(np.mean(np.abs(e) <= q95))
    return nll, es, cov90, cov95


def generate_t5_crn(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    mu_h: np.ndarray,
    z0_std: np.ndarray,
    eps_q_std: np.ndarray,
    eps_r_std: np.ndarray,
    extra_rng: np.random.Generator,
    a_post: float,
    b_post: float,
    nu_obs: float,
) -> np.ndarray:
    """Free-run rollout under T5: rollout global s ~ InvGamma(a_post, b_post) and step lam_t ~ Gamma(nu/2)."""
    n_roll, len_s, d = eps_q_std.shape
    n_held = c_held.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)
    l_inf = np.linalg.cholesky(p_inf + 1e-10 * np.eye(d))
    l_q = np.linalg.cholesky(q_sym + 1e-10 * np.eye(d))
    l_r = np.linalg.cholesky(0.5 * (r_held + r_held.T) + 1e-10 * np.eye(n_held))

    g_s = extra_rng.gamma(shape=float(a_post), scale=1.0 / max(float(b_post), 1e-12), size=(n_roll,))
    sq_s = np.sqrt(np.clip(1.0 / np.maximum(g_s, 1e-9), 1e-6, 1e4))
    half_nu = 0.5 * float(nu_obs)
    lam = extra_rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(n_roll, len_s))

    z0 = (z0_std @ l_inf.T) * sq_s[:, None]
    eta = (eps_q_std @ l_q.T) * sq_s[:, None, None]
    eps = (eps_r_std @ l_r.T) * (sq_s[:, None, None] / np.sqrt(np.clip(lam, 1e-6, 1e6))[:, :, None])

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
# 2. Dual-Scale VB & Doubly Rao-Blackwellized Particle Filters
# ---------------------------------------------------------------------------


def _t5_vb_expected_quad_fast(
    c_p_c: np.ndarray,
    r_obs: np.ndarray,
    r_inv: np.ndarray,
    v: np.ndarray,
    lam: float,
    tau_s: float,
) -> float:
    """Exact O(p_t^3) E_{x,s}[s^{-1} (y - Hx)' R^-1 (y - Hx)] = tr(H P_bar_+ H' R^-1) + tau_s e' R^-1 e."""
    s = c_p_c + r_obs / max(float(lam), 1e-9)
    s = 0.5 * (s + s.T)
    s_inv_cpc = np.linalg.solve(s, c_p_c)
    c_pplus_c = c_p_c - c_p_c @ s_inv_cpc
    s_inv_v = np.linalg.solve(s, v)
    e_t = (r_obs @ s_inv_v) / max(float(lam), 1e-9)
    tr_term = max(0.0, float(np.sum(r_inv * c_pplus_c)))
    quad_e = max(0.0, float(e_t @ r_inv @ e_t))
    return tr_term + float(tau_s) * quad_e


def run_t5_vb_filter(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    a0: float,
    nu_obs: float,
    vb_max_iter: int = 15,
    vb_tol: float = 1e-6,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    a_init: float | None = None,
    b_init: float | None = None,
) -> dict[str, np.ndarray]:
    """Dual-scale T5 Variational Bayes filter maintaining scale-free (m, P_bar) & InvGamma(a_t, b_t)."""
    t_len, n_anc = obs_anc.shape
    d = a_m.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    r_inv = np.linalg.inv(r_sym)
    eye_d = np.eye(d, dtype=np.float64)
    ct = c_obs.T

    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()

    a_curr = float(a0) if a_init is None else float(a_init)
    b_curr = float(a0) if b_init is None else float(b_init)

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)
    lam_hist = np.ones(t_len, dtype=np.float64)
    a_hist = np.empty(t_len, dtype=np.float64)
    b_hist = np.empty(t_len, dtype=np.float64)
    s_hat_hist = np.empty(t_len, dtype=np.float64)
    u_hist = np.zeros(t_len, dtype=np.float64)

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_m @ m
            p_minus = 0.5 * ((a_m @ p @ a_m.T + q_sym) + (a_m @ p @ a_m.T + q_sym).T)

        if is_black:
            m = m_minus
            p = p_minus
            lam_t = 1.0
            u_t = 0.0
        else:
            v_t = obs_anc[t] - c_obs @ m_minus
            c_p_c = 0.5 * ((c_obs @ p_minus @ ct) + (c_obs @ p_minus @ ct).T)
            lam = 1.0
            a_new = a_curr + 0.5 * float(n_anc)
            tau_s = a_curr / max(b_curr, 1e-12)
            for _ in range(int(vb_max_iter)):
                eq = _t5_vb_expected_quad_fast(c_p_c, r_sym, r_inv, v_t, lam, tau_s)
                lam_new = (float(nu_obs) + float(n_anc)) / (float(nu_obs) + eq)
                s_tmp = 0.5 * ((c_p_c + r_sym / max(lam_new, 1e-9)) + (c_p_c + r_sym / max(lam_new, 1e-9)).T)
                q_maha = max(0.0, float(v_t @ np.linalg.solve(s_tmp, v_t)))
                b_new = b_curr + 0.5 * q_maha
                tau_new = a_new / max(b_new, 1e-12)
                if abs(lam_new - lam) <= float(vb_tol) * max(1.0, lam) and abs(tau_new - tau_s) <= float(vb_tol) * max(1.0, tau_s):
                    lam = lam_new
                    tau_s = tau_new
                    b_curr_step = b_new
                    break
                lam = lam_new
                tau_s = tau_new
                b_curr_step = b_new

            a_curr = a_new
            b_curr = b_curr_step
            lam_t = float(lam)
            r_eff = r_sym / max(lam_t, 1e-9)
            cp = c_obs @ p_minus
            s_mat = 0.5 * ((cp @ ct + r_eff) + (cp @ ct + r_eff).T)
            k = np.linalg.solve(s_mat, cp).T
            m = m_minus + k @ v_t
            ikc = eye_d - k @ c_obs
            p = 0.5 * ((ikc @ p_minus @ ikc.T + k @ r_eff @ k.T) + (ikc @ p_minus @ ikc.T + k @ r_eff @ k.T).T)
            s_base = 0.5 * ((c_p_c + r_sym) + (c_p_c + r_sym).T)
            s_hat_tmp = b_curr / max(a_curr, 1e-12)
            u_t = math.sqrt(max(0.0, float(v_t @ np.linalg.solve(s_hat_tmp * s_base, v_t)) / float(n_anc)))

        m_hist[t] = m
        p_hist[t] = p
        lam_hist[t] = lam_t
        a_hist[t] = a_curr
        b_hist[t] = b_curr
        s_hat_hist[t] = b_curr / max(a_curr, 1e-12)
        u_hist[t] = u_t

    return {
        "m": m_hist,
        "p": p_hist,
        "scale_factor": lam_hist,
        "a_t": a_hist,
        "b_t": b_hist,
        "s_hat": s_hat_hist,
        "u": u_hist,
    }


def run_t5_rbpf_filter(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    nu_obs: float,
    a0: float = 50.0,
    use_global_scale: bool = True,
    n_particles: int = 64,
    ess_ratio: float = 0.5,
    seed: int = 20261261,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    particle_state_init: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    save_steps: set[int] | None = None,
    return_p_phys: bool = False,
) -> dict:
    """Doubly Rao-Blackwellized particle filter marginalizing x_t & global InvGamma scale s (or s=1 when use_global_scale=False)."""
    rng = np.random.default_rng(seed)
    t_len, n_anc = obs_anc.shape
    d = a_m.shape[0]
    m_p = int(n_particles)
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    r_scalar_iso = float(r_sym[0, 0]) if np.allclose(r_sym, float(r_sym[0, 0]) * np.eye(n_anc, dtype=np.float64)) else None
    eye_d_mat = np.eye(d, dtype=np.float64)
    eye_anc = 1e-12 * np.eye(n_anc, dtype=np.float64)[None, :, :]
    ct = c_obs.T
    at = a_m.T
    half_nu = 0.5 * float(nu_obs)
    steps_to_save = set(save_steps) if save_steps is not None else {449}
    chunk_sz = 128

    if particle_state_init is not None:
        m_part, p_part, a_part, b_part, log_w = (arr.copy() for arr in particle_state_init)
    else:
        p0 = solve_discrete_lyapunov(a_m, q_sym) if p_init is None else p_init
        p0 = 0.5 * (p0 + p0.T)
        m0 = np.zeros(d, dtype=np.float64) if m_init is None else m_init
        m_part = np.broadcast_to(m0[None, :], (m_p, d)).copy()
        p_part = np.broadcast_to(p0[None, :, :], (m_p, d, d)).copy()
        a_part = np.full(m_p, float(a0), dtype=np.float64)
        b_part = np.full(m_p, float(a0), dtype=np.float64)
        log_w = np.full(m_p, -math.log(float(m_p)), dtype=np.float64)

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)
    p_phys_cov_hist = np.empty((t_len, d, d), dtype=np.float64) if return_p_phys else None
    scale_hist = np.ones(t_len, dtype=np.float64)
    a_hist = np.empty(t_len, dtype=np.float64)
    b_hist = np.empty(t_len, dtype=np.float64)
    s_hat_hist = np.ones(t_len, dtype=np.float64)
    ess_hist = np.full(t_len, float(m_p), dtype=np.float64)
    log_marg_lik_step = np.zeros(t_len, dtype=np.float64)
    resample_count = 0
    save_states: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    m_minus = np.empty((m_p, d), dtype=np.float64)
    p_minus = np.empty((m_p, d, d), dtype=np.float64)
    log_lik = np.empty(m_p, dtype=np.float64)
    quad_all = np.empty(m_p, dtype=np.float64)

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        gam_s = np.clip(rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(m_p,)), 1e-6, 1e6)

        if t == 0 and particle_state_init is None and m_init is None and p_init is None:
            np.copyto(m_minus, m_part)
            np.copyto(p_minus, p_part)
        else:
            np.matmul(m_part, at, out=m_minus)
            for s0 in range(0, m_p, chunk_sz):
                s1 = min(s0 + chunk_sz, m_p)
                pm_c = (a_m @ p_part[s0:s1]) @ at + q_sym[None, :, :]
                p_minus[s0:s1] = 0.5 * (pm_c + np.swapaxes(pm_c, -1, -2))

        if is_black:
            np.copyto(m_part, m_minus)
            np.copyto(p_part, p_minus)
            w = np.exp(log_w - float(np.max(log_w)))
            w = w / float(np.sum(w))
            lam_mean = 1.0
            ess = float(1.0 / np.sum(np.square(w)))
        else:
            for s0 in range(0, m_p, chunk_sz):
                s1 = min(s0 + chunk_sz, m_p)
                gam_c = gam_s[s0:s1]
                pm_c = p_minus[s0:s1]
                cp = c_obs @ pm_c
                if r_scalar_iso is not None:
                    s_batch = cp @ ct
                    idx_a = np.arange(n_anc)
                    s_batch[:, idx_a, idx_a] += (r_scalar_iso / gam_c)[:, None]
                else:
                    s_batch = cp @ ct + r_sym[None, :, :] / gam_c[:, None, None]
                s_batch = 0.5 * (s_batch + np.swapaxes(s_batch, -1, -2))
                chols = np.linalg.cholesky(s_batch + eye_anc)
                innov = obs_anc[t][None, :] - m_minus[s0:s1] @ ct

                diag_s = np.diagonal(chols, axis1=-2, axis2=-1)
                logdet = 2.0 * np.sum(np.log(np.maximum(diag_s, 1e-18)), axis=-1)
                white = np.linalg.solve(chols, innov[:, :, None])[:, :, 0]
                quad_c = np.sum(np.square(white), axis=-1)
                quad_all[s0:s1] = quad_c

                if use_global_scale:
                    ap_c = a_part[s0:s1]
                    bp_c = b_part[s0:s1]
                    log_c = gammaln(ap_c + 0.5 * float(n_anc)) - gammaln(ap_c) - 0.5 * float(n_anc) * np.log(2.0 * math.pi * np.maximum(bp_c, 1e-18))
                    log_lik[s0:s1] = log_c - 0.5 * logdet - (ap_c + 0.5 * float(n_anc)) * np.log1p(quad_c / (2.0 * np.maximum(bp_c, 1e-18)))
                else:
                    log_lik[s0:s1] = -0.5 * (float(n_anc) * math.log(2.0 * math.pi) + logdet + quad_c)

                k_t = np.linalg.solve(s_batch, cp)
                k_gain = np.swapaxes(k_t, -1, -2)
                m_part[s0:s1] = m_minus[s0:s1] + np.einsum("pda,pa->pd", k_gain, innov)
                ikc = eye_d_mat[None, :, :] - (k_gain @ c_obs)
                if r_scalar_iso is not None:
                    krkt = (r_scalar_iso / gam_c)[:, None, None] * (k_gain @ np.swapaxes(k_gain, -1, -2))
                else:
                    krkt = (k_gain @ (r_sym[None, :, :] / gam_c[:, None, None])) @ np.swapaxes(k_gain, -1, -2)
                pp_c = (ikc @ pm_c) @ np.swapaxes(ikc, -1, -2) + krkt
                p_part[s0:s1] = 0.5 * (pp_c + np.swapaxes(pp_c, -1, -2))

            if use_global_scale:
                a_part = a_part + 0.5 * float(n_anc)
                b_part = b_part + 0.5 * quad_all

            log_joint = log_w + log_lik
            max_j = float(np.max(log_joint))
            log_marg_lik_step[t] = max_j + math.log(float(np.sum(np.exp(log_joint - max_j))))

            log_w = log_joint - float(np.max(log_joint))
            w = np.exp(log_w)
            w = w / float(np.sum(w))
            log_w = np.log(np.maximum(w, 1e-300))

            lam_mean = float(np.sum(w * gam_s))
            ess = float(1.0 / np.sum(np.square(w)))

            if ess < float(ess_ratio) * float(m_p) and t < t_len - 1:
                idx = rsm._systematic_resample(w, rng)
                m_part = m_part[idx]
                p_part = p_part[idx]
                a_part = a_part[idx]
                b_part = b_part[idx]
                log_w = np.full(m_p, -math.log(float(m_p)), dtype=np.float64)
                w = np.full(m_p, 1.0 / float(m_p), dtype=np.float64)
                resample_count += 1

        m_mix = np.sum(w[:, None] * m_part, axis=0)
        dm = m_part - m_mix[None, :]
        outer_dm_w = (dm * w[:, None]).T @ dm

        a_mix = float(np.sum(w * a_part))
        b_mix = float(np.sum(w * b_part))
        s_hat_mix = float(np.sum(w * (b_part / np.maximum(a_part, 1e-12)))) if use_global_scale else 1.0

        p_wmean = np.tensordot(w, p_part, axes=(0, 0))
        p_bar_mix = p_wmean + outer_dm_w / max(s_hat_mix, 1e-12)
        p_bar_mix = 0.5 * (p_bar_mix + p_bar_mix.T)

        if p_phys_cov_hist is not None:
            if use_global_scale:
                s_var_mult = np.where(a_part > 1.0, b_part / np.maximum(a_part - 1.0, 1e-9), b_part / np.maximum(a_part, 1e-12))
                p_phys = np.tensordot(w * s_var_mult, p_part, axes=(0, 0)) + outer_dm_w
            else:
                p_phys = p_wmean + outer_dm_w
            p_phys_cov_hist[t] = 0.5 * (p_phys + p_phys.T)

        m_hist[t] = m_mix
        p_hist[t] = p_bar_mix
        scale_hist[t] = lam_mean
        a_hist[t] = a_mix
        b_hist[t] = b_mix
        s_hat_hist[t] = s_hat_mix
        ess_hist[t] = ess
        if t in steps_to_save:
            save_states[t] = (m_part.copy(), p_part.copy(), a_part.copy(), b_part.copy(), log_w.copy())

    return {
        "m": m_hist,
        "p": p_hist,
        "p_phys": p_phys_cov_hist,
        "scale_factor": scale_hist,
        "a_t": a_hist,
        "b_t": b_hist,
        "s_hat": s_hat_hist,
        "ess": ess_hist,
        "mean_ess": float(np.mean(ess_hist)),
        "min_ess": float(np.min(ess_hist)),
        "resample_count": float(resample_count),
        "log_marg_lik_total": float(np.sum(log_marg_lik_step)),
        "save_states": save_states,
    }


# ---------------------------------------------------------------------------
# 3. Prefix CV for T5 & Mixture-Density Audit
# ---------------------------------------------------------------------------


def select_t5_hyperparam_cv(
    inner_folds: list[dict],
    st_pre: np.ndarray,
    r_val: float,
    c_obs_aug: np.ndarray,
    c_held_aug: np.ndarray,
    protocol: dict,
) -> tuple[tuple[float, float], dict]:
    """Causal inner-prefix CV over (a0, nu_obs) for dual-scale T5."""
    rcfg = protocol["model"]["robust_t5"]
    cv_cfg = rcfg["inner_cv"]
    n_anc = c_obs_aug.shape[0]
    n_held = c_held_aug.shape[0]
    r_obs = float(r_val) * np.eye(n_anc, dtype=np.float64)
    r_held = float(r_val) * np.eye(n_held, dtype=np.float64)
    vb_iter = int(rcfg["vb_max_iter"])
    vb_tol = float(rcfg["vb_tol"])
    s_mc_in = int(rcfg["path_mc_draws_inner"])
    mc_seed = int(rcfg["path_mc_seed"])

    a0_grid = [float(v) for v in rcfg["t5_a0_grid"]]
    nu_grid = [float(v) for v in rcfg["t5_nu_obs_grid"]]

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
        gap_iv, eval_iv = rsm.zsim._fold_blackout_intervals(tr_end, va_end, cv_cfg)
        ph_val = min(15, max(5, va_end - tr_end - 2))
        _, ca_u = zrhm.path_cov_components(m_f, c_held_aug, ph_val)
        sig_q = zrhm.path_cov_q_block(ca_u, q_f, ph_val)
        orig_p = np.arange(tr_end, max(tr_end + 1, va_end - ph_val), 3, dtype=int)
        orig_p = orig_p[orig_p + ph_val < va_end]
        if len(orig_p) == 0:
            orig_p = np.array([max(tr_end, va_end - ph_val - 1)], dtype=int)

        f_g = rsm.run_gaussian_or_s3_filter(obs_anc, m_f, q_f, c_obs_aug, r_obs, mode="T0")
        bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
        bmask[: gap_iv[1] - gap_iv[0]] = True
        fg_gap = rsm.run_gaussian_or_s3_filter(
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
                "orig_p": orig_p,
                "base_gap_mse": base_gap_mse,
            }
        )

    records = []
    for a0_v in a0_grid:
        for nu_v in nu_grid:
            nlls, gap_mses, base_mses = [], [], []
            for fc in fold_cache:
                ph_val = fc["ph_val"]
                m_f, q_f = fc["m_f"], fc["q_f"]
                obs_anc, st_held, mu_h = fc["obs_anc"], fc["st_held"], fc["mu_h"]
                gap_iv, eval_iv = fc["gap_iv"], fc["eval_iv"]
                ev_len = eval_iv[1] - eval_iv[0]
                f_res = run_t5_vb_filter(obs_anc, m_f, q_f, c_obs_aug, r_obs, a0=a0_v, nu_obs=nu_v, vb_max_iter=vb_iter, vb_tol=vb_tol)
                g_start = int(gap_iv[0]) - 1
                fg_vb = run_t5_vb_filter(
                    obs_anc[gap_iv[0] : eval_iv[1]], m_f, q_f, c_obs_aug, r_obs, a0=a0_v, nu_obs=nu_v,
                    vb_max_iter=vb_iter, vb_tol=vb_tol, blackout_mask=fc["bmask"],
                    m_init=f_res["m"][g_start], p_init=f_res["p"][g_start],
                    a_init=float(f_res["a_t"][g_start]), b_init=float(f_res["b_t"][g_start]),
                )
                gap_pred = mu_h[None, :] + fg_vb["m"][-ev_len:] @ c_held_aug.T
                gap_mses.append(float(np.mean(np.square(st_held[eval_iv[0] : eval_iv[1]] - gap_pred))))
                base_mses.append(fc["base_gap_mse"])

                preds_p = zsm.forecast_rollout(f_res["m"], m_f, c_held_aug, mu_h, fc["orig_p"], range(1, ph_val + 1))
                rng_mc = np.random.default_rng([mc_seed, fc["f_idx"], int(round(a0_v * 10)), int(round(nu_v * 100))])
                half_nu = 0.5 * float(nu_v)
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc_in, ph_val))
                r_diag = np.tile(np.diag(r_held), ph_val)[None, :]
                idx_d = np.arange(ph_val * n_held)
                for k_i, o_t in enumerate(fc["orig_p"]):
                    o_i = int(o_t)
                    mean_seq = np.vstack([preds_p[s][k_i] for s in range(1, ph_val + 1)])
                    err = (st_held[o_i + 1 : o_i + ph_val + 1] - mean_seq).ravel()
                    p_o = f_res["p"][o_i]
                    sig_init_0 = zrhm.path_cov_init_block(fc["ca_u"], p_o, np.zeros_like(r_held), ph_val)
                    sig_lat = 0.5 * ((sig_init_0 + fc["sig_q"]) + (sig_init_0 + fc["sig_q"]).T)
                    inv_lam = np.clip(1.0 / np.maximum(gam_mc, 1e-6), 1e-6, 1e6)
                    cov_b = np.broadcast_to(sig_lat[None, :, :], (s_mc_in, len(err), len(err))).copy()
                    cov_b[:, idx_d, idx_d] += np.repeat(inv_lam, n_held, axis=1) * r_diag
                    logp = _batched_multivariate_t_logpdf(
                        err, cov_b, float(f_res["s_hat"][o_i]), 2.0 * float(f_res["a_t"][o_i])
                    )
                    nlls.append(float(-rsm._logsumexp_mean(logp) / float(len(err))))

            mean_nll = float(np.mean(nlls))
            mean_gap = float(np.mean(gap_mses))
            mean_base = float(np.mean(base_mses))
            gap_ok = mean_gap <= float(cv_cfg["j_est_gap_ratio_cap"]) * mean_base
            records.append(
                {
                    "a0": float(a0_v),
                    "nu_obs": float(nu_v),
                    "val_joint_nll": mean_nll,
                    "val_gap_mse": mean_gap,
                    "base_gap_mse": mean_base,
                    "gap_ok": bool(gap_ok),
                }
            )

    feas = [r for r in records if r["gap_ok"]]
    chosen = min(feas, key=lambda r: r["val_joint_nll"]) if feas else min(records, key=lambda r: (r["val_gap_mse"], r["val_joint_nll"]))
    return (float(chosen["a0"]), float(chosen["nu_obs"])), {
        "selected_a0": float(chosen["a0"]),
        "selected_nu_obs": float(chosen["nu_obs"]),
        "n_feasible": int(len(feas)),
        "records": records,
    }


def _compute_mixture_vs_moment_nll(
    st_held: np.ndarray,
    mu_h: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    save_states: dict,
    orig_p: np.ndarray,
    ph: int,
    nu_obs: float,
    use_global_scale: bool,
    mc_draws: int,
    seed_base: list[int],
    moment_matched_nll: float,
) -> dict[str, float]:
    """Compare full particle-mixture joint path NLL against moment-matched Gaussian-init NLL."""
    _, ca_use = zrhm.path_cov_components(a_m, c_held, ph)
    sig_q_base = zrhm.path_cov_q_block(ca_use, q_m, ph)
    n_h = c_held.shape[0]
    dim = ph * n_h
    phi = np.vstack([ca_use[s] for s in range(1, ph + 1)])
    r_diag = np.tile(np.diag(r_held), ph)[None, :]
    idx_d = np.arange(dim)
    half_nu = 0.5 * float(nu_obs)

    mix_nlls = []
    for o_t in orig_p:
        o_i = int(o_t)
        m_part, p_part, a_part, b_part, log_w = save_states[o_i]
        w = np.exp(log_w - float(np.max(log_w)))
        w = w / float(np.sum(w))
        y_true = st_held[o_i + 1 : o_i + ph + 1].ravel()
        mean_preds = mu_h[None, :] + (m_part @ phi.T).reshape(len(w), ph, n_h)
        errs = y_true[None, :] - mean_preds.reshape(len(w), dim)

        rng_mc = np.random.default_rng(seed_base + [o_i])
        gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(mc_draws, ph))
        inv_lam = np.clip(1.0 / np.maximum(gam_mc, 1e-6), 1e-6, 1e6)
        diag_add = np.repeat(inv_lam, n_h, axis=1) * r_diag  # (mc_draws, dim)

        part_logp = np.empty(len(w), dtype=np.float64)
        for p_idx in range(len(w)):
            sig_lat = 0.5 * ((phi @ p_part[p_idx] @ phi.T + sig_q_base) + (phi @ p_part[p_idx] @ phi.T + sig_q_base).T)
            cov_b = np.broadcast_to(sig_lat[None, :, :], (mc_draws, dim, dim)).copy()
            cov_b[:, idx_d, idx_d] += diag_add
            if use_global_scale:
                s_hat_i = float(b_part[p_idx] / max(a_part[p_idx], 1e-12))
                nu_g_i = 2.0 * float(a_part[p_idx])
                lp = _batched_multivariate_t_logpdf(errs[p_idx], cov_b, s_hat_i, nu_g_i)
            else:
                lp = rsm._batched_gaussian_logpdf(errs[p_idx], cov_b)
            part_logp[p_idx] = rsm._logsumexp_mean(lp)

        log_w_eff = np.log(np.maximum(w, 1e-300)) + part_logp
        m_max = float(np.max(log_w_eff))
        log_mix = m_max + math.log(float(np.sum(np.exp(log_w_eff - m_max))))
        mix_nlls.append(-log_mix / float(dim))

    mix_mean = float(np.mean(mix_nlls))
    return {
        "moment_matched_nll": float(moment_matched_nll),
        "full_mixture_nll": mix_mean,
        "mixture_minus_moment_nll": float(mix_mean - float(moment_matched_nll)),
    }


# ---------------------------------------------------------------------------
# 4. Small-Dim Exact Quadrature Reference Audit (Section 5.2)
# ---------------------------------------------------------------------------


def _exact_t5_one_and_two_step_quadrature(
    y_seq: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    a0: float,
    nu_obs: float,
    use_global_scale: bool,
    n_quad_1d: int = 128,
    n_quad_2d: int = 44,
) -> dict[str, dict]:
    """Deterministic Gauss-Legendre quantile quadrature for exact posterior at t=0 and t=1."""
    d, n_anc = a_m.shape[0], c_obs.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    p0 = solve_discrete_lyapunov(a_m, q_sym)
    p0 = 0.5 * (p0 + p0.T)
    half_nu = 0.5 * float(nu_obs)

    def _gauss_step(m_prev, p_prev, a_prev, b_prev, lam, y_t, is_t0):
        m_m = np.zeros(d) if is_t0 else a_m @ m_prev
        p_m = p0.copy() if is_t0 else 0.5 * ((a_m @ p_prev @ a_m.T + q_sym) + (a_m @ p_prev @ a_m.T + q_sym).T)
        r_e = r_sym / lam
        cp = c_obs @ p_m
        s_mat = 0.5 * ((cp @ c_obs.T + r_e) + (cp @ c_obs.T + r_e).T)
        chol = np.linalg.cholesky(s_mat)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        v = y_t - c_obs @ m_m
        white = np.linalg.solve(chol, v)
        quad = float(np.dot(white, white))
        if use_global_scale:
            log_c = float(gammaln(a_prev + 0.5 * n_anc) - gammaln(a_prev) - 0.5 * n_anc * math.log(2.0 * math.pi * b_prev))
            ll = log_c - 0.5 * logdet - (a_prev + 0.5 * n_anc) * math.log1p(quad / (2.0 * b_prev))
            a_p = a_prev + 0.5 * n_anc
            b_p = b_prev + 0.5 * quad
        else:
            ll = -0.5 * (float(n_anc) * math.log(2.0 * math.pi) + logdet + quad)
            a_p, b_p = a_prev, b_prev
        k = np.linalg.solve(s_mat, cp).T
        m_p = m_m + k @ v
        ikc = np.eye(d) - k @ c_obs
        p_p = 0.5 * ((ikc @ p_m @ ikc.T + k @ r_e @ k.T) + (ikc @ p_m @ ikc.T + k @ r_e @ k.T).T)
        return m_p, p_p, a_p, b_p, ll

    # Step t=0 via 1D GL quantile quadrature
    nodes1, w1 = np.polynomial.legendre.leggauss(n_quad_1d)
    u1 = np.clip(0.5 * (nodes1 + 1.0), 1e-12, 1.0 - 1e-12)
    w1_prob = 0.5 * w1
    lams1 = np.clip(gammaincinv(half_nu, u1) / half_nu, 1e-8, 1e8)
    m0_l, p0_l, a0_l, b0_l, ll0_l = [], [], [], [], []
    for l0 in lams1:
        mp_, pp_, ap_, bp_, ll_ = _gauss_step(None, None, a0, a0, float(l0), y_seq[0], True)
        m0_l.append(mp_); p0_l.append(pp_); a0_l.append(ap_); b0_l.append(bp_); ll0_l.append(ll_)
    lw0 = np.log(w1_prob) + np.array(ll0_l)
    lm0 = float(np.max(lw0)) + math.log(float(np.sum(np.exp(lw0 - float(np.max(lw0))))))
    post_w0 = np.exp(lw0 - lm0)
    m_exact_0 = np.sum(post_w0[:, None] * np.array(m0_l), axis=0)
    cov_exact_0 = np.zeros((d, d), dtype=np.float64)
    for i in range(n_quad_1d):
        s_m = (b0_l[i] / (a0_l[i] - 1.0)) if use_global_scale else 1.0
        dm = m0_l[i] - m_exact_0
        cov_exact_0 += post_w0[i] * (s_m * p0_l[i] + np.outer(dm, dm))

    # Step t=1 via 2D GL quantile quadrature over (lam_0, lam_1)
    nodes2, w2 = np.polynomial.legendre.leggauss(n_quad_2d)
    u2 = np.clip(0.5 * (nodes2 + 1.0), 1e-12, 1.0 - 1e-12)
    w2_prob = 0.5 * w2
    lams2 = np.clip(gammaincinv(half_nu, u2) / half_nu, 1e-8, 1e8)
    m1_l, p1_l, a1_l, b1_l, lw1_l = [], [], [], [], []
    for i0, l0 in enumerate(lams2):
        mp0, pp0, ap0, bp0, ll0 = _gauss_step(None, None, a0, a0, float(l0), y_seq[0], True)
        for i1, l1 in enumerate(lams2):
            mp1, pp1, ap1, bp1, ll1 = _gauss_step(mp0, pp0, ap0, bp0, float(l1), y_seq[1], False)
            m1_l.append(mp1); p1_l.append(pp1); a1_l.append(ap1); b1_l.append(bp1)
            lw1_l.append(math.log(w2_prob[i0] * w2_prob[i1]) + ll0 + ll1)
    lw1_arr = np.array(lw1_l)
    lm1 = float(np.max(lw1_arr)) + math.log(float(np.sum(np.exp(lw1_arr - float(np.max(lw1_arr))))))
    post_w1 = np.exp(lw1_arr - lm1)
    m1_arr = np.array(m1_l)
    m_exact_1 = np.sum(post_w1[:, None] * m1_arr, axis=0)
    cov_exact_1 = np.zeros((d, d), dtype=np.float64)
    for k in range(len(post_w1)):
        s_m = (b1_l[k] / (a1_l[k] - 1.0)) if use_global_scale else 1.0
        dm = m1_arr[k] - m_exact_1
        cov_exact_1 += post_w1[k] * (s_m * p1_l[k] + np.outer(dm, dm))

    return {
        "t0": {"m": m_exact_0, "cov": cov_exact_0, "log_marg_lik": lm0},
        "t1": {"m": m_exact_1, "cov": cov_exact_1, "log_marg_lik": lm1},
    }


def run_small_dim_quadrature_audit() -> dict:
    """Section 5.2 audit: compare RBPF(Mp=64,256,1024,4096) vs exact 1D/2D quadrature on d=4, p=2 model."""
    rng = np.random.default_rng(20261269)
    d, n_anc, t_len = 4, 2, 25
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.25, cap=0.82)
    b = rng.standard_normal((d, d)) * 0.25
    q_m = 0.5 * (b @ b.T) + 0.04 * np.eye(d)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, d - n_anc))])
    r_obs = 0.05 * np.eye(n_anc)
    a0, nu_obs = 4.0, 3.5

    x = np.zeros(d)
    l_q = np.linalg.cholesky(q_m)
    y_obs = np.zeros((t_len, n_anc), dtype=np.float64)
    s_true = 1.4
    for t in range(t_len):
        x = a_m @ x + math.sqrt(s_true) * (l_q @ rng.standard_normal(d))
        lam_t = rng.gamma(shape=0.5 * nu_obs, scale=2.0 / nu_obs)
        y_obs[t] = c_obs @ x + math.sqrt(0.05 * s_true / lam_t) * rng.standard_normal(n_anc)

    out: dict[str, dict] = {}
    for label, use_glob in (("T3_local_obs", False), ("T5_dual_scale", True)):
        ref = _exact_t5_one_and_two_step_quadrature(y_obs[:2], a_m, q_m, c_obs, r_obs, a0, nu_obs, use_glob)
        hi_ref = run_t5_rbpf_filter(y_obs, a_m, q_m, c_obs, r_obs, nu_obs, a0=a0, use_global_scale=use_glob, n_particles=4096, seed=91)
        rows_mp = {}
        for m_p in (64, 256, 1024, 4096):
            errs_m0, errs_c0, errs_m1, errs_c1, errs_m25 = [], [], [], [], []
            for sd in range(4):
                rb = run_t5_rbpf_filter(y_obs, a_m, q_m, c_obs, r_obs, nu_obs, a0=a0, use_global_scale=use_glob, n_particles=m_p, seed=100 * m_p + sd, return_p_phys=True)
                errs_m0.append(float(np.linalg.norm(rb["m"][0] - ref["t0"]["m"])))
                errs_c0.append(float(np.linalg.norm(rb["p_phys"][0] - ref["t0"]["cov"], ord="fro") / max(np.linalg.norm(ref["t0"]["cov"], ord="fro"), 1e-12)))
                errs_m1.append(float(np.linalg.norm(rb["m"][1] - ref["t1"]["m"])))
                errs_c1.append(float(np.linalg.norm(rb["p_phys"][1] - ref["t1"]["cov"], ord="fro") / max(np.linalg.norm(ref["t1"]["cov"], ord="fro"), 1e-12)))
                errs_m25.append(float(np.sqrt(np.mean(np.square(rb["m"] - hi_ref["m"])))))
            rows_mp[str(m_p)] = {
                "t0_mean_l2_err_vs_quad": float(np.mean(errs_m0)),
                "t0_cov_rel_fro_err_vs_quad": float(np.mean(errs_c0)),
                "t1_mean_l2_err_vs_quad": float(np.mean(errs_m1)),
                "t1_cov_rel_fro_err_vs_quad": float(np.mean(errs_c1)),
                "t25_traj_rmse_vs_4096": float(np.mean(errs_m25)),
            }
        out[label] = rows_mp
    return out


# ---------------------------------------------------------------------------
# 5. Unified Regime Evaluator & Pipelined Runner
# ---------------------------------------------------------------------------


def _evaluate_t5_regime(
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
    eps_q_std_gen: np.ndarray,
    eps_r_std_gen: np.ndarray,
    extra_gen_rng: np.random.Generator,
    protocol: dict,
    param_tuple: tuple[float, float],
    b_budget: int,
    f_idx: int,
    t0_cache: dict | None = None,
    t2_cache: dict | None = None,
) -> tuple[dict[str, float], dict]:
    """Evaluate one Z-Robust-T5 regime cleanly."""
    n_anc = c_obs.shape[0]
    n_held = c_held.shape[0]
    st_held = st[:, n_anc:]
    rcfg = protocol["model"]["robust_t5"]
    s3_c = float(rcfg["t1_frozen_s3_cfg"]["c"])
    vb_iter = int(rcfg["vb_max_iter"])
    vb_tol = float(rcfg["vb_tol"])
    m_p = int(rcfg["rbpf_particles"])
    ess_ratio = float(rcfg["rbpf_ess_threshold_ratio"])
    # Keep T0..T3 seeds identical to Wave 1 Z-Robust-SSM where appropriate; distinct seeds for T5 variants
    reg_list = list(protocol["regimes"])
    r_idx = reg_list.index(regime)
    rbpf_seed = int(rcfg["rbpf_seed"]) + 1000 * f_idx + b_budget + 100 * r_idx
    s_mc_out = int(rcfg["path_mc_draws_outer"])
    mc_seed = (
        (20261252 + 1000 * f_idx + b_budget)
        if regime in ("T2", "T3_VB", "T3_RBPF")
        else (int(rcfg["path_mc_seed"]) + 1000 * f_idx + b_budget + 100 * r_idx)
    )

    bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
    bmask[: gap_iv[1] - gap_iv[0]] = True
    n_steps_gap = int(eval_iv[1]) - int(gap_iv[0])
    n_steps_rec = int(eval_iv[1]) - int(eval_iv[0])

    rbpf_diag: dict[str, float] = {}
    t_filt0 = time.perf_counter()
    a0_p, nu_p = float(param_tuple[0]), float(param_tuple[1])
    law = protocol["regime_taxonomy"][regime]["probabilistic_model"]

    if regime == "T0":
        f_cont = rsm.run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T0")
        f_gap = rsm.run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T0",
            blackout_mask=bmask, m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
    elif regime == "TG":
        # Identical filter posterior & gap trajectories as T0/T2
        f_cont = t2_cache["f_cont"]
        f_gap = t2_cache["f_gap"]
    elif regime == "T1_online":
        f_cont = rsm.run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T1", s3_c=s3_c)
        f_gap = rsm.run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T1", s3_c=s3_c,
            blackout_mask=bmask, m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
    elif regime == "T2":
        f_cont = rsm.run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T2", a0_t2=a0_p)
        f_gap = rsm.run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T2",
            blackout_mask=bmask, m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1], a0_t2=a0_p,
        )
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
    elif regime == "T3_VB":
        f_cont = rsm.run_vb_student_t_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T3", nu=nu_p, vb_max_iter=vb_iter, vb_tol=vb_tol)
        f_gap = rsm.run_vb_student_t_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T3", nu=nu_p,
            vb_max_iter=vb_iter, vb_tol=vb_tol, blackout_mask=bmask,
            m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
    elif regime == "T3_RBPF":
        rbpf_seed_t3 = 20261251 + 1000 * f_idx + b_budget
        f_cont = rsm.run_rbpf_student_t_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T3", nu=nu_p, n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed_t3)
        f_gap = rsm.run_rbpf_student_t_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T3", nu=nu_p,
            n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed_t3 + 99,
            blackout_mask=bmask, particle_state_init=f_cont["save_states"][gap_iv[0] - 1],
        )
        u_vec = np.zeros(obs_anc_all.shape[0], dtype=np.float64)
        for t_i in range(1, obs_anc_all.shape[0]):
            m_pr = a_m @ f_cont["m"][t_i - 1]
            p_pr = a_m @ f_cont["p"][t_i - 1] @ a_m.T + q_m
            s_pr = 0.5 * ((c_obs @ p_pr @ c_obs.T + r_obs) + (c_obs @ p_pr @ c_obs.T + r_obs).T)
            v_i = obs_anc_all[t_i] - c_obs @ m_pr
            u_vec[t_i] = math.sqrt(max(0.0, float(v_i @ np.linalg.solve(s_pr, v_i)) / float(n_anc)))
        f_cont["u"] = u_vec
        rbpf_diag = {"rbpf_mean_ess": float(f_cont["mean_ess"]), "rbpf_min_ess": float(f_cont["min_ess"]), "rbpf_resample_count": float(f_cont["resample_count"])}
    elif regime in ("T5_VB", "T5_Frozen_LOO_VB"):
        f_cont = run_t5_vb_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, a0=a0_p, nu_obs=nu_p, vb_max_iter=vb_iter, vb_tol=vb_tol)
        g_s = gap_iv[0] - 1
        f_gap = run_t5_vb_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, a0=a0_p, nu_obs=nu_p,
            vb_max_iter=vb_iter, vb_tol=vb_tol, blackout_mask=bmask,
            m_init=f_cont["m"][g_s], p_init=f_cont["p"][g_s], a_init=float(f_cont["a_t"][g_s]), b_init=float(f_cont["b_t"][g_s]),
        )
    elif regime in ("T5_RBPF", "T5_Frozen_LOO_RBPF", "T5_Tier0_RBPF"):
        f_cont = run_t5_rbpf_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, nu_obs=nu_p, a0=a0_p, use_global_scale=True, n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed)
        f_gap = run_t5_rbpf_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, nu_obs=nu_p, a0=a0_p, use_global_scale=True,
            n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed + 99,
            blackout_mask=bmask, particle_state_init=f_cont["save_states"][gap_iv[0] - 1],
        )
        u_vec = np.zeros(obs_anc_all.shape[0], dtype=np.float64)
        for t_i in range(1, obs_anc_all.shape[0]):
            m_pr = a_m @ f_cont["m"][t_i - 1]
            p_pr = a_m @ f_cont["p"][t_i - 1] @ a_m.T + q_m
            s_pr = float(f_cont["s_hat"][t_i - 1]) * 0.5 * ((c_obs @ p_pr @ c_obs.T + r_obs) + (c_obs @ p_pr @ c_obs.T + r_obs).T)
            v_i = obs_anc_all[t_i] - c_obs @ m_pr
            u_vec[t_i] = math.sqrt(max(0.0, float(v_i @ np.linalg.solve(s_pr, v_i)) / float(n_anc)))
        f_cont["u"] = u_vec
        rbpf_diag = {"rbpf_mean_ess": float(f_cont["mean_ess"]), "rbpf_min_ess": float(f_cont["min_ess"]), "rbpf_resample_count": float(f_cont["resample_count"])}
    else:
        raise ValueError(f"Unknown T5 regime: {regime}")

    filter_ms_per_step = 1000.0 * (time.perf_counter() - t_filt0) / float(obs_anc_all.shape[0] + n_steps_gap)

    m_cont = f_cont["m"]
    p_cont = f_cont["p"]
    recon_spon = mu_h[None, :] + m_cont[spon_iv[0] : spon_iv[1]] @ c_held.T
    _, online_recon = zps.score_prediction(recon_spon, st_held[spon_iv[0] : spon_iv[1]])
    d_end_vec = (f_gap["m"][n_steps_gap - n_steps_rec - 1] - m_cont[int(gap_iv[1]) - 1]) @ c_held.T
    d_end_rms = float(np.sqrt(np.mean(np.square(d_end_vec))))

    gap_m_ev = f_gap["m"][-n_steps_rec:]
    gap_p_ev = f_gap["p"][-n_steps_rec:]
    if regime in ("T2", "TG") or law == "dual_scale_global_local_obs_student_t_ssm":
        gap_sc = f_gap["s_hat"][-n_steps_rec:]
        gap_nu = 2.0 * f_gap["a_t"][-n_steps_rec:]
        gap_metrics = rsm._eval_gap30_metrics(st_held, mu_h, c_held, r_held, m_cont, gap_m_ev, gap_p_ev, eval_iv, d_end_rms, scale_gap=gap_sc, nu_gap=gap_nu, is_t2=True)
    else:
        gap_metrics = rsm._eval_gap30_metrics(st_held, mu_h, c_held, r_held, m_cont, gap_m_ev, gap_p_ev, eval_iv, d_end_rms)

    _, ca_use = zrhm.path_cov_components(a_m, c_held, ph)
    sig_q_base = zrhm.path_cov_q_block(ca_use, q_m, ph)
    pred_metrics: dict[str, float] = {}
    t0_path_cache: dict[int, tuple[np.ndarray, float]] = {}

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
        nlls, ess, covs90, covs95 = [], [], [], []
        n_es = int(protocol["model"]["probabilistic"]["energy_draws"])
        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
            p_o = p_cont[o_i]
            nrm = prob_normals[o_i]

            if regime in ("T0", "T1_online"):
                sig_init = zrhm.path_cov_init_block(ca_use, p_o, r_held, ph)
                sig_p = 0.5 * ((sig_init + sig_q_base) + (sig_init + sig_q_base).T)
                nll_v, es_v, c90_v, chol_v, logdet_v = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, nrm[:2])
                sd_v = np.sqrt(np.maximum(np.diag(sig_p), 1e-18))
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= 1.959963984540054 * sd_v))
                if regime == "T0":
                    t0_path_cache[o_i] = (chol_v, logdet_v)
            elif regime == "TG":
                chol_base, logdet_base = t0_cache["path_chols"][o_i]
                s_hat_o = float(f_cont["s_hat"][o_i])
                nu_o = 2.0 * float(f_cont["a_t"][o_i])
                sq_mult = math.sqrt(max(s_hat_o * nu_o / max(nu_o - 2.0, 1e-6), 1e-18))
                chol_tg = sq_mult * chol_base
                dim_e = float(err_seq.size)
                logdet_tg = logdet_base + 2.0 * dim_e * math.log(sq_mult)
                e_vec = err_seq.ravel()
                white_tg = np.linalg.solve(chol_tg, e_vec)
                nll_v = 0.5 * (math.log(2.0 * math.pi) + (float(np.dot(white_tg, white_tg)) + logdet_tg) / dim_e)
                a_dr = nrm[0] @ chol_tg.T
                b_dr = nrm[1] @ chol_tg.T
                es_v = float(np.mean(np.linalg.norm(a_dr - e_vec[None, :], axis=1)) - 0.5 * np.mean(np.linalg.norm(a_dr - b_dr, axis=1)))
                sd_tg = np.sqrt(np.sum(np.square(chol_tg), axis=1))
                c90_v = float(np.mean(np.abs(e_vec) <= 1.6448536269514722 * sd_tg))
                c95_v = float(np.mean(np.abs(e_vec) <= 1.959963984540054 * sd_tg))
            elif regime == "T2":
                chol_v, logdet_v = t0_cache["path_chols"][o_i]
                s_hat_o = float(f_cont["s_hat"][o_i])
                nu_o = 2.0 * float(f_cont["a_t"][o_i])
                nll_v = rsm.multivariate_t_joint_nll_per_coord(err_seq, chol_v, logdet_v, s_hat_o, nu_o)
                rng_t2 = np.random.default_rng([mc_seed, o_i, 2])
                chi0 = np.clip(rng_t2.chisquare(df=nu_o, size=(n_es, 1)) / nu_o, 1e-6, 1e6)
                chi1 = np.clip(rng_t2.chisquare(df=nu_o, size=(n_es, 1)) / nu_o, 1e-6, 1e6)
                sq_s = math.sqrt(s_hat_o)
                a_dr = (nrm[0] @ chol_v.T) * (sq_s / np.sqrt(chi0))
                b_dr = (nrm[1] @ chol_v.T) * (sq_s / np.sqrt(chi1))
                es_v = float(np.mean(np.linalg.norm(a_dr - err_seq.ravel()[None, :], axis=1)) - 0.5 * np.mean(np.linalg.norm(a_dr - b_dr, axis=1)))
                sd_t2 = np.sqrt(np.sum(np.square(chol_v), axis=1)) * sq_s
                c90_v = float(np.mean(np.abs(err_seq.ravel()) <= float(student_t.ppf(0.95, df=nu_o)) * sd_t2))
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= float(student_t.ppf(0.975, df=nu_o)) * sd_t2))
            elif law == "local_obs_scale_student_t_ssm":
                sig_init_0 = zrhm.path_cov_init_block(ca_use, p_o, np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q_base) + (sig_init_0 + sig_q_base).T)
                half_nu = 0.5 * float(nu_p)
                rng_mc = np.random.default_rng([mc_seed, o_i, 3])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc_out, ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, es_v, c90_v = rsm._score_t3_path(err_seq, sig_lat, r_held, nu_p, nrm, gam_mc, gam_es)
                # Also record 95% coverage from the same CRN draws
                l_lat = np.linalg.cholesky(0.5 * (sig_lat + sig_lat.T) + 1e-12 * np.eye(err_seq.size))
                inv_lam0 = np.clip(1.0 / np.maximum(gam_es[0], 1e-6), 1e-6, 1e6)
                r_d = np.tile(np.diag(r_held), ph)[None, :]
                dr_tmp = nrm[0] @ l_lat.T + nrm[2] * np.sqrt(np.repeat(inv_lam0, n_held, axis=1) * r_d)
                q95 = np.quantile(np.abs(np.concatenate([dr_tmp, -dr_tmp], axis=0)), 0.95, axis=0)
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= q95))
            elif law == "dual_scale_global_local_obs_student_t_ssm":
                sig_init_0 = zrhm.path_cov_init_block(ca_use, p_o, np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q_base) + (sig_init_0 + sig_q_base).T)
                half_nu = 0.5 * float(nu_p)
                rng_mc = np.random.default_rng([mc_seed, o_i, 5])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc_out, ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, es_v, c90_v, c95_v = _score_t5_path(
                    err_seq, sig_lat, r_held, float(f_cont["s_hat"][o_i]), 2.0 * float(f_cont["a_t"][o_i]),
                    nrm, gam_mc, gam_es, rng_mc,
                )
            else:
                raise ValueError(f"Unsupported law {law}")

            nlls.append(nll_v); ess.append(es_v); covs90.append(c90_v); covs95.append(c95_v)

        pred_metrics[f"{short}_joint_nll"] = float(np.mean(nlls))
        pred_metrics[f"{short}_energy"] = float(np.mean(ess))
        pred_metrics[f"{short}_cov90"] = float(np.mean(covs90))
        pred_metrics[f"{short}_cov95"] = float(np.mean(covs95))

    # Free-run generation matching each model's true probabilistic law
    if regime in ("T0", "T1_online") and t0_cache is not None:
        g_free = dict(t0_cache["gen_metrics"])
    elif regime == "TG":
        a_pre = float(f_cont["a_t"][b_budget - 1])
        b_pre = float(f_cont["b_t"][b_budget - 1])
        mult_g = (b_pre / max(a_pre, 1e-12)) * (2.0 * a_pre) / max(2.0 * a_pre - 2.0, 1e-6)
        sq_g = math.sqrt(max(mult_g, 1e-12))
        s_free = rsm.generate_robust_crn("gaussian_ssm", a_m, q_m, c_held, r_held, mu_h, z0_std_gen * sq_g, eps_q_std_gen * sq_g, eps_r_std_gen * sq_g, extra_gen_rng)
        g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=acf_max_lag)
    elif law == "dual_scale_global_local_obs_student_t_ssm":
        s_free = generate_t5_crn(
            a_m, q_m, c_held, r_held, mu_h, z0_std_gen, eps_q_std_gen, eps_r_std_gen, extra_gen_rng,
            a_post=float(f_cont["a_t"][b_budget - 1]), b_post=float(f_cont["b_t"][b_budget - 1]), nu_obs=nu_p,
        )
        g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=acf_max_lag)
    else:
        a_pre_t2 = float(f_cont["a_t"][b_budget - 1]) if regime == "T2" else nu_p
        b_pre_t2 = float(f_cont["b_t"][b_budget - 1]) if regime == "T2" else 0.0
        s_free = rsm.generate_robust_crn(
            law, a_m, q_m, c_held, r_held, mu_h, z0_std_gen, eps_q_std_gen, eps_r_std_gen, extra_gen_rng,
            nu_or_a=a_pre_t2, b_post=b_pre_t2,
        )
        g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=acf_max_lag)

    jump_diag = rsm._jump_and_tail_diagnostics(st_held, mu_h, c_held, m_cont, f_cont["u"], spon_iv, tran_iv)
    row_metrics = {
        "online_recon_rmse": float(online_recon),
        **gap_metrics,
        **pred_metrics,
        "log_psd_rmse": float(g_free["log_psd_rmse"]),
        "acf_rmse": float(g_free["acf_rmse"]),
        "spatial_cov_rmse": float(g_free["spatial_cov_rmse"]),
        **jump_diag,
        "mean_scale_factor": float(np.mean(f_cont["scale_factor"])),
        "selected_a0": float(a0_p),
        "selected_nu_obs": float(nu_p),
        "filter_ms_per_step": float(filter_ms_per_step),
        **rbpf_diag,
    }
    cache_out = {
        "f_cont": f_cont,
        "f_gap": f_gap,
        "path_chols": t0_path_cache,
        "gen_metrics": g_free,
    } if regime in ("T0", "T2") else {}
    return row_metrics, cache_out


def _fit_stage_a_fish(payload: dict) -> dict:
    """Main-process Stage A: exact C3 D1 fit + causal prefix CV for T2, T3, T5."""
    from . import z_pool_gen3_c2_model as c2m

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
    do_audit = bool(payload["do_audit"])

    t0 = time.time()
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

    proto_cv = dict(protocol)
    proto_cv["model"] = dict(model)
    proto_cv["model"]["robust_ssm"] = dict(model["robust_t5"])
    proto_cv["model"]["robust_ssm"]["path_mc_seed"] = 20261252

    fitted_slices: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        sl = protocol["slices"][skey]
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

        r_d1 = float(c3_fish["slices"][skey]["arms"]["D1"]["r_mean"])
        p_t2, cv_t2 = rsm.select_robust_hyperparam_cv("T2", inner_folds, st_pre, r_d1, c_obs_aug, c_held_aug, proto_cv)
        p_t3, cv_t3 = rsm.select_robust_hyperparam_cv("T3", inner_folds, st_pre, r_d1, c_obs_aug, c_held_aug, proto_cv)
        (a0_t5, nu_t5), cv_t5 = select_t5_hyperparam_cv(inner_folds, st_pre, r_d1, c_obs_aug, c_held_aug, protocol)

        n_roll = int(gen_cfg["n_rollouts"])
        len_g = int(gen_cfg["length_s"])
        rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
        z0_aug = rng_g.standard_normal((n_roll, n_tot + m_dim))
        eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot + m_dim))
        er_19 = rng_g.standard_normal((n_roll, len_g, n_held))

        fitted_slices[skey] = {
            "b": b, "st_pre": st_pre, "mu_h": mu_h, "obs_anc_all": obs_anc_all,
            "c_obs_aug": c_obs_aug, "c_held_aug": c_held_aug, "a_c2": a_c2, "q_c2_opt": q_c2_opt,
            "z0_aug": z0_aug, "eq_aug": eq_aug, "er_19": er_19,
            "p_t2": float(p_t2), "p_t3": float(p_t3), "a0_t5": float(a0_t5), "nu_t5": float(nu_t5),
            "cv": {"T2": cv_t2, "T3": cv_t3, "T5": cv_t5},
        }

    return {
        "f_idx": f_idx, "name": name, "fit_elapsed_s": float(time.time() - t0),
        "st": st, "real_spon_held": real_spon_held, "p_real_held": p_real_held, "prob_normals": prob_normals,
        "c3_fish": c3_fish, "si_fish": si_fish, "protocol": protocol, "n_anc": n_anc, "n_held": n_held,
        "do_audit": do_audit, "fitted_slices": fitted_slices,
    }


def _eval_stage_b_fish(fitted: dict) -> dict:
    """Parallelizable Stage B: evaluate all 11 regimes + Section 5.2 fish audits."""
    t_eval = time.time()
    f_idx = int(fitted["f_idx"])
    name = str(fitted["name"])
    st = fitted["st"]
    real_spon_held = fitted["real_spon_held"]
    p_real_held = fitted["p_real_held"]
    prob_normals = fitted["prob_normals"]
    c3_fish = fitted["c3_fish"]
    si_fish = fitted["si_fish"]
    protocol = fitted["protocol"]
    n_anc = int(fitted["n_anc"])
    n_held = int(fitted["n_held"])
    do_audit = bool(fitted["do_audit"])
    fitted_slices = fitted["fitted_slices"]

    clock = protocol["clock"]
    model = protocol["model"]
    rcfg = model["robust_t5"]
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    h_list = [int(h) for h in clock["horizons_s"]]
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    regimes = list(protocol["regimes"])
    tier0_a0 = float(rcfg["t5_tier0_prior"]["a0"])
    tier0_nu = float(rcfg["t5_tier0_prior"]["nu_obs"])

    fish_slices: dict[str, dict] = {}
    fish_audits: dict = {}
    max_t0_c3 = 0.0
    max_t0_si = 0.0
    max_decomp = 0.0

    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        fs = fitted_slices[skey]
        b = int(fs["b"])
        mu_h = fs["mu_h"]
        obs_anc_all = fs["obs_anc_all"]
        c_obs_aug = fs["c_obs_aug"]
        c_held_aug = fs["c_held_aug"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        z0_aug = fs["z0_aug"]
        eq_aug = fs["eq_aug"]
        er_19 = fs["er_19"]
        c3_d1 = c3_fish["slices"][skey]["arms"]["D1"]
        si_b1 = si_fish["slices"][skey]["BASE_D1"]
        r_d1 = float(c3_d1["r_mean"])
        r_obs_d1 = r_d1 * np.eye(n_anc, dtype=np.float64)
        r_held_d1 = r_d1 * np.eye(n_held, dtype=np.float64)

        loo_a0, loo_nu = fs["loo_a0_t5"], fs["loo_nu_t5"]
        param_map = {
            "T0": (0.0, 0.0),
            "TG": (fs["p_t2"], 0.0),
            "T1_online": (1.0, 0.0),
            "T2": (fs["p_t2"], 0.0),
            "T3_VB": (0.0, fs["p_t3"]),
            "T3_RBPF": (0.0, fs["p_t3"]),
            "T5_VB": (fs["a0_t5"], fs["nu_t5"]),
            "T5_RBPF": (fs["a0_t5"], fs["nu_t5"]),
            "T5_Frozen_LOO_VB": (loo_a0, loo_nu),
            "T5_Frozen_LOO_RBPF": (loo_a0, loo_nu),
            "T5_Tier0_RBPF": (tier0_a0, tier0_nu),
        }

        reg_out: dict[str, dict] = {}
        t0_cache: dict = {}
        t2_cache: dict = {}
        eval_order = ["T0", "T2", "TG"] + [r for r in regimes if r not in ("T0", "T2", "TG")]
        for reg in eval_order:
            extra_rng = np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b, regimes.index(reg)])
            ev, cout = _evaluate_t5_regime(
                reg, st, mu_h, real_spon_held, p_real_held,
                a_c2, q_c2_opt, c_obs_aug, c_held_aug, r_obs_d1, r_held_d1, obs_anc_all,
                spon_iv, tran_iv, gap_iv, eval_iv, h_list, ph, stride, int(gen_cfg["acf_max_lag"]),
                prob_normals, z0_aug, eq_aug, er_19, extra_rng, protocol, param_map[reg], b, f_idx,
                t0_cache=(t0_cache if reg != "T0" else None),
                t2_cache=(t2_cache if reg == "TG" else None),
            )
            if reg == "T0":
                t0_cache = cout
                for k_chk in ("spon_joint_nll", "tran_joint_nll", "online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_sync"):
                    max_t0_c3 = max(max_t0_c3, abs(float(ev[k_chk]) - float(c3_d1[k_chk])))
                for k_chk in ("gap30_j_est_gap_sum", "gap30_j_sync", "gap30_post_gap_rmse"):
                    max_t0_si = max(max_t0_si, abs(float(ev[k_chk]) - float(si_b1["S0"][k_chk])))
            elif reg == "T2":
                t2_cache = cout
            max_decomp = max(max_decomp, float(ev["gap30_decomp_err"]))
            reg_out[reg] = ev

        fish_slices[skey] = {"regimes": {r: reg_out[r] for r in regimes}, "cv": fs["cv"]}

        # Section 5.2 Audits on primary_b180_m16 for the 4 audit fish
        if skey == "primary_b180_m16" and do_audit:
            aud_cfg = rcfg["audits"]
            ess_r = float(rcfg["rbpf_ess_threshold_ratio"])
            st_held = st[:, n_anc:]
            spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
            bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
            bmask[: gap_iv[1] - gap_iv[0]] = True
            n_steps_rec = int(eval_iv[1]) - int(eval_iv[0])
            _, ca_use = zrhm.path_cov_components(a_c2, c_held_aug, ph)
            sig_q_base = zrhm.path_cov_q_block(ca_use, q_c2_opt, ph)

            # A. Multi-seed MC noise audit (5 seeds) + B. Particle grid 64/256/1024
            multiseed_out: dict[str, dict] = {}
            particle_out: dict[str, dict] = {}
            mixture_out: dict[str, dict] = {}

            for rb_name, use_g, pv_a0, pv_nu in (
                ("T3_RBPF", False, 50.0, fs["p_t3"]),
                ("T5_RBPF", True, fs["a0_t5"], fs["nu_t5"]),
            ):
                # Multi-seed on M_p = 64 (run strictly on [0, spon_iv[1]) prefix since spon/gap30 lie inside [0, 600))
                ms_rows = []
                obs_spon_win = obs_anc_all[: int(spon_iv[1])]
                for sd_i in aud_cfg["multiseed_seeds"]:
                    seed_m = int(rcfg["rbpf_seed"]) + 1000 * f_idx + b + 3000 + int(sd_i)
                    fc = run_t5_rbpf_filter(obs_spon_win, a_c2, q_c2_opt, c_obs_aug, r_obs_d1, nu_obs=pv_nu, a0=pv_a0, use_global_scale=use_g, n_particles=64, ess_ratio=ess_r, seed=seed_m)
                    fg = run_t5_rbpf_filter(obs_spon_win[gap_iv[0] : eval_iv[1]], a_c2, q_c2_opt, c_obs_aug, r_obs_d1, nu_obs=pv_nu, a0=pv_a0, use_global_scale=use_g, n_particles=64, ess_ratio=ess_r, seed=seed_m + 99, blackout_mask=bmask, particle_state_init=fc["save_states"][gap_iv[0] - 1])
                    _, onl_r = zps.score_prediction(mu_h[None, :] + fc["m"][spon_iv[0] : spon_iv[1]] @ c_held_aug.T, st_held[spon_iv[0] : spon_iv[1]])
                    _, gap_r = zps.score_prediction(mu_h[None, :] + fg["m"][-n_steps_rec:] @ c_held_aug.T, st_held[eval_iv[0] : eval_iv[1]])
                    preds_s = zsm.forecast_rollout(fc["m"], a_c2, c_held_aug, mu_h, spon_orig_p, range(1, ph + 1))
                    nlls_s, c90_s = [], []
                    for ki, oi in enumerate(spon_orig_p):
                        oi = int(oi)
                        mseq = np.vstack([preds_s[s][ki] for s in range(1, ph + 1)])
                        eseq = st_held[oi + 1 : oi + ph + 1] - mseq
                        sig0 = zrhm.path_cov_init_block(ca_use, fc["p"][oi], np.zeros_like(r_held_d1), ph)
                        slat = 0.5 * ((sig0 + sig_q_base) + (sig0 + sig_q_base).T)
                        rmc = np.random.default_rng([int(rcfg["path_mc_seed"]) + 900, f_idx, int(sd_i), oi])
                        gmc = rmc.gamma(shape=0.5 * pv_nu, scale=2.0 / pv_nu, size=(int(rcfg["path_mc_draws_outer"]), ph))
                        ges = rmc.gamma(shape=0.5 * pv_nu, scale=2.0 / pv_nu, size=(2, 64, ph))
                        if use_g:
                            nv, _, c90v, _ = _score_t5_path(eseq, slat, r_held_d1, float(fc["s_hat"][oi]), 2.0 * float(fc["a_t"][oi]), prob_normals[oi], gmc, ges, rmc)
                        else:
                            nv, _, c90v = rsm._score_t3_path(eseq, slat, r_held_d1, pv_nu, prob_normals[oi], gmc, ges)
                        nlls_s.append(nv); c90_s.append(c90v)
                    ms_rows.append({"onl": onl_r, "gap": gap_r, "nll": float(np.mean(nlls_s)), "c90": float(np.mean(c90_s))})
                    del fc, fg
                    gc.collect()
                multiseed_out[rb_name] = {
                    "online_rmse_mean": float(np.mean([x["onl"] for x in ms_rows])),
                    "online_rmse_mc_sd": float(np.std([x["onl"] for x in ms_rows], ddof=1)),
                    "gap30_rmse_mean": float(np.mean([x["gap"] for x in ms_rows])),
                    "gap30_rmse_mc_sd": float(np.std([x["gap"] for x in ms_rows], ddof=1)),
                    "spon_nll_mean": float(np.mean([x["nll"] for x in ms_rows])),
                    "spon_nll_mc_sd": float(np.std([x["nll"] for x in ms_rows], ddof=1)),
                    "spon_cov90_mean": float(np.mean([x["c90"] for x in ms_rows])),
                    "spon_cov90_mc_sd": float(np.std([x["c90"] for x in ms_rows], ddof=1)),
                }

                # Particle grid 64 / 256 / 1024
                p_grid_out = {}
                for mp_cnt in aud_cfg["particle_grid"]:
                    mp_cnt = int(mp_cnt)
                    t_p = time.perf_counter()
                    sd_p = int(rcfg["rbpf_seed"]) + 1000 * f_idx + b + 4000 + mp_cnt
                    fc_p = run_t5_rbpf_filter(
                        obs_spon_win, a_c2, q_c2_opt, c_obs_aug, r_obs_d1, nu_obs=pv_nu, a0=pv_a0, use_global_scale=use_g,
                        n_particles=mp_cnt, ess_ratio=ess_r, seed=sd_p, save_steps=(set(int(v) for v in spon_orig_p) if mp_cnt == 64 else None),
                        return_p_phys=True,
                    )
                    ms_step = 1000.0 * (time.perf_counter() - t_p) / float(obs_spon_win.shape[0])
                    _, onl_p = zps.score_prediction(mu_h[None, :] + fc_p["m"][spon_iv[0] : spon_iv[1]] @ c_held_aug.T, st_held[spon_iv[0] : spon_iv[1]])
                    post_cov_tr = float(np.mean(np.trace(fc_p["p_phys"][spon_iv[0] : spon_iv[1]], axis1=1, axis2=2)))

                    # Tail fraction & spontaneous path metrics at mp_cnt
                    u_s = []
                    for ti in range(spon_iv[0], spon_iv[1]):
                        m_pr = a_c2 @ fc_p["m"][ti - 1]
                        p_pr = a_c2 @ fc_p["p"][ti - 1] @ a_c2.T + q_c2_opt
                        s_pr = (float(fc_p["s_hat"][ti - 1]) if use_g else 1.0) * 0.5 * ((c_obs_aug @ p_pr @ c_obs_aug.T + r_obs_d1) + (c_obs_aug @ p_pr @ c_obs_aug.T + r_obs_d1).T)
                        v_i = obs_spon_win[ti] - c_obs_aug @ m_pr
                        u_s.append(math.sqrt(max(0.0, float(v_i @ np.linalg.solve(s_pr, v_i)) / float(n_anc))))
                    u_arr = np.array(u_s)
                    preds_mp = zsm.forecast_rollout(fc_p["m"], a_c2, c_held_aug, mu_h, spon_orig_p, range(1, ph + 1))
                    nlls_mp, c90_mp, c95_mp = [], [], []
                    for ki, oi in enumerate(spon_orig_p):
                        oi = int(oi)
                        mseq = np.vstack([preds_mp[s][ki] for s in range(1, ph + 1)])
                        eseq = st_held[oi + 1 : oi + ph + 1] - mseq
                        sig0 = zrhm.path_cov_init_block(ca_use, fc_p["p"][oi], np.zeros_like(r_held_d1), ph)
                        slat = 0.5 * ((sig0 + sig_q_base) + (sig0 + sig_q_base).T)
                        rmc = np.random.default_rng([int(rcfg["path_mc_seed"]) + 950, f_idx, mp_cnt, oi])
                        gmc = rmc.gamma(shape=0.5 * pv_nu, scale=2.0 / pv_nu, size=(int(rcfg["path_mc_draws_outer"]), ph))
                        ges = rmc.gamma(shape=0.5 * pv_nu, scale=2.0 / pv_nu, size=(2, 64, ph))
                        if use_g:
                            nv, _, c90v, c95v = _score_t5_path(eseq, slat, r_held_d1, float(fc_p["s_hat"][oi]), 2.0 * float(fc_p["a_t"][oi]), prob_normals[oi], gmc, ges, rmc)
                        else:
                            nv, _, c90v = rsm._score_t3_path(eseq, slat, r_held_d1, pv_nu, prob_normals[oi], gmc, ges)
                            l_lat = np.linalg.cholesky(0.5 * (slat + slat.T) + 1e-12 * np.eye(eseq.size))
                            inv_lam0 = np.clip(1.0 / np.maximum(ges[0], 1e-6), 1e-6, 1e6)
                            r_d = np.tile(np.diag(r_held_d1), ph)[None, :]
                            dr_tmp = prob_normals[oi][0] @ l_lat.T + prob_normals[oi][2] * np.sqrt(np.repeat(inv_lam0, n_held, axis=1) * r_d)
                            q95 = np.quantile(np.abs(np.concatenate([dr_tmp, -dr_tmp], axis=0)), 0.95, axis=0)
                            c95v = float(np.mean(np.abs(eseq.ravel()) <= q95))
                        nlls_mp.append(nv); c90_mp.append(c90v); c95_mp.append(c95v)

                    p_grid_out[str(mp_cnt)] = {
                        "online_recon_rmse": float(onl_p),
                        "post_cov_trace_mean": post_cov_tr,
                        "spon_joint_nll": float(np.mean(nlls_mp)),
                        "spon_cov90": float(np.mean(c90_mp)),
                        "spon_cov95": float(np.mean(c95_mp)),
                        "spon_innov_u_frac_gt_1p5": float(np.mean(u_arr > 1.5)),
                        "mean_ess": float(fc_p["mean_ess"]),
                        "ms_per_step": float(ms_step),
                    }
                    if mp_cnt == 64:
                        mixture_out[rb_name] = _compute_mixture_vs_moment_nll(
                            st_held, mu_h, a_c2, q_c2_opt, c_held_aug, r_held_d1, fc_p["save_states"],
                            spon_orig_p, ph, pv_nu, use_g, int(aud_cfg["mixture_mc_draws"]),
                            [int(rcfg["path_mc_seed"]) + 980, f_idx, 1 if use_g else 0], float(np.mean(nlls_mp)),
                        )
                    del fc_p
                    gc.collect()
                particle_out[rb_name] = p_grid_out

            fish_audits = {
                "multiseed": multiseed_out,
                "particle_sensitivity": particle_out,
                "mixture_vs_moment": mixture_out,
            }

    return {
        "name": name,
        "elapsed_s": float(fitted["fit_elapsed_s"]) + float(time.time() - t_eval),
        "slices": fish_slices,
        "audits": fish_audits,
        "max_t0_parity_vs_c3": float(max_t0_c3),
        "max_t0_parity_vs_si": float(max_t0_si),
        "max_decomp_err": float(max_decomp),
    }


def _leave_one_fish_out_t5_params(fitted_list: list[dict], slice_key: str) -> dict[str, tuple[float, float]]:
    """Compute strict LOO-donor median/mode (a0, nu_obs) excluding the target fish."""
    pairs = {f["name"]: (float(f["fitted_slices"][slice_key]["a0_t5"]), float(f["fitted_slices"][slice_key]["nu_t5"])) for f in fitted_list}
    out: dict[str, tuple[float, float]] = {}
    for name in pairs:
        others = [v for k, v in pairs.items() if k != name]
        if not others:
            out[name] = pairs[name]
        else:
            a0_mode = Counter(x[0] for x in others).most_common(1)[0][0]
            nu_med = float(np.median([x[1] for x in others]))
            # Snap nu_med cleanly to nearest discrete candidate if needed, or exact median (here candidates {3,5,10,20})
            out[name] = (float(a0_mode), nu_med)
    return out


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    c3_results: dict,
    si_results: dict,
    w1_results: dict,
    admission: dict | None = None,
    max_fish: int | None = None,
    run_audits: bool = True,
    max_workers: int = 1,
) -> dict:
    """Run controlled Wave-2 Z-Robust-T5 across all 11 regimes + Section 5.2 numerical audits."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    c3_rows = c3_results["analysis"]["rows"]
    si_rows = si_results["analysis"]["rows"]
    w1_rows = w1_results["analysis"]["rows"]

    clock = protocol["clock"]
    model = protocol["model"]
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
    del views
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
    tran_orig_p = zps.origins(tran_iv, 780, ph, stride)
    all_prob_origs = sorted({int(v) for v in spon_orig_p} | {int(v) for v in tran_orig_p})

    audit_fish = set(model["robust_t5"]["audits"]["audit_fish"]) if run_audits else set()
    small_quad = run_small_dim_quadrature_audit() if run_audits else {}

    fitted_list: list[dict] = []
    for f_idx, name in enumerate(fish):
        pl = {
            "f_idx": f_idx, "name": name, "st": full_states[name],
            "donor_blks": [donor_centered[d] for d in fish_all if d != name],
            "donor_pairs_list": [donor_pairs[d] for d in fish_all if d != name],
            "c3_fish": c3_rows[name], "si_fish": si_rows[name],
            "protocol": protocol, "n_anc": n_anc, "n_held": n_held,
            "all_prob_origs": all_prob_origs, "do_audit": name in audit_fish,
        }
        fitted = _fit_stage_a_fish(pl)
        fitted_list.append(fitted)
        print(f"[Z-Robust-T5 Stage-A] {name} fitted in {fitted['fit_elapsed_s']:.1f}s (T5 primary: a0={fitted['fitted_slices']['primary_b180_m16']['a0_t5']}, nu={fitted['fitted_slices']['primary_b180_m16']['nu_t5']})", flush=True)
    del full_states, donor_centered, donor_pairs
    gc.collect()

    # Inject strict LOO-donor frozen (a0, nu_obs) excluding each target fish
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        loo_map = _leave_one_fish_out_t5_params(fitted_list, skey)
        for fd in fitted_list:
            a0_l, nu_l = loo_map[fd["name"]]
            fd["fitted_slices"][skey]["loo_a0_t5"] = float(a0_l)
            fd["fitted_slices"][skey]["loo_nu_t5"] = float(nu_l)

    fish_outputs: dict[str, dict] = {}
    if int(max_workers) > 1 and len(fitted_list) > 1:
        n_w = min(int(max_workers), len(fitted_list))
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            fut_to_idx = {ex.submit(_eval_stage_b_fish, fd): idx for idx, fd in enumerate(fitted_list)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                fitted_list[idx] = None
                out = fut.result()
                nm = out["name"]
                fish_outputs[nm] = out
                print(f"[Z-Robust-T5 Stage-B] {nm} done in {out['elapsed_s']:.1f}s (T0_c3_err={out['max_t0_parity_vs_c3']:.2e})", flush=True)
        del fut_to_idx
    else:
        for idx in range(len(fitted_list)):
            fd = fitted_list[idx]
            fitted_list[idx] = None
            out = _eval_stage_b_fish(fd)
            nm = out["name"]
            fish_outputs[nm] = out
            print(f"[Z-Robust-T5 Stage-B] {nm} done in {out['elapsed_s']:.1f}s (T0_c3_err={out['max_t0_parity_vs_c3']:.2e})", flush=True)
    del fitted_list
    gc.collect()

    rows: dict[str, dict] = {}
    audits_by_fish: dict[str, dict] = {}
    max_t0_c3 = 0.0
    max_t0_si = 0.0
    max_w1_parity = 0.0
    max_decomp = 0.0
    for name in fish:
        out = fish_outputs[name]
        rows[name] = {"slices": out["slices"]}
        if out["audits"]:
            audits_by_fish[name] = out["audits"]
        max_t0_c3 = max(max_t0_c3, out["max_t0_parity_vs_c3"])
        max_t0_si = max(max_t0_si, out["max_t0_parity_vs_si"])
        max_decomp = max(max_decomp, out["max_decomp_err"])
        for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
            for reg_chk in ("T0", "T1_online", "T2", "T3_VB", "T3_RBPF"):
                for mk_chk in ("online_recon_rmse", "gap30_post_gap_rmse", "spon_joint_nll", "tran_joint_nll"):
                    v_new = float(rows[name]["slices"][skey]["regimes"][reg_chk][mk_chk])
                    v_old = float(w1_rows[name]["slices"][skey]["regimes"][reg_chk][mk_chk])
                    max_w1_parity = max(max_w1_parity, abs(v_new - v_old))

    regimes = list(protocol["regimes"])
    sample_r = next(iter(rows.values()))
    metric_keys = sorted(sample_r["slices"]["primary_b180_m16"]["regimes"]["T0"].keys())
    summary_slices: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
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
        ("gap30_j_sync", True),
        ("spon_mean_rmse", True),
        ("spon_joint_nll", True),
        ("spon_energy", True),
        ("spon_cov90", False),
        ("spon_cov95", False),
        ("tran_joint_nll", True),
        ("log_psd_rmse", True),
        ("acf_rmse", True),
        ("spatial_cov_rmse", True),
        ("spon_top10_jump_rmse", True),
        ("spon_quiescent90_rmse", True),
    ]
    contrasts: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        for cand in regimes[1:]:
            for mk, lb in contrast_specs:
                contrasts[f"{skey}::{cand}_vs_T0@{mk}"] = rsm._pair_contrast(rows, skey, cand, "T0", mk, lower_better=lb)
        for cand, ref in (("T2", "TG"), ("T5_VB", "T3_VB"), ("T5_RBPF", "T3_RBPF"), ("T5_RBPF", "T2"), ("T5_Frozen_LOO_RBPF", "T5_RBPF"), ("T5_Tier0_RBPF", "T5_RBPF"), ("T5_RBPF", "T1_online")):
            for mk, lb in contrast_specs:
                contrasts[f"{skey}::{cand}_vs_{ref}@{mk}"] = rsm._pair_contrast(rows, skey, cand, ref, mk, lower_better=lb)

    return {
        "invariants": {
            "scored_fish": len(fish),
            "complete": len(fish) == 22,
            "max_t0_parity_vs_c3": float(max_t0_c3),
            "max_t0_parity_vs_si": float(max_t0_si),
            "max_parity_vs_wave1_t0_t3": float(max_w1_parity),
            "max_gap30_decomp_err": float(max_decomp),
        },
        "admission": admission,
        "regime_taxonomy": protocol["regime_taxonomy"],
        "summary_slices": summary_slices,
        "contrasts": contrasts,
        "numerical_audits": {
            "small_dim_quadrature": small_quad,
            "fish_audits": audits_by_fish,
        },
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Verify T5_VB expected quad, T5->T2 (nu->inf) and T5->T3 (a0->inf) exact limits, and T5_RBPF quadrature."""
    rng = np.random.default_rng(20261268)
    d, n_anc, t_len = 6, 4, 40
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.2, cap=0.84)
    b = rng.standard_normal((d, d)) * 0.2
    q_m = 0.5 * (b @ b.T) + 0.04 * np.eye(d)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, d - n_anc))])
    r_obs = 0.03 * np.eye(n_anc)
    obs = rng.normal(scale=0.5, size=(t_len, n_anc))

    # 1. T5_VB fast expected quad parity vs explicit full matrix
    p_minus = 0.3 * np.eye(d)
    m_minus = rng.normal(size=d)
    v_t = obs[0] - c_obs @ m_minus
    lam, tau_s = 0.7, 1.3
    r_inv = np.linalg.inv(r_obs)
    c_p_c = 0.5 * ((c_obs @ p_minus @ c_obs.T) + (c_obs @ p_minus @ c_obs.T).T)
    q_fast = _t5_vb_expected_quad_fast(c_p_c, r_obs, r_inv, v_t, lam, tau_s)
    r_eff = r_obs / lam
    s = c_obs @ p_minus @ c_obs.T + r_eff
    k = np.linalg.solve(s, c_obs @ p_minus).T
    m_p = m_minus + k @ v_t
    p_p = (np.eye(d) - k @ c_obs) @ p_minus
    e_t = obs[0] - c_obs @ m_p
    q_full = float(np.trace((c_obs @ p_p @ c_obs.T + tau_s * np.outer(e_t, e_t)) @ r_inv))

    # 2. Exact asymptotic limits: T5(a0=1e9)->T3 and T5(nu=1e7)->T2
    f2 = rsm.run_gaussian_or_s3_filter(obs, a_m, q_m, c_obs, r_obs, mode="T2", a0_t2=5.0)
    f5_nu_inf = run_t5_vb_filter(obs, a_m, q_m, c_obs, r_obs, a0=5.0, nu_obs=1e7)
    f5_rb_nu_inf = run_t5_rbpf_filter(obs, a_m, q_m, c_obs, r_obs, nu_obs=1e7, a0=5.0, use_global_scale=True, n_particles=16, seed=1)

    f3 = rsm.run_vb_student_t_filter(obs, a_m, q_m, c_obs, r_obs, mode="T3", nu=5.0)
    f5_a_inf = run_t5_vb_filter(obs, a_m, q_m, c_obs, r_obs, a0=1e9, nu_obs=5.0)

    return {
        "t5_vb_expected_quad_err": abs(q_fast - q_full),
        "t5_vb_nu1e7_vs_t2_m_err": float(np.max(np.abs(f5_nu_inf["m"] - f2["m"]))),
        "t5_vb_nu1e7_vs_t2_s_err": float(np.max(np.abs(f5_nu_inf["s_hat"] - f2["s_hat"]))),
        "t5_rbpf_nu1e7_vs_t2_m_err": float(np.max(np.abs(f5_rb_nu_inf["m"] - f2["m"]))),
        "t5_rbpf_nu1e7_vs_t2_s_err": float(np.max(np.abs(f5_rb_nu_inf["s_hat"] - f2["s_hat"]))),
        "t5_vb_a1e9_vs_t3_m_err": float(np.max(np.abs(f5_a_inf["m"] - f3["m"]))),
    }

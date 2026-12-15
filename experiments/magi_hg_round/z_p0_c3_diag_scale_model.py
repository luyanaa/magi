"""Wave-4 Z-P0-C3-Diagnostic model: fixed-scale / decoupled-scale counterfactual ablation.

The diagnostic reuses the frozen C3-2/C3-3 observation calibrations and the exact
T5-VB filter machinery.  CD-0 (coupled) and CD-2 (decoupled) share one frozen
C3 T5-VB filter path ``(m, P_bar, lambda, s_hat)`` per (fish, slice, calibration
column, k).  CD-1 (fixed) runs an independent InvGamma-frozen filter
(``a_curr = b_curr = a0`` => ``tau_s = 1`` throughout, VB iterates lambda only)
and therefore has its own ``m/P/lambda`` sequence.  The path score /
predictive-distribution devices implemented here are:

``coupled`` (CD-0)
    Bitwise replica of ``z_robust_t5_model._score_t5_path``.  The global scale
    ``s_hat`` multiplies both the latent (posterior-state + process-noise) path
    covariance and the probe observation-noise block ``diag(R/lam)``:
        C_path = s_hat * (C_state + C_Q + diag(R / lam))

``fixed`` (CD-1)
    Fixed global scale ``g == 1`` pinned: every use of ``s_hat`` in the
    predictive covariance and in the Student-t draws is replaced by ``1.0``:
        C_path = C_state + C_Q + diag(R / lam)

``decoupled`` (CD-2)
    Decoupled scale: ``s_hat`` scales only the latent covariance (posterior
    state propagation + process noise, which inherits the ``gQ`` scaling),
    while the probe observation-noise block ``R / lam`` is not scaled:
        C_path = s_hat * (C_state + C_Q) + diag(R / lam)
    The Student-t draws likewise scale only the latent factor by ``sqrt(s_hat)``
    and leave the observation-noise factor unscaled.

Four-way NLL decomposition (preregistered section 3)
----------------------------------------------------
The joint path NLL of the T5 mixture is *not* changed by the decomposition; it
is an accounting split only.  For each Monte-Carlo ``lam`` draw ``m`` the exact
T5 log density is split into

  * ``pred_mean_bias``: the residual term ``-0.5 (nu + D) log1p(quad_m / nu)``
    (Gaussian limit ``nu -> inf``: ``-0.5 e' C^-1 e``), i.e. the whitened
    squared prediction-error / mean-bias contribution;
  * three covariance log-volume terms ``log_c - 0.5 logdet(C_m)`` attributed
    to ``posterior_state_cov`` (``Phi P_bar Phi'`` propagated through ``C_held``),
    ``process_noise`` (``Sigma_Q(Q)`` propagated along the horizon) and
    ``probe_obs_noise`` (the diagonal ``R_held / lam`` block), using trace
    shares ``tr(C_source C_ref^-1) / D`` normalized to sum to one;
  * the mixture entropy / MC normalisation offset ``H(pi) - log(B)`` is split
    equally (1/4 each) so that the four components sum exactly to the mixture
    NLL ``-(logmeanexp(log p_m) ) / D``.

CRN fidelity: the scoring device consumes the exact C3 MC seed sequence
``path_mc_seed_t5 + 1000 * f_idx + b_budget + 600`` with per-origin seed
``[mc_seed, o_i, 5]`` and the same ``gamma_mc`` / ``gamma_es`` / chi draws
order.  Each scale mode re-draws those tensors from a fresh generator with the
same seed, so the three arms are paired on identical CRN draws.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import gammaln

from . import z_param_store as zstore
from . import z_p0_c3_unified_prob_model as c3m
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm
from . import z_robust_t5_model as rt5m

SCALE_MODES = ("coupled", "fixed", "decoupled")
SCALE_MODE_TO_ARM = {"coupled": "CD-0", "fixed": "CD-1", "decoupled": "CD-2"}
DEFAULT_COLUMNS = ("raw", "r_a3")
SLICE_KEYS = c3m.SLICE_KEYS

DECOMP_COMPONENT_KEYS = (
    "pred_mean_bias",
    "post_state_cov",
    "process_noise",
    "probe_obs_noise",
)
DECOMP_TOTAL_KEY = "total"

_COLUMN_R_SOURCE = {"raw": "raw_r_d1", "r_a3": "a3_frozen"}


# ---------------------------------------------------------------------------
# 0. CD-1 dedicated fixed-scale filter (frozen InvGamma, lambda-only VB)
# ---------------------------------------------------------------------------


def run_t5_vb_filter_fixed_scale(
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
) -> dict[str, np.ndarray]:
    """CD-1 fixed-scale T5 VB filter: InvGamma frozen at ``(a0, a0)``, VB iterates lambda only.

    This is a copy of ``z_robust_t5_model.run_t5_vb_filter`` with the global-scale
    InvGamma layer completely frozen: ``a_curr = b_curr = a0`` throughout, so
    ``tau_s = a_curr / b_curr = 1`` at every step and ``s_hat = b/a = 1``.
    The lambda VB update uses the exact same ``_t5_vb_expected_quad_fast``
    expression with ``tau_s = 1``; the m/P update is bitwise identical given the
    resulting lambda sequence.  The ``a_init``/``b_init`` warm-start inputs of
    the unfrozen filter do not exist here because the InvGamma layer cannot move.
    """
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

    a_curr = float(a0)
    b_curr = float(a0)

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
            tau_s = a_curr / max(b_curr, 1e-12)  # frozen: identically a0/a0 = 1.0
            for _ in range(int(vb_max_iter)):
                eq = rt5m._t5_vb_expected_quad_fast(c_p_c, r_sym, r_inv, v_t, lam, tau_s)
                lam_new = (float(nu_obs) + float(n_anc)) / (float(nu_obs) + eq)
                if abs(lam_new - lam) <= float(vb_tol) * max(1.0, lam):
                    lam = lam_new
                    break
                lam = lam_new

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


def _run_inference_filters_diag(
    scale_mode: str,
    obs_sub: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_sub: np.ndarray,
    r_sub: np.ndarray,
    c_held: np.ndarray,
    bmask: np.ndarray,
    g0: int,
    g1: int,
    s0: int,
    s1: int,
    params_t5: dict,
    protocol: dict,
    f_idx: int,
    b_budget: int,
) -> tuple[dict, dict, np.ndarray, np.ndarray, dict]:
    """Run continuous + blackout-gap T5-VB filters for a diagnostic scale mode.

    CD-0 (coupled) and CD-2 (decoupled) share the frozen C3 T5-VB filter call
    bitwise; CD-1 (fixed) uses the dedicated InvGamma-frozen filter and thus
    produces its own m/P/lambda sequence.
    """
    rcfg = protocol["model"]["robust_params"]
    if scale_mode != "fixed":
        return c3m._run_inference_filters(
            "t5_vb", obs_sub, a_m, q_m, c_sub, r_sub, c_held, bmask, g0, g1, s0, s1,
            params_t5, protocol, f_idx, b_budget,
        )

    a0_5, nu5 = float(params_t5["a0_t5"]), float(params_t5["nu_t5"])
    f_cont = run_t5_vb_filter_fixed_scale(
        obs_sub, a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5,
        vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
    )
    f_gap = run_t5_vb_filter_fixed_scale(
        obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5,
        vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
        blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
    )
    s_var_cont = np.where(f_cont["a_t"] > 1.0, f_cont["b_t"] / np.maximum(f_cont["a_t"] - 1.0, 1e-9), f_cont["s_hat"])
    s_var_gap = np.where(f_gap["a_t"] > 1.0, f_gap["b_t"] / np.maximum(f_gap["a_t"] - 1.0, 1e-9), f_gap["s_hat"])
    return f_cont, f_gap, s_var_cont, s_var_gap, {}


# ---------------------------------------------------------------------------
# 1. Scale-mode path scoring
# ---------------------------------------------------------------------------


def scale_factors(scale_mode: str, s_hat_o: float) -> tuple[float, float]:
    """Return ``(latent_scale, obs_noise_scale)`` for a scale mode.

    ``coupled`` scales both latent and observation-noise blocks by ``s_hat``;
    ``fixed`` pins both to one; ``decoupled`` scales only the latent block.
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unknown scale_mode: {scale_mode!r}")
    if scale_mode == "coupled":
        s = float(s_hat_o)
        return s, s
    if scale_mode == "fixed":
        return 1.0, 1.0
    return float(s_hat_o), 1.0


def _build_cov_batch(
    sigma_lat_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    gamma_mc: np.ndarray,
    scale_mode: str,
) -> tuple[np.ndarray, float]:
    """Build the per-draw base covariance batch and the scalar scale passed to the t logpdf.

    For ``coupled`` this reproduces ``_score_t5_path`` verbatim: base covariance
    ``sigma_lat_base + diag(R/lam)`` paired with scalar ``s_hat_o`` (the logpdf
    multiplies the whole matrix by ``s_hat_o``).  For ``fixed`` the same base
    covariance is paired with scalar ``1.0``.  For ``decoupled`` the base
    covariance is ``s_hat_o * sigma_lat_base + diag(R/lam)`` paired with ``1.0``.
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unknown scale_mode: {scale_mode!r}")
    n_h = r_held.shape[0]
    ph = gamma_mc.shape[1]
    dim = sigma_lat_base.shape[0]
    b_cnt = gamma_mc.shape[0]
    r_diag = np.tile(np.diag(r_held), ph)[None, :]
    inv_lam = np.clip(1.0 / np.maximum(gamma_mc, 1e-6), 1e-6, 1e6)
    diag_add = np.repeat(inv_lam, n_h, axis=1) * r_diag
    idx = np.arange(dim)

    if scale_mode == "decoupled":
        scaled_lat = float(s_hat_o) * sigma_lat_base
        cov_batch = np.broadcast_to(scaled_lat[None, :, :], (b_cnt, dim, dim)).copy()
        cov_batch[:, idx, idx] += diag_add
        return cov_batch, 1.0

    cov_batch = np.broadcast_to(sigma_lat_base[None, :, :], (b_cnt, dim, dim)).copy()
    cov_batch[:, idx, idx] += diag_add
    s_eff = float(s_hat_o) if scale_mode == "coupled" else 1.0
    return cov_batch, s_eff


def _t5_logpdf_parts(
    e: np.ndarray,
    cov_batch: np.ndarray,
    s_hat_eff: float,
    nu_global: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact replica of ``_batched_multivariate_t_logpdf`` returning its intermediate parts.

    Returns ``(logp, logdet_eff, quad, log_c)`` where ``logp = log_c - 0.5 *
    logdet_eff - 0.5 * (nu + D) * log1p(quad / nu)`` and ``logdet_eff`` is the
    log determinant of ``s_hat_eff * cov_batch`` (excluding the 1e-12 chol jitter).
    """
    b_cnt, dim = cov_batch.shape[0], cov_batch.shape[1]
    eye = 1e-12 * np.eye(dim, dtype=np.float64)[None, :, :]
    chols = np.linalg.cholesky(cov_batch + eye)
    diag = np.diagonal(chols, axis1=-2, axis2=-1)
    logdet_base = 2.0 * np.sum(np.log(np.maximum(diag, 1e-18)), axis=-1)
    rhs = np.broadcast_to(e[None, :, None], (b_cnt, dim, 1))
    white = np.linalg.solve(chols, rhs)[:, :, 0] / math.sqrt(max(float(s_hat_eff), 1e-18))
    quad = np.sum(np.square(white), axis=-1)
    log_c = float(
        gammaln(0.5 * (nu_global + float(dim)))
        - gammaln(0.5 * nu_global)
        - 0.5 * float(dim) * math.log(nu_global * math.pi)
    )
    logdet_s = logdet_base + float(dim) * math.log(max(float(s_hat_eff), 1e-18))
    logp = log_c - 0.5 * logdet_s - 0.5 * (nu_global + float(dim)) * np.log1p(quad / nu_global)
    return logp, logdet_s, quad, log_c


def _t5_es_cov_metrics(
    e: np.ndarray,
    sigma_lat_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    nu_global_o: float,
    normals: np.ndarray,
    gamma_es: np.ndarray,
    rng_invgamma: np.random.Generator,
    scale_mode: str,
    ph: int,
) -> tuple[float, float, float]:
    """Student-t CRN draws for energy score / cov90 / cov95 under a scale mode."""
    n_h = r_held.shape[0]
    dim = len(e)
    r_diag = np.tile(np.diag(r_held), ph)[None, :]
    l_lat = np.linalg.cholesky(0.5 * (sigma_lat_base + sigma_lat_base.T) + 1e-12 * np.eye(dim, dtype=np.float64))
    n_es = normals.shape[1]
    chi0 = np.clip(rng_invgamma.chisquare(df=nu_global_o, size=(n_es, 1)) / nu_global_o, 1e-6, 1e6)
    chi1 = np.clip(rng_invgamma.chisquare(df=nu_global_o, size=(n_es, 1)) / nu_global_o, 1e-6, 1e6)
    if scale_mode == "coupled":
        sq_s = math.sqrt(max(float(s_hat_o), 1e-18))
    elif scale_mode == "fixed":
        sq_s = 1.0
    else:
        sq_s = math.sqrt(max(float(s_hat_o), 1e-18))
    inv_lam0 = np.clip(1.0 / np.maximum(gamma_es[0], 1e-6), 1e-6, 1e6)
    inv_lam1 = np.clip(1.0 / np.maximum(gamma_es[1], 1e-6), 1e-6, 1e6)
    inv_sq0 = np.sqrt(np.repeat(inv_lam0, n_h, axis=1) * r_diag)
    inv_sq1 = np.sqrt(np.repeat(inv_lam1, n_h, axis=1) * r_diag)

    if scale_mode == "coupled":
        a_draws = (normals[0] @ l_lat.T + normals[2] * inv_sq0) * (sq_s / np.sqrt(chi0))
        b_draws = (normals[1] @ l_lat.T + normals[3] * inv_sq1) * (sq_s / np.sqrt(chi1))
    elif scale_mode == "fixed":
        a_draws = (normals[0] @ l_lat.T + normals[2] * inv_sq0) * (1.0 / np.sqrt(chi0))
        b_draws = (normals[1] @ l_lat.T + normals[3] * inv_sq1) * (1.0 / np.sqrt(chi1))
    else:
        lat0 = normals[0] @ l_lat.T
        lat1 = normals[1] @ l_lat.T
        a_draws = (lat0 * sq_s + normals[2] * inv_sq0) * (1.0 / np.sqrt(chi0))
        b_draws = (lat1 * sq_s + normals[3] * inv_sq1) * (1.0 / np.sqrt(chi1))

    es, cov90 = rsm._crn_energy_and_cov90(e, a_draws, b_draws)
    sym = np.concatenate([a_draws, -a_draws], axis=0)
    q95 = np.quantile(np.abs(sym), 0.95, axis=0)
    cov95 = float(np.mean(np.abs(e) <= q95))
    return float(es), float(cov90), float(cov95)


def score_t5_path_scaled(
    err_seq: np.ndarray,
    sigma_lat_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    nu_global_o: float,
    normals: np.ndarray,
    gamma_mc: np.ndarray,
    gamma_es: np.ndarray,
    rng_invgamma: np.random.Generator,
    scale_mode: str = "coupled",
) -> tuple[float, float, float, float]:
    """Score a T5 path under a scale mode; same inputs as ``_score_t5_path`` + ``scale_mode``.

    ``coupled`` delegates to the frozen C3 ``_score_t5_path`` for bitwise equality.
    ``fixed`` replaces every ``s_hat`` use by 1.0; ``decoupled`` keeps ``s_hat``
    on the latent covariance/draw factor only and leaves the ``R/lam`` block
    unscaled.  See the module docstring for the exact covariance convention.
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unknown scale_mode: {scale_mode!r}")
    if scale_mode == "coupled":
        return rt5m._score_t5_path(
            err_seq, sigma_lat_base, r_held, s_hat_o, nu_global_o,
            normals, gamma_mc, gamma_es, rng_invgamma,
        )

    e = err_seq.reshape(-1)
    ph = err_seq.shape[0]
    dim = len(e)
    cov_batch, s_eff = _build_cov_batch(sigma_lat_base, r_held, s_hat_o, gamma_mc, scale_mode)
    logp, _, _, _ = _t5_logpdf_parts(e, cov_batch, s_eff, nu_global_o)
    nll = float(-rsm._logsumexp_mean(logp) / float(dim))
    es, cov90, cov95 = _t5_es_cov_metrics(
        e, sigma_lat_base, r_held, s_hat_o, nu_global_o,
        normals, gamma_es, rng_invgamma, scale_mode, ph,
    )
    return nll, es, cov90, cov95


# ---------------------------------------------------------------------------
# 2. Four-way NLL decomposition accounting
# ---------------------------------------------------------------------------


def _reference_source_weights(
    sigma_state_base: np.ndarray,
    sigma_proc_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    gamma_mc: np.ndarray,
    scale_mode: str,
) -> tuple[float, float, float]:
    """Trace-share weights ``tr(C_s C_ref^-1) / sum`` for the three covariance sources.

    ``C_ref`` uses the mean inverse-``lam`` over the MC draws and the same
    covariance scale convention as ``scale_mode``.  The weights are normalized
    to sum to one, so the covariance log-volume split is conservative.
    """
    dim = sigma_state_base.shape[0]
    ph = gamma_mc.shape[1]
    n_h = r_held.shape[0]
    inv_lam = np.clip(1.0 / np.maximum(gamma_mc, 1e-6), 1e-6, 1e6)
    inv_lam_ref = np.mean(inv_lam, axis=0)
    r_diag = np.tile(np.diag(r_held), ph)
    d_obs_ref = np.repeat(inv_lam_ref, n_h) * r_diag
    scale_lat, scale_obs = scale_factors(scale_mode, s_hat_o)

    s_state = 0.5 * (sigma_state_base + sigma_state_base.T)
    s_proc = 0.5 * (sigma_proc_base + sigma_proc_base.T)
    c_state = float(scale_lat) * s_state
    c_proc = float(scale_lat) * s_proc
    d_obs = float(scale_obs) * d_obs_ref

    c_ref = c_state + c_proc
    idx = np.arange(dim)
    c_ref = c_ref.copy()
    c_ref[idx, idx] += d_obs
    c_ref += 1e-12 * np.eye(dim, dtype=np.float64)
    c_ref = 0.5 * (c_ref + c_ref.T)

    chol = np.linalg.cholesky(c_ref)
    linv = np.linalg.inv(chol)
    t_state = max(0.0, float(np.sum((linv @ c_state) * linv)))
    t_proc = max(0.0, float(np.sum((linv @ c_proc) * linv)))
    col_sq = np.sum(np.square(linv), axis=0)
    t_obs = max(0.0, float(np.dot(d_obs, col_sq)))
    total_trace = t_state + t_proc + t_obs
    if total_trace <= 0.0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    w_state = t_state / total_trace
    w_proc = t_proc / total_trace
    w_obs = 1.0 - w_state - w_proc
    return float(w_state), float(w_proc), float(w_obs)


def _decompose_t5_parts(
    logp: np.ndarray,
    logdet_s: np.ndarray,
    quad: np.ndarray,
    log_c: float,
    dim: int,
    nu_global_o: float,
    gamma_mc: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    sigma_state_base: np.ndarray,
    sigma_proc_base: np.ndarray,
    scale_mode: str,
) -> dict[str, float]:
    """Split exact T5 mixture NLL into four additive components (accounting only)."""
    b_cnt = int(logp.shape[0])
    max_logp = float(np.max(logp))
    exp_shift = np.exp(logp - max_logp)
    pi = exp_shift / float(np.sum(exp_shift))
    pos = pi > 0.0
    log_pi = np.zeros_like(pi)
    log_pi[pos] = np.log(pi[pos])
    entropy = -float(np.sum(pi * log_pi))
    log_b = math.log(float(b_cnt))
    adjustment = entropy - log_b

    b_m = -0.5 * (float(nu_global_o) + float(dim)) * np.log1p(quad / float(nu_global_o))
    a_cov_m = float(log_c) - 0.5 * logdet_s
    weighted_b = float(np.sum(pi * b_m))
    weighted_cov = float(np.sum(pi * a_cov_m))
    w_state, w_proc, w_obs = _reference_source_weights(
        sigma_state_base, sigma_proc_base, r_held, s_hat_o, gamma_mc, scale_mode,
    )

    inv_dim = 1.0 / float(dim)
    comp_mean = -(weighted_b + 0.25 * adjustment) * inv_dim
    comp_state = -(w_state * weighted_cov + 0.25 * adjustment) * inv_dim
    comp_proc = -(w_proc * weighted_cov + 0.25 * adjustment) * inv_dim
    comp_obs = -(w_obs * weighted_cov + 0.25 * adjustment) * inv_dim
    total = comp_mean + comp_state + comp_proc + comp_obs
    nll_parts = -((weighted_b + weighted_cov) + adjustment) * inv_dim
    return {
        "pred_mean_bias": float(comp_mean),
        "post_state_cov": float(comp_state),
        "process_noise": float(comp_proc),
        "probe_obs_noise": float(comp_obs),
        "total": float(total),
        "nll": float(nll_parts),
    }


def decompose_t5_path_nll(
    err_seq: np.ndarray,
    sigma_state_base: np.ndarray,
    sigma_proc_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    nu_global_o: float,
    gamma_mc: np.ndarray,
    scale_mode: str = "coupled",
) -> dict[str, float]:
    """Four-way accounting decomposition of the joint path NLL under ``scale_mode``.

    ``sigma_state_base`` is the propagated posterior-state covariance
    ``Phi P_bar Phi'`` and ``sigma_proc_base`` is the propagated process-noise
    covariance ``Sigma_Q``; their sum is the latent path covariance base used by
    the scoring function.  The returned four component values plus normalization
    sum to ``nll`` (the exact T5 mixture path NLL for the supplied ``gamma_mc``).
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unknown scale_mode: {scale_mode!r}")
    e = err_seq.reshape(-1)
    dim = len(e)
    sigma_lat_base = sigma_state_base + sigma_proc_base
    cov_batch, s_eff = _build_cov_batch(sigma_lat_base, r_held, s_hat_o, gamma_mc, scale_mode)
    logp, logdet_s, quad, log_c = _t5_logpdf_parts(e, cov_batch, s_eff, nu_global_o)
    return _decompose_t5_parts(
        logp, logdet_s, quad, log_c, dim, nu_global_o, gamma_mc, r_held,
        s_hat_o, sigma_state_base, sigma_proc_base, scale_mode,
    )


def _score_and_decompose_t5_path(
    err_seq: np.ndarray,
    sigma_lat_base: np.ndarray,
    sigma_state_base: np.ndarray,
    sigma_proc_base: np.ndarray,
    r_held: np.ndarray,
    s_hat_o: float,
    nu_global_o: float,
    normals: np.ndarray,
    gamma_mc: np.ndarray,
    gamma_es: np.ndarray,
    rng_invgamma: np.random.Generator,
    scale_mode: str = "coupled",
) -> tuple[tuple[float, float, float, float], dict[str, float]]:
    """Combined score + decomposition sharing one logpdf/cholesky pass."""
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unknown scale_mode: {scale_mode!r}")
    e = err_seq.reshape(-1)
    ph = err_seq.shape[0]
    dim = len(e)
    cov_batch, s_eff = _build_cov_batch(sigma_lat_base, r_held, s_hat_o, gamma_mc, scale_mode)
    logp, logdet_s, quad, log_c = _t5_logpdf_parts(e, cov_batch, s_eff, nu_global_o)
    nll = float(-rsm._logsumexp_mean(logp) / float(dim))
    es, cov90, cov95 = _t5_es_cov_metrics(
        e, sigma_lat_base, r_held, s_hat_o, nu_global_o,
        normals, gamma_es, rng_invgamma, scale_mode, ph,
    )
    decomp = _decompose_t5_parts(
        logp, logdet_s, quad, log_c, dim, nu_global_o, gamma_mc, r_held,
        s_hat_o, sigma_state_base, sigma_proc_base, scale_mode,
    )
    return (nll, es, cov90, cov95), decomp


# ---------------------------------------------------------------------------
# 3. C3-cloned T5 subset evaluation with scale-mode / decomposition outputs
# ---------------------------------------------------------------------------


def _evaluate_filtered_modes(
    scale_modes: tuple[str, ...],
    f_cont: dict,
    f_gap: dict,
    s_var_cont: np.ndarray,
    s_var_gap: np.ndarray,
    diag: dict,
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    z0_aug: np.ndarray,
    eq_aug: np.ndarray,
    er_19: np.ndarray,
    protocol: dict,
    params_t5: dict,
    f_idx: int,
    b_budget: int,
    eval_guardrails: bool,
) -> dict[str, dict[str, float]]:
    """Evaluate all metrics for one filter instance shared by ``scale_modes``."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    k_cnt = len(idx)
    n_held = c_held.shape[0]
    ch_t = c_held.T
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)

    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    gen_cfg = protocol["model"]["generation"]
    prob_cfg = protocol["model"]["probabilistic"]

    m_cont = f_cont["m"]
    p_cont = f_cont["p"]
    recon_pred = mu_h[None, :] + m_cont[s0:s1] @ ch_t
    r_real_on = float(np.mean(np.square(st_held[s0:s1] - recon_pred)))
    p_spon_phys = np.tensordot(s_var_cont[s0:s1], p_cont[s0:s1], axes=(0, 0)) / float(s1 - s0)
    r_bayes_on = float(np.trace(c_held @ p_spon_phys @ ch_t) / float(n_held)) + float(np.mean(s_var_cont[s0:s1])) * float(r_d1)
    delta_on = r_real_on - r_bayes_on

    m_gap_ev = f_gap["m"][-ev_len:]
    p_gap_ev = f_gap["p"][-ev_len:]
    sv_gap_ev = s_var_gap[-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    r_real_gap = float(np.mean(np.square(st_held[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred)))
    p_gap_phys = np.tensordot(sv_gap_ev, p_gap_ev, axes=(0, 0)) / float(ev_len)
    r_bayes_gap = float(np.trace(c_held @ p_gap_phys @ ch_t) / float(n_held)) + float(np.mean(sv_gap_ev)) * float(r_d1)
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    base_out: dict[str, float] = {
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": delta_on,
        "online_recon_rmse": float(math.sqrt(max(r_real_on, 0.0))),
        "gap30_r_real": r_real_gap,
        "gap30_r_bayes": r_bayes_gap,
        "gap30_delta_mismatch": r_real_gap - r_bayes_gap,
        "gap30_post_gap_rmse": float(math.sqrt(max(r_real_gap, 0.0))),
        "gap30_j_sync": j_sync,
    }
    if diag:
        for dk in c3m.METRIC_KEYS_DIAG:
            base_out[dk] = float(diag[dk])

    sv_spon = s_var_cont[s0:s1]
    base_out["post_scale_mean"] = float(np.mean(sv_spon))
    base_out["post_scale_p90"] = float(np.quantile(sv_spon, 0.9))
    base_out["post_scale_min"] = float(np.min(sv_spon))
    base_out["post_scale_max"] = float(np.max(sv_spon))
    lam_spon = np.asarray(f_cont["scale_factor"], dtype=np.float64)[s0:s1]
    base_out["vb_lam_mean"] = float(np.mean(lam_spon))
    base_out["vb_lam_min"] = float(np.min(lam_spon))
    base_out["vb_lam_p10"] = float(np.quantile(lam_spon, 0.1))

    out_modes: dict[str, dict[str, float]] = {m: dict(base_out) for m in scale_modes}

    if eval_guardrails:
        _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
        orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
        pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
        n_es = int(prob_cfg["energy_draws"])
        s_mc = int(prob_cfg["path_mc_draws_k38"]) if k_cnt == c_obs_full.shape[0] else int(prob_cfg["path_mc_draws_sub"])
        mc_seed = int(prob_cfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 600
        half_nu = 0.5 * float(params_t5["nu_t5"])
        nu_global_over_t = 2.0
        nlls: dict[str, list[float]] = {m: [] for m in scale_modes}
        cov90s: dict[str, list[float]] = {m: [] for m in scale_modes}
        cov95s: dict[str, list[float]] = {m: [] for m in scale_modes}
        decomps: dict[str, dict[str, list[float]]] = {
            m: {k: [] for k in DECOMP_COMPONENT_KEYS} for m in scale_modes
        }
        totals: dict[str, list[float]] = {m: [] for m in scale_modes}

        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
            nrm = prob_normals[o_i]
            sig_init_0 = zrhm.path_cov_init_block(ca_blocks, p_cont[o_i], np.zeros_like(r_held), ph)
            sig_lat = 0.5 * ((sig_init_0 + sig_q) + (sig_init_0 + sig_q).T)
            sigma_state = 0.5 * (sig_init_0 + sig_init_0.T)
            sigma_proc = sig_lat - sigma_state
            s_hat_o = float(f_cont["s_hat"][o_i])
            nu_global_o = nu_global_over_t * float(f_cont["a_t"][o_i])
            for mode in scale_modes:
                rng_mc = np.random.default_rng([mc_seed, o_i, 5])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc, ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                (nll_v, _, c90_v, c95_v), dec = _score_and_decompose_t5_path(
                    err_seq, sig_lat, sigma_state, sigma_proc, r_held,
                    s_hat_o, nu_global_o, nrm, gam_mc, gam_es, rng_mc, scale_mode=mode,
                )
                nlls[mode].append(float(nll_v))
                cov90s[mode].append(float(c90_v))
                cov95s[mode].append(float(c95_v))
                totals[mode].append(float(dec[DECOMP_TOTAL_KEY]))
                for comp in DECOMP_COMPONENT_KEYS:
                    decomps[mode][comp].append(float(dec[comp]))

        for mode in scale_modes:
            out_modes[mode]["spon_joint_nll"] = float(np.mean(nlls[mode]))
            out_modes[mode]["spon_cov90"] = float(np.mean(cov90s[mode]))
            out_modes[mode]["spon_cov95"] = float(np.mean(cov95s[mode]))
            for comp in DECOMP_COMPONENT_KEYS:
                out_modes[mode][f"spon_nll_decomp_{comp}"] = float(np.mean(decomps[mode][comp]))
            out_modes[mode]["spon_nll_decomp_total"] = float(np.mean(totals[mode]))
            out_modes[mode]["spon_nll_decomp_closure_err"] = (
                out_modes[mode]["spon_nll_decomp_total"] - out_modes[mode]["spon_joint_nll"]
            )

        if k_cnt == c_obs_full.shape[0]:
            real_spon_held = st_held[s0:s1]
            extra_rng = np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 6])
            s_free = rt5m.generate_t5_crn(
                a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19, extra_rng,
                a_post=float(f_cont["a_t"][b_budget - 1]), b_post=float(f_cont["b_t"][b_budget - 1]),
                nu_obs=float(params_t5["nu_t5"]),
            )
            g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
            for mode in scale_modes:
                out_modes[mode]["log_psd_rmse"] = float(g_free["log_psd_rmse"])
                out_modes[mode]["acf_rmse"] = float(g_free["acf_rmse"])
                out_modes[mode]["spatial_cov_rmse"] = float(g_free["spatial_cov_rmse"])

    return out_modes


def eval_t5_scale_subset(
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    r_mat_full: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    z0_aug: np.ndarray,
    eq_aug: np.ndarray,
    er_19: np.ndarray,
    protocol: dict,
    params_t5: dict,
    f_idx: int,
    b_budget: int,
    eval_guardrails: bool,
    scale_modes: tuple[str, ...] = SCALE_MODES,
) -> dict[str, dict[str, float]]:
    """Evaluate one T5-VB observation-calibration column/k subset for all scale modes.

    CD-0 (coupled) and CD-2 (decoupled) share one frozen C3 T5-VB filter run;
    CD-1 (fixed) runs the dedicated InvGamma-frozen filter independently because
    its lambda sequence differs through ``tau_s = 1``.  All modes share the same
    scoring CRN draws and path-scoring clock.
    """
    idx = np.asarray(anchor_idx, dtype=np.int64)
    n_held = c_held.shape[0]
    c_sub = c_obs_full[idx]
    r_sub = r_mat_full[np.ix_(idx, idx)]
    obs_sub = obs_anc_spon[:, idx]

    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(eval_iv[1])
    bmask = np.zeros(g1 - g0, dtype=bool)
    bmask[: int(gap_iv[1]) - g0] = True

    shared_modes = tuple(m for m in scale_modes if m != "fixed")
    result: dict[str, dict[str, float]] = {}
    common_kwargs = dict(
        anchor_idx=anchor_idx,
        st_held=st_held,
        mu_h=mu_h,
        a_m=a_m,
        q_m=q_m,
        c_obs_full=c_obs_full,
        c_held=c_held,
        r_d1=r_d1,
        spon_iv=spon_iv,
        gap_iv=gap_iv,
        eval_iv=eval_iv,
        ph=ph,
        stride=stride,
        prob_normals=prob_normals,
        z0_aug=z0_aug,
        eq_aug=eq_aug,
        er_19=er_19,
        protocol=protocol,
        params_t5=params_t5,
        f_idx=f_idx,
        b_budget=b_budget,
        eval_guardrails=eval_guardrails,
    )

    if shared_modes:
        f_cont, f_gap, s_var_cont, s_var_gap, diag = c3m._run_inference_filters(
            "t5_vb", obs_sub, a_m, q_m, c_sub, r_sub, c_held, bmask, g0, g1, s0, s1,
            params_t5, protocol, f_idx, b_budget,
        )
        result.update(
            _evaluate_filtered_modes(shared_modes, f_cont, f_gap, s_var_cont, s_var_gap, diag, **common_kwargs)
        )

    if "fixed" in scale_modes:
        f_cont, f_gap, s_var_cont, s_var_gap, diag = _run_inference_filters_diag(
            "fixed", obs_sub, a_m, q_m, c_sub, r_sub, c_held, bmask, g0, g1, s0, s1,
            params_t5, protocol, f_idx, b_budget,
        )
        result.update(
            _evaluate_filtered_modes(("fixed",), f_cont, f_gap, s_var_cont, s_var_gap, diag, **common_kwargs)
        )

    return {m: result[m] for m in scale_modes}


# ---------------------------------------------------------------------------
# 4. Fish / analysis runners & H0 comparison
# ---------------------------------------------------------------------------


def eval_fish_diag(
    bundle: dict,
    protocol: dict,
    f_idx: int,
    scale_modes: tuple[str, ...] = SCALE_MODES,
) -> dict:
    """Evaluate CD-0/1/2 x {raw, r_a3} x k_grid on one fish for both slices."""
    t0 = time.time()
    arrays = bundle["arrays"]
    st_held = arrays["data__fish__st_held"]
    n_anc = int(arrays["scalar__fish__n_anc"])
    n_held = int(arrays["scalar__fish__n_held"])

    clock = protocol["clock"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]
    guard_k = {int(k) for k in protocol["model"]["eval_guardrails_k"]}
    column_order = list(protocol.get("column_order", DEFAULT_COLUMNS))
    column_defs = protocol.get("columns", {})

    spon_orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
    fish_name = str(bundle["meta"]["name"])

    fish_slices: dict[str, dict] = {}
    for skey in SLICE_KEYS:
        sa = c3m._slice_arrays(arrays, skey)
        b = int(sa["b"])
        r_d1 = float(sa["r_d1"])
        task_order = sa["task_order"]
        n_tot_m = int(sa["a_c2"].shape[0])
        rngs = c3m._regen_rng_streams(protocol, f_idx, b, n_tot_m, n_held, spon_orig_p)
        z0_aug, eq_aug, er_19, prob_normals = rngs["z0_aug"], rngs["eq_aug"], rngs["er_19"], rngs["prob_normals"]

        params_t5 = protocol["pinned_inputs"]["t5_params_pinned"][fish_name][skey]
        r_eye = r_d1 * np.eye(n_anc, dtype=np.float64)
        r_a3 = sa["r_a3"]

        col_out: dict[str, dict[str, dict[str, dict[str, float]]]] = {
            col: {SCALE_MODE_TO_ARM[mode]: {} for mode in scale_modes} for col in column_order
        }
        for k_cnt in k_grid:
            k_s = str(int(k_cnt))
            subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
            for col in column_order:
                r_source = str(column_defs.get(col, {}).get("r_source", _COLUMN_R_SOURCE.get(col, "raw_r_d1")))
                r_use = r_a3 if r_source == "a3_frozen" else r_eye
                per_mode = eval_t5_scale_subset(
                    subset, st_held, sa["mu_h"], sa["obs_anc_spon"], sa["a_c2"], sa["q_c2_opt"],
                    sa["c_all_anc"], r_use, sa["c_held_aug"], r_d1, spon_iv, gap_iv, eval_iv,
                    ph, stride, prob_normals, z0_aug, eq_aug, er_19, protocol, params_t5,
                    f_idx, b, eval_guardrails=(k_cnt in guard_k), scale_modes=scale_modes,
                )
                for mode in scale_modes:
                    col_out[col][SCALE_MODE_TO_ARM[mode]][k_s] = per_mode[mode]
        fish_slices[skey] = {"columns": col_out}

    return {
        "name": fish_name,
        "elapsed_s": float(time.time() - t0),
        "slices": fish_slices,
    }


def compare_h0_diag(
    rows_diag: dict,
    c3_rows: dict,
    k_grid: list[int],
    column_pairs: tuple[tuple[str, str], ...] = (("raw", "C3-2"), ("r_a3", "C3-3")),
) -> dict:
    """Bitwise comparison of diagnostic CD-0 against C3 archive rows.

    ``raw`` column CD-0 must reproduce C3-2; ``r_a3`` column CD-0 must reproduce
    C3-3, per fish/slice/k/metric (keys present in both; extra decomposition
    metrics are ignored for the H0 check).
    """
    report: dict[str, dict] = {}
    worst = 0.0
    first_diff = None
    for col, arm_ref in column_pairs:
        arm_rep = {"reference_arm": arm_ref, "max_abs_err": 0.0, "n_compared": 0, "n_exact": 0}
        for fname, row in rows_diag.items():
            for skey in SLICE_KEYS:
                ev_diag = row["slices"][skey]["columns"][col]["CD-0"]
                ev_ref = c3_rows[fname]["slices"][skey]["arms"][arm_ref]
                for k in k_grid:
                    k_s = str(int(k))
                    for mk, v_d in ev_diag[k_s].items():
                        if mk not in ev_ref[k_s]:
                            continue
                        v_r = float(ev_ref[k_s][mk])
                        v_df = float(v_d)
                        arm_rep["n_compared"] += 1
                        d = abs(v_df - v_r)
                        if d == 0.0:
                            arm_rep["n_exact"] += 1
                        else:
                            arm_rep["max_abs_err"] = max(arm_rep["max_abs_err"], d)
                            worst = max(worst, d)
                            if first_diff is None:
                                first_diff = {
                                    "column": col, "arm_diag": "CD-0", "arm_ref": arm_ref,
                                    "fish": fname, "slice": skey, "k": k_s, "metric": mk,
                                    "diag": v_df, "ref": v_r, "abs_err": d,
                                }
        report[col] = arm_rep
    return {
        "pairs": report,
        "max_abs_err": float(worst),
        "bit_exact": bool(worst == 0.0),
        "first_diff": first_diff,
    }


def _eval_fish_worker(payload: tuple[int, dict, str, tuple[str, ...]]) -> tuple[str, dict]:
    f_idx, protocol, store_dir_str, scale_modes = payload
    bundle = zstore.load_fish_bundle(Path(store_dir_str), f_idx, verify=True)
    out = eval_fish_diag(bundle, protocol, f_idx, scale_modes=scale_modes)
    return out["name"], {"slices": out["slices"], "elapsed_s": out["elapsed_s"]}


def run_analysis(
    protocol: dict,
    store_dir,
    c3_rows: dict | None = None,
    max_fish: int | None = None,
    workers: int = 1,
    scale_modes: tuple[str, ...] = SCALE_MODES,
) -> dict:
    """Zero-refit diagnostic analysis across fish (sequential or process pool)."""
    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]
    scale_modes = tuple(scale_modes)
    if workers < 1:
        raise ValueError("workers must be >= 1")

    rows: dict[str, dict] = {}
    if workers == 1:
        for f_idx, name in enumerate(fish):
            bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
            out = eval_fish_diag(bundle, protocol, f_idx, scale_modes=scale_modes)
            rows[out["name"]] = {"slices": out["slices"], "elapsed_s": out["elapsed_s"]}
            print(f"[Z-P0-C3-Diag] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
            del bundle
    else:
        payloads = [(f_idx, protocol, str(store_dir), scale_modes) for f_idx in range(len(fish))]
        collected: dict[str, dict] = {}
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futures = {pool.submit(_eval_fish_worker, pl): pl[0] for pl in payloads}
            for fut in as_completed(futures):
                name, data = fut.result()
                collected[name] = data
                print(f"[Z-P0-C3-Diag] {name} evaluated in {data['elapsed_s']:.1f}s", flush=True)
        for name in fish:
            rows[name] = collected[name]

    h0 = compare_h0_diag(rows, c3_rows, k_grid) if c3_rows is not None else None
    invariants = {
        "scored_fish": len(rows),
        "complete": len(rows) == len(fish_all),
        "n_scale_modes": len(scale_modes),
        "scale_modes": list(scale_modes),
        "n_columns": len(protocol.get("column_order", DEFAULT_COLUMNS)),
        "scored": False,
        "promotion": "none",
        "h0_max_abs_err": float(h0["max_abs_err"]) if h0 is not None else None,
        "h0_bit_exact": bool(h0["bit_exact"]) if h0 is not None else None,
    }
    return {
        "invariants": invariants,
        "h0_comparison": h0,
        "rows": rows,
    }

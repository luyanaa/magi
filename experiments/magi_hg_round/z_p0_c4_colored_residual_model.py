"""Wave-4+ Z-P0-C4 model: colored observation residual (stationary-variance AR(1) / low-rank shared memory).

Pre-registration: ``docs/MAGI_HG_Z_P0_C4_COLORED_RESIDUAL.zh-CN.md`` with the
pre-freeze parameterisation revision (stationary-variance q_b, v3 pseudo-ML).

Colored-state parameterisation (revised section 2)
--------------------------------------------------
For the channel-independent family (``W is None``), state ``x = [z; b]``:

    b_{t+1} = rho * b_t + eta_t,   eta_t ~ N(0, q_eta),   q_eta = q_b * (1 - rho**2)
    b_0 ~ N(0, q_b),               q_b = alpha * r_d1 (stationary variance)
    y_t = C z_t + b_t + v_t,       v_t ~ N(0, r_white_mat),   r_w = (1 - alpha) * r_d1

with the exact-marginal assertion ``q_b + r_w == r_d1`` enforced by
:func:`split_marginal_variance`.  Augmented matrices are
``A_aug = blkdiag(A, rho I_k)``, ``Q_aug = blkdiag(Q, q_eta I_k)``,
``C_aug = [C, I_k]``, ``R_aug = r_white_mat``; the initial b covariance is
``q_b I_k`` (the stationary marginal).

Low-rank shared memory (C4-2; section 5) reuses the same function family by
passing ``W`` (rank x k loadings), ``rho_modes`` and ``q_u`` (per-mode
*stationary* variances, so process noise is ``q_u * (1 - rho_modes**2)``):

    u_{t+1} = diag(rho_modes) u_t + xi_t,  xi_t ~ N(0, diag(q_u*(1-rho_modes**2)))
    u_0 ~ N(0, diag(q_u))
    y_t = C z_t + W.T u_t + v_t,           C_aug = [C, W.T], R_aug = r_white_mat

Probe channels have no colored state; their observation equation stays
``y = H z + v, v ~ N(0, r_d1)`` (the colored matrices are only built for the
anchored observation subset passed to the filters).

T5 VB scale logic, blackout semantics and prequential artifacts
---------------------------------------------------------------
``run_t5_vb_filter_colored`` / ``run_kalman_colored`` replicate the base
``run_t5_vb_filter`` / ``run_kalman_general`` loops verbatim with augmented
matrices and additionally return per-frame prequential artifacts:

* ``innov[t]``       pre-update innovation ``y_t - C_aug m_minus_t``
* ``innov_S_base[t]`` base innovation covariance ``C_aug P_minus_t C_aug.T + R_aug`` (before local lambda)
* ``s_hat_pre[t]``   pre-update scale: ``1.0`` at ``t=0``, ``s_hat[t-1]`` for ``t>0``

Exact white limit: when the colored block has zero temporal memory
(``rho == 0`` for b, or all ``rho_modes == 0`` for u) the augmented state-space
is observationally equivalent to white noise with covariance
``R_aug + Q_colored_stationary`` (``q_b I`` / ``W.T diag(q_u) W``).  In that
boundary case we dispatch to the base filter with the folded covariance so the
z-marginal ``m``/``p``, scales and prequential artifacts are bitwise identical
to the base model (zero error), and pad the eliminated colored block with
zeros in the returned augmented state.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import z_param_store as zstore
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm
from . import z_robust_t5_model as rt5m
from . import z_p0_c3_unified_prob_model as c3m
from .z_p0_c1_mismatch_attr_model import run_kalman_general

SLICE_KEYS = c3m.SLICE_KEYS
METRIC_KEYS_CORE = c3m.METRIC_KEYS_CORE
METRIC_KEYS_DIAG = c3m.METRIC_KEYS_DIAG
METRIC_KEYS_GUARD = c3m.METRIC_KEYS_GUARD
METRIC_KEYS_GEN = c3m.METRIC_KEYS_GEN
METRIC_KEYS_SCALE = c3m.METRIC_KEYS_SCALE
METRIC_KEYS_NEW = (
    "preq_nll",
    "innov_acf1",
    "innov_acf3",
    "innov_acf6",
    "innov_xcov1_off",
)


# ---------------------------------------------------------------------------
# 0. Parameterisation / helper utilities
# ---------------------------------------------------------------------------


def split_marginal_variance(r_d1: float, alpha: float) -> tuple[float, float]:
    """Return (q_b, r_w) with q_b = alpha*r_d1, r_w = (1-alpha)*r_d1 and exact float64 sum.

    ``q_b`` is the stationary b variance; ``r_w`` the white observation variance.
    Floating-point summation is adjusted by at most a few ulps of ``q_b`` (if
    needed) so that ``q_b + r_w == r_d1`` holds bitwise, which is the H5
    implementation assertion.
    """
    r = float(r_d1)
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha out of [0,1]: {alpha!r}")
    q_b = a * r
    r_w = r - q_b
    if q_b + r_w != r:
        direction = math.inf if (q_b + r_w) < r else -math.inf
        q_try = q_b
        found = False
        for step in range(256):
            q_try = float(np.nextafter(q_try, direction))
            r_try = r - q_try
            if q_try + r_try == r:
                q_b, r_w = q_try, r_try
                found = True
                break
        if not found:
            q_try = q_b
            for step in range(256):
                q_try = float(np.nextafter(q_try, -direction))
                r_try = r - q_try
                if q_try + r_try == r:
                    q_b, r_w = q_try, r_try
                    found = True
                    break
        if not found:
            raise ValueError(f"unable to enforce q_b+r_w==r_d1 for r_d1={r_d1!r}, alpha={alpha!r}")
    if q_b + r_w != r:
        raise AssertionError("marginal variance split is not exact")
    return float(q_b), float(r_w)


def _sym(x: np.ndarray) -> np.ndarray:
    return 0.5 * (x + x.T)


def _build_augmented_system(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_white_mat: np.ndarray,
    rho: float | None,
    q_b: float | None,
    W: np.ndarray | None,
    rho_modes: np.ndarray | None,
    q_u: np.ndarray | None,
) -> dict:
    """Construct augmented (A, Q, C, R) matrices and the zero-memory folded R."""
    d = a_m.shape[0]
    k = c_obs.shape[0]
    q_sym = _sym(q_m)
    r_sym = _sym(np.asarray(r_white_mat, dtype=np.float64))
    if r_sym.shape != (k, k):
        raise ValueError(f"r_white_mat shape {r_sym.shape} != ({k},{k})")

    if W is None:
        if rho is None or q_b is None:
            raise ValueError("channel-independent colored filter requires rho and q_b")
        rho_f = float(rho)
        qb = float(q_b)
        if not (-1.0 < rho_f < 1.0):
            raise ValueError(f"rho must be in (-1,1): {rho_f!r}")
        if qb < 0.0:
            raise ValueError(f"q_b must be non-negative: {qb!r}")
        q_eta = qb * (1.0 - rho_f * rho_f)
        n_col = k
        a_col = rho_f * np.eye(k, dtype=np.float64)
        q_col = q_eta * np.eye(k, dtype=np.float64)
        c_col = np.eye(k, dtype=np.float64)
        p_col = qb * np.eye(k, dtype=np.float64)
        reduced = bool(rho_f == 0.0 or qb == 0.0)
        if reduced:
            r_eff = r_sym + (qb * np.eye(k, dtype=np.float64) if rho_f == 0.0 else 0.0)
        else:
            r_eff = None
        kind = "b"
    else:
        W_arr = np.asarray(W, dtype=np.float64)
        if W_arr.ndim != 2 or W_arr.shape[1] != k:
            raise ValueError(f"W must have shape (rank, {k}), got {W_arr.shape}")
        if rho_modes is None or q_u is None:
            raise ValueError("low-rank colored filter requires rho_modes and q_u")
        rm = np.asarray(rho_modes, dtype=np.float64).reshape(-1)
        qu = np.asarray(q_u, dtype=np.float64).reshape(-1)
        n_col = W_arr.shape[0]
        if rm.shape != (n_col,) or qu.shape != (n_col,):
            raise ValueError(f"rho_modes/q_u must have length {n_col}")
        if np.any(np.abs(rm) >= 1.0):
            raise ValueError(f"rho_modes must lie in (-1,1): {rm!r}")
        if np.any(qu < 0.0):
            raise ValueError(f"q_u must be non-negative: {qu!r}")
        q_proc = qu * (1.0 - rm * rm)
        a_col = np.diag(rm)
        q_col = np.diag(q_proc)
        c_col = W_arr.T
        p_col = np.diag(qu)
        reduced = bool(np.all(rm == 0.0) or np.all(qu == 0.0))
        if reduced:
            if np.all(rm == 0.0):
                r_eff = r_sym + W_arr.T @ (qu[:, None] * W_arr)
                r_eff = _sym(r_eff)
            else:
                r_eff = r_sym.copy()
        else:
            r_eff = None
        kind = "u"

    d_aug = d + n_col
    a_aug = np.zeros((d_aug, d_aug), dtype=np.float64)
    a_aug[:d, :d] = a_m
    a_aug[d:, d:] = a_col
    q_aug = np.zeros((d_aug, d_aug), dtype=np.float64)
    q_aug[:d, :d] = q_sym
    q_aug[d:, d:] = q_col
    c_aug = np.concatenate([c_obs, c_col], axis=1)
    return {
        "a_aug": a_aug,
        "q_aug": q_aug,
        "c_aug": c_aug,
        "q_sym": q_sym,
        "r_sym": r_sym,
        "r_eff": r_eff,
        "reduced": reduced,
        "n_col": n_col,
        "p_col_init": p_col,
        "d": d,
        "k": k,
        "kind": kind,
    }


def _z_init_slice(m_init: np.ndarray | None, p_init: np.ndarray | None, d: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    if m_init is None:
        m_z = None
    else:
        m_arr = np.asarray(m_init, dtype=np.float64)
        if m_arr.shape[0] not in (d,):
            if m_arr.ndim != 1 or m_arr.shape[0] < d:
                raise ValueError(f"m_init has incompatible shape {m_arr.shape}")
        m_z = m_arr[:d].copy()
    if p_init is None:
        p_z = None
    else:
        p_arr = np.asarray(p_init, dtype=np.float64)
        if p_arr.ndim != 2 or p_arr.shape[0] < d or p_arr.shape[1] < d:
            raise ValueError(f"p_init has incompatible shape {p_arr.shape}")
        p_z = p_arr[:d, :d].copy()
    return m_z, p_z


def _pad_reduced_state(m_hist: np.ndarray, p_hist: np.ndarray, d: int, n_col: int) -> tuple[np.ndarray, np.ndarray]:
    t_len = m_hist.shape[0]
    m_out = np.zeros((t_len, d + n_col), dtype=np.float64)
    p_out = np.zeros((t_len, d + n_col, d + n_col), dtype=np.float64)
    m_out[:, :d] = m_hist
    p_out[:, :d, :d] = p_hist
    return m_out, p_out


def _reconstruct_innov_artifacts(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_eff: np.ndarray,
    m_hist: np.ndarray,
    p_hist: np.ndarray,
    m_init_z: np.ndarray | None,
    p_init_z: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute pre-update innovations and base S for the reduced white-memory limit."""
    t_len, k = obs_anc.shape
    d = a_m.shape[0]
    q_sym = _sym(q_m)
    r_sym = _sym(np.asarray(r_eff, dtype=np.float64))
    ct = c_obs.T
    innov = np.empty((t_len, k), dtype=np.float64)
    s_base = np.empty((t_len, k, k), dtype=np.float64)
    if m_init_z is None and p_init_z is None:
        p_lyap = solve_discrete_lyapunov(a_m, q_sym)
        p_lyap = _sym(p_lyap)
    else:
        p_lyap = None
    p_init_sym = None if p_init_z is None else _sym(p_init_z)
    for t in range(t_len):
        if t == 0 and m_init_z is None and p_init_z is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p_lyap.copy()
        else:
            if t == 0:
                m_prev = np.zeros(d, dtype=np.float64) if m_init_z is None else m_init_z
                p_prev = p_lyap if p_init_z is None else p_init_sym
            else:
                m_prev = m_hist[t - 1]
                p_prev = p_hist[t - 1]
            m_minus = a_m @ m_prev
            pm = a_m @ p_prev @ a_m.T + q_sym
            p_minus = _sym(pm)
        innov[t] = obs_anc[t] - c_obs @ m_minus
        cp = c_obs @ p_minus
        sm = cp @ ct + r_sym
        s_base[t] = _sym(sm)
    return innov, s_base


# ---------------------------------------------------------------------------
# 1. Augmented T5-VB filter & Gaussian Kalman filter
# ---------------------------------------------------------------------------


def run_t5_vb_filter_colored(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_white_mat: np.ndarray,
    rho: float | None = None,
    q_b: float | None = None,
    a0: float = 50.0,
    nu_obs: float = 5.0,
    vb_max_iter: int = 15,
    vb_tol: float = 1e-6,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    a_init: float | None = None,
    b_init: float | None = None,
    *,
    W: np.ndarray | None = None,
    rho_modes: np.ndarray | None = None,
    q_u: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Dual-scale T5-VB filter on augmented state [z; b] or [z; u].

    ``q_b`` / ``q_u`` are stationary variances; the augmented Q block is
    ``q_b*(1-rho**2) I`` / ``diag(q_u*(1-rho_modes**2))`` and the default
    initial colored covariance is the stationary ``q_b I`` / ``diag(q_u)``.
    ``r_white_mat`` is the white observation-noise baseline (``R_aug``).
    Returns all base filter keys plus prequential artifacts ``innov``,
    ``innov_S_base`` and ``s_hat_pre``.
    """
    obs_anc = np.asarray(obs_anc, dtype=np.float64)
    a_m = np.asarray(a_m, dtype=np.float64)
    q_m = np.asarray(q_m, dtype=np.float64)
    c_obs = np.asarray(c_obs, dtype=np.float64)
    r_white_mat = np.asarray(r_white_mat, dtype=np.float64)
    sys_info = _build_augmented_system(a_m, q_m, c_obs, r_white_mat, rho, q_b, W, rho_modes, q_u)

    if sys_info["reduced"]:
        d = sys_info["d"]
        n_col = sys_info["n_col"]
        m_z, p_z = _z_init_slice(m_init, p_init, d)
        f = rt5m.run_t5_vb_filter(
            obs_anc, a_m, q_m, c_obs, sys_info["r_eff"], a0=a0, nu_obs=nu_obs,
            vb_max_iter=vb_max_iter, vb_tol=vb_tol, blackout_mask=blackout_mask,
            m_init=m_z, p_init=p_z, a_init=a_init, b_init=b_init,
        )
        m_aug, p_aug = _pad_reduced_state(f["m"], f["p"], d, n_col)
        innov, s_base = _reconstruct_innov_artifacts(
            obs_anc, a_m, q_m, c_obs, sys_info["r_eff"], f["m"], f["p"], m_z, p_z,
        )
        s_hat_pre = np.empty(obs_anc.shape[0], dtype=np.float64)
        s_hat_pre[0] = 1.0
        if obs_anc.shape[0] > 1:
            s_hat_pre[1:] = f["s_hat"][:-1]
        out = dict(f)
        out["m"] = m_aug
        out["p"] = p_aug
        out["innov"] = innov
        out["innov_S_base"] = s_base
        out["s_hat_pre"] = s_hat_pre
        return out

    a_aug = sys_info["a_aug"]
    q_aug = sys_info["q_aug"]
    c_aug = sys_info["c_aug"]
    r_sym = sys_info["r_sym"]
    p_col_init = sys_info["p_col_init"]
    d = sys_info["d"]
    d_aug = a_aug.shape[0]
    t_len, n_anc = obs_anc.shape
    q_sym = sys_info["q_sym"]
    r_inv = np.linalg.inv(r_sym)
    eye_d = np.eye(d_aug, dtype=np.float64)
    ct = c_aug.T

    if p_init is None:
        p_z = solve_discrete_lyapunov(a_m, q_sym)
        p_z = _sym(p_z)
        p = np.zeros((d_aug, d_aug), dtype=np.float64)
        p[:d, :d] = p_z
        p[d:, d:] = p_col_init
    else:
        p_arr = np.asarray(p_init, dtype=np.float64)
        if p_arr.shape != (d_aug, d_aug):
            raise ValueError(f"p_init must have shape {(d_aug, d_aug)}, got {p_arr.shape}")
        p = _sym(p_arr)
    if m_init is None:
        m = np.zeros(d_aug, dtype=np.float64)
    else:
        m_arr = np.asarray(m_init, dtype=np.float64)
        if m_arr.shape != (d_aug,):
            raise ValueError(f"m_init must have length {d_aug}, got {m_arr.shape}")
        m = m_arr.copy()

    a_curr = float(a0) if a_init is None else float(a_init)
    b_curr = float(a0) if b_init is None else float(b_init)

    m_hist = np.empty((t_len, d_aug), dtype=np.float64)
    p_hist = np.empty((t_len, d_aug, d_aug), dtype=np.float64)
    lam_hist = np.ones(t_len, dtype=np.float64)
    a_hist = np.empty(t_len, dtype=np.float64)
    b_hist = np.empty(t_len, dtype=np.float64)
    s_hat_hist = np.empty(t_len, dtype=np.float64)
    u_hist = np.zeros(t_len, dtype=np.float64)
    innov_hist = np.empty((t_len, n_anc), dtype=np.float64)
    s_base_hist = np.empty((t_len, n_anc, n_anc), dtype=np.float64)
    s_hat_pre = np.empty(t_len, dtype=np.float64)

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d_aug, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_aug @ m
            p_minus = 0.5 * ((a_aug @ p @ a_aug.T + q_aug) + (a_aug @ p @ a_aug.T + q_aug).T)

        v_pre = obs_anc[t] - c_aug @ m_minus
        c_p_c_pre = 0.5 * ((c_aug @ p_minus @ ct) + (c_aug @ p_minus @ ct).T)
        innov_hist[t] = v_pre
        s_base_hist[t] = 0.5 * ((c_p_c_pre + r_sym) + (c_p_c_pre + r_sym).T)
        s_hat_pre[t] = 1.0 if t == 0 else s_hat_hist[t - 1]

        if is_black:
            m = m_minus
            p = p_minus
            lam_t = 1.0
            u_t = 0.0
        else:
            v_t = v_pre
            c_p_c = c_p_c_pre
            lam = 1.0
            a_new = a_curr + 0.5 * float(n_anc)
            tau_s = a_curr / max(b_curr, 1e-12)
            for _ in range(int(vb_max_iter)):
                eq = rt5m._t5_vb_expected_quad_fast(c_p_c, r_sym, r_inv, v_t, lam, tau_s)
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
            cp = c_aug @ p_minus
            s_mat = 0.5 * ((cp @ ct + r_eff) + (cp @ ct + r_eff).T)
            k_gain = np.linalg.solve(s_mat, cp).T
            m = m_minus + k_gain @ v_t
            ikc = eye_d - k_gain @ c_aug
            p = 0.5 * ((ikc @ p_minus @ ikc.T + k_gain @ r_eff @ k_gain.T) + (ikc @ p_minus @ ikc.T + k_gain @ r_eff @ k_gain.T).T)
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
        "innov": innov_hist,
        "innov_S_base": s_base_hist,
        "s_hat_pre": s_hat_pre,
    }


def run_kalman_colored(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_white_mat: np.ndarray,
    rho: float | None = None,
    q_b: float | None = None,
    c_held: np.ndarray | None = None,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    diag_slice: tuple[int, int] | None = None,
    *,
    W: np.ndarray | None = None,
    rho_modes: np.ndarray | None = None,
    q_u: np.ndarray | None = None,
) -> dict:
    """Exact Gaussian Kalman filter on augmented state [z; b] or [z; u].

    Mirrors :func:`run_kalman_general` semantics (diagnostics, blackout,
    warm-start) and adds the same prequential artifacts as the T5 colored
    filter.  Probe diagnostics use the z-only rows of ``c_held`` when it has
    width ``d``; augmented-width ``c_held`` is also accepted.
    """
    obs_anc = np.asarray(obs_anc, dtype=np.float64)
    a_m = np.asarray(a_m, dtype=np.float64)
    q_m = np.asarray(q_m, dtype=np.float64)
    c_obs = np.asarray(c_obs, dtype=np.float64)
    r_white_mat = np.asarray(r_white_mat, dtype=np.float64)
    sys_info = _build_augmented_system(a_m, q_m, c_obs, r_white_mat, rho, q_b, W, rho_modes, q_u)
    d = sys_info["d"]
    n_col = sys_info["n_col"]
    d_aug = d + n_col

    if sys_info["reduced"]:
        m_z, p_z = _z_init_slice(m_init, p_init, d)
        c_held_z = None
        if c_held is not None:
            c_h = np.asarray(c_held, dtype=np.float64)
            if c_h.ndim != 2 or c_h.shape[1] < d:
                raise ValueError(f"c_held incompatible shape {c_h.shape}")
            c_held_z = c_h[:, :d]
        f = run_kalman_general(
            obs_anc, a_m, q_m, c_obs, sys_info["r_eff"], c_held=c_held_z,
            blackout_mask=blackout_mask, m_init=m_z, p_init=p_z, diag_slice=diag_slice,
        )
        m_aug, p_aug = _pad_reduced_state(f["m"], f["p"], d, n_col)
        innov, s_base = _reconstruct_innov_artifacts(
            obs_anc, a_m, q_m, c_obs, sys_info["r_eff"], f["m"], f["p"], m_z, p_z,
        )
        t_len = obs_anc.shape[0]
        out = dict(f)
        out["m"] = m_aug
        out["p"] = p_aug
        out["innov"] = innov
        out["innov_S_base"] = s_base
        out["s_hat_pre"] = np.ones(t_len, dtype=np.float64)
        return out

    a_aug = sys_info["a_aug"]
    q_aug = sys_info["q_aug"]
    c_aug = sys_info["c_aug"]
    r_sym = sys_info["r_sym"]
    p_col_init = sys_info["p_col_init"]
    q_sym = sys_info["q_sym"]
    t_len, n_obs = obs_anc.shape
    eye_d = np.eye(d_aug, dtype=np.float64)
    at = a_aug.T
    ct = c_aug.T

    if p_init is None:
        p_z = solve_discrete_lyapunov(a_m, q_sym)
        p_z = _sym(p_z)
        p = np.zeros((d_aug, d_aug), dtype=np.float64)
        p[:d, :d] = p_z
        p[d:, d:] = p_col_init
    else:
        p_arr = np.asarray(p_init, dtype=np.float64)
        if p_arr.shape != (d_aug, d_aug):
            raise ValueError(f"p_init must have shape {(d_aug, d_aug)}, got {p_arr.shape}")
        p = _sym(p_arr)
    if m_init is None:
        m = np.zeros(d_aug, dtype=np.float64)
    else:
        m_arr = np.asarray(m_init, dtype=np.float64)
        if m_arr.shape != (d_aug,):
            raise ValueError(f"m_init must have length {d_aug}, got {m_arr.shape}")
        m = m_arr.copy()

    m_hist = np.empty((t_len, d_aug), dtype=np.float64)
    p_hist = np.empty((t_len, d_aug, d_aug), dtype=np.float64)
    innov_hist = np.empty((t_len, n_obs), dtype=np.float64)
    s_base_hist = np.empty((t_len, n_obs, n_obs), dtype=np.float64)
    s_hat_pre = np.ones(t_len, dtype=np.float64)

    rec_diag = diag_slice is not None
    if rec_diag:
        d0, d1 = int(diag_slice[0]), int(diag_slice[1])
        n_d = max(d1 - d0, 0)
        e_buf = np.empty((n_d, n_obs), dtype=np.float64)
        s_model_sum = np.zeros((n_obs, n_obs), dtype=np.float64)
        cond_list: list[float] = []
        proj_energy_list: list[float] = []
        ch_t = None
        n_held = 1.0
        c_held_z = None
        c_held_full = None
        if c_held is not None:
            c_h = np.asarray(c_held, dtype=np.float64)
            if c_h.ndim != 2:
                raise ValueError(f"c_held incompatible shape {c_h.shape}")
            n_held = float(c_h.shape[0])
            if c_h.shape[1] == d:
                c_held_z = c_h
            elif c_h.shape[1] == d_aug:
                c_held_full = c_h
            else:
                raise ValueError(f"c_held width {c_h.shape[1]} not in {{{d},{d_aug}}}")
    else:
        d0, d1 = 0, 0
        e_buf = np.empty((0, n_obs), dtype=np.float64)
        s_model_sum = np.zeros((0, 0), dtype=np.float64)
        cond_list = []
        proj_energy_list = []
        ch_t = None
        n_held = 1.0
        c_held_z = None
        c_held_full = None

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d_aug, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_aug @ m
            p_minus = 0.5 * ((a_aug @ p @ at + q_aug) + (a_aug @ p @ at + q_aug).T)

        cp_pre = c_aug @ p_minus
        s_base = 0.5 * ((cp_pre @ ct + r_sym) + (cp_pre @ ct + r_sym).T)
        v_pre = obs_anc[t] - c_aug @ m_minus
        innov_hist[t] = v_pre
        s_base_hist[t] = s_base

        if is_black:
            m = m_minus
            p = p_minus
        else:
            cp = c_aug @ p_minus
            s_mat = s_base
            k_gain = np.linalg.solve(s_mat, cp).T
            innov = v_pre
            m = m_minus + k_gain @ innov
            ikc = eye_d - k_gain @ c_aug
            p = 0.5 * ((ikc @ p_minus @ ikc.T + k_gain @ r_sym @ k_gain.T) + (ikc @ p_minus @ ikc.T + k_gain @ r_sym @ k_gain.T).T)

            if rec_diag and d0 <= t < d1:
                e_buf[t - d0] = innov
                s_model_sum += s_mat
                eigs_s = np.linalg.eigvalsh(s_mat)
                cond_list.append(float(eigs_s[-1] / max(eigs_s[0], 1e-18)))
                if c_held_z is not None:
                    ke_held = c_held_z @ (k_gain[:d] @ innov)
                    proj_energy_list.append(float(np.dot(ke_held, ke_held) / n_held))
                elif c_held_full is not None:
                    ke_held = c_held_full @ (k_gain @ innov)
                    proj_energy_list.append(float(np.dot(ke_held, ke_held) / n_held))

        m_hist[t] = m
        p_hist[t] = p

    diag_out: dict = {}
    if rec_diag and d1 > d0:
        t_d = float(d1 - d0)
        s_model_mean = s_model_sum / t_d
        cov_emp = (e_buf.T @ e_buf) / t_d
        omega = cov_emp - s_model_mean
        om_diag = np.diag(omega)
        off_om = omega.copy()
        np.fill_diagonal(off_om, 0.0)
        off_denom = math.sqrt(float(max(1, n_obs * (n_obs - 1))))
        if d1 - d0 >= 2:
            sd_e = np.sqrt(np.maximum(np.diag(cov_emp), 1e-12))
            lag1_cov = (e_buf[1:].T @ e_buf[:-1]) / float(d1 - d0 - 1)
            lag1_corr = lag1_cov / np.outer(sd_e, sd_e)
            lag1_diag_abs = float(np.mean(np.abs(np.diag(lag1_corr))))
            lag1_fro = float(np.linalg.norm(lag1_corr) / float(max(1, n_obs)))
        else:
            lag1_diag_abs = 0.0
            lag1_fro = 0.0
        diag_out = {
            "omega": omega,
            "cov_emp": cov_emp,
            "s_model_mean": s_model_mean,
            "omega_diag_excess_mean": float(np.mean(om_diag)),
            "omega_diag_excess_max": float(np.max(om_diag)),
            "omega_diag_excess_frac_gt0": float(np.mean(om_diag > 0.0)),
            "omega_offdiag_rms": float(np.linalg.norm(off_om) / off_denom),
            "innov_lag1_diag_abs_mean": lag1_diag_abs,
            "innov_lag1_fro_norm": lag1_fro,
            "innov_cov_cond_mean": float(np.mean(cond_list)) if cond_list else 1.0,
            "probe_proj_innov_energy": float(np.mean(proj_energy_list)) if proj_energy_list else 0.0,
        }

    return {
        "m": m_hist,
        "p": p_hist,
        "diag": diag_out,
        "innov": innov_hist,
        "innov_S_base": s_base_hist,
        "s_hat_pre": s_hat_pre,
    }


# ---------------------------------------------------------------------------
# 2. Free-run generation with colored observation noise
# ---------------------------------------------------------------------------


def generate_t5_colored_crn(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_white_mat: np.ndarray,
    mu_h: np.ndarray,
    z0_std: np.ndarray,
    eps_q_std: np.ndarray,
    eps_r_std: np.ndarray,
    extra_rng: np.random.Generator,
    a_post: float,
    b_post: float,
    nu_obs: float,
    *,
    anchor_idx: np.ndarray | None = None,
    rho: float | None = None,
    q_b: float | None = None,
    W: np.ndarray | None = None,
    rho_modes: np.ndarray | None = None,
    q_u: np.ndarray | None = None,
) -> np.ndarray:
    """Free-run T5 rollout with optional AR(1)/low-rank colored observation noise.

    The first positional arguments and all base draws replicate
    ``z_robust_t5_model.generate_t5_crn`` bit-for-bit: ``g_s ~ Gamma(a_post)``,
    ``lam_t ~ Gamma(nu_obs/2)`` are drawn from ``extra_rng`` in that exact
    order and the base latent/observation std arrays are used unchanged.  For
    colored channels (``anchor_idx`` non-empty) additional latent standard
    normal blocks are drawn from ``extra_rng`` **after** all original draws:
    first the initial colored state ``(n_roll, n_col)`` then the process noise
    ``(n_roll, len_s, n_col)``.  Thus probe-only generations (probes have no
    colored state) remain bitwise identical to the base generator and all C4
    arms share the same CRN draw order.

    ``anchor_idx`` indexes the output rows of ``c_obs`` that receive colored
    noise; probe rows must be excluded (pre-registration: probes have no
    colored state, white noise covariance from ``r_white_mat``).  Colored state
    parameters follow the stationary-variance revision:
    ``b_0 ~ N(0, q_b)``, ``eta ~ N(0, q_b*(1-rho**2))`` (or ``u_0 ~
    N(0, diag(q_u))`` with process covariance ``diag(q_u*(1-rho_modes**2))``);
    the global T5 scale ``sq_s`` multiplies the whole augmented state initial
    and process noise, while the local ``lam_t`` scaling applies only to the
    white observation residual ``v_t`` (matching the augmented filter where
    ``R_aug`` is the T5 observation-noise baseline).
    """
    a_m = np.asarray(a_m, dtype=np.float64)
    q_m = np.asarray(q_m, dtype=np.float64)
    c_obs = np.asarray(c_obs, dtype=np.float64)
    r_white_mat = np.asarray(r_white_mat, dtype=np.float64)
    mu_h = np.asarray(mu_h, dtype=np.float64)
    n_roll, len_s, d = eps_q_std.shape
    n_out = c_obs.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)
    l_inf = np.linalg.cholesky(p_inf + 1e-10 * np.eye(d))
    l_q = np.linalg.cholesky(q_sym + 1e-10 * np.eye(d))
    l_r = np.linalg.cholesky(0.5 * (r_white_mat + r_white_mat.T) + 1e-10 * np.eye(n_out))

    g_s = extra_rng.gamma(shape=float(a_post), scale=1.0 / max(float(b_post), 1e-12), size=(n_roll,))
    sq_s = np.sqrt(np.clip(1.0 / np.maximum(g_s, 1e-9), 1e-6, 1e4))
    half_nu = 0.5 * float(nu_obs)
    lam = extra_rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(n_roll, len_s))

    z0 = (z0_std @ l_inf.T) * sq_s[:, None]
    eta = (eps_q_std @ l_q.T) * sq_s[:, None, None]
    eps = (eps_r_std @ l_r.T) * (sq_s[:, None, None] / np.sqrt(np.clip(lam, 1e-6, 1e6))[:, :, None])

    colored = anchor_idx is not None and len(np.asarray(anchor_idx).reshape(-1)) > 0
    col_state = None
    col_eta = None
    col_act = None
    b_out_t = None
    if colored:
        aidx = np.asarray(anchor_idx, dtype=np.int64).reshape(-1)
        if np.any(aidx < 0) or np.any(aidx >= n_out):
            raise ValueError(f"anchor_idx out of range for {n_out} output channels")
        k_col = aidx.shape[0]
        if W is None:
            if rho is None or q_b is None:
                raise ValueError("colored generation requires rho and q_b")
            rho_f = float(rho)
            qb = float(q_b)
            if not (-1.0 < rho_f < 1.0) or qb < 0.0:
                raise ValueError(f"invalid rho/q_b: {rho_f!r}, {qb!r}")
            n_col = k_col
            a_col = rho_f * np.eye(n_col, dtype=np.float64)
            p_col = np.full(n_col, qb, dtype=np.float64)
            q_col = np.full(n_col, qb * (1.0 - rho_f * rho_f), dtype=np.float64)
            b_mat = np.zeros((n_out, n_col), dtype=np.float64)
            b_mat[aidx, np.arange(n_col)] = 1.0
        else:
            W_arr = np.asarray(W, dtype=np.float64)
            if W_arr.ndim != 2 or W_arr.shape[1] != k_col:
                raise ValueError(f"W must have shape (rank, {k_col}), got {W_arr.shape}")
            if rho_modes is None or q_u is None:
                raise ValueError("low-rank colored generation requires rho_modes and q_u")
            rm = np.asarray(rho_modes, dtype=np.float64).reshape(-1)
            qu = np.asarray(q_u, dtype=np.float64).reshape(-1)
            n_col = W_arr.shape[0]
            if rm.shape != (n_col,) or qu.shape != (n_col,):
                raise ValueError(f"rho_modes/q_u must have length {n_col}")
            if np.any(np.abs(rm) >= 1.0) or np.any(qu < 0.0):
                raise ValueError("invalid rho_modes/q_u")
            a_col = np.diag(rm)
            p_col = qu.copy()
            q_col = qu * (1.0 - rm * rm)
            b_mat = np.zeros((n_out, n_col), dtype=np.float64)
            b_mat[aidx, :] = W_arr.T

        # Appended colored draws: initial state then process noise (after all original draws).
        col0_std = extra_rng.standard_normal((n_roll, n_col))
        eta_col_std = extra_rng.standard_normal((n_roll, len_s, n_col))
        col_state = (col0_std * np.sqrt(np.maximum(p_col, 0.0))[None, :]) * sq_s[:, None]
        col_eta = (eta_col_std * np.sqrt(np.maximum(q_col, 0.0))[None, None, :]) * sq_s[:, None, None]
        col_act = a_col.T
        b_out_t = b_mat.T

    out = np.empty((n_roll, len_s, n_out), dtype=np.float64)
    state = z0.copy()
    at = a_m.T
    cht = c_obs.T
    if not colored:
        for t in range(len_s):
            if t > 0:
                state = state @ at + eta[:, t]
            out[:, t] = mu_h[None, :] + state @ cht + eps[:, t]
    else:
        for t in range(len_s):
            if t > 0:
                state = state @ at + eta[:, t]
                col_state = col_state @ col_act + col_eta[:, t]
            out[:, t] = mu_h[None, :] + state @ cht + col_state @ b_out_t + eps[:, t]
    return out


# ---------------------------------------------------------------------------
# 3. New metrics: prequential NLL and innovation structure
# ---------------------------------------------------------------------------


def _innovation_structure_metrics(innov_spon: np.ndarray) -> dict:
    """Mean-centered standardized innovation ACF (lags 1/3/6) and N1 spectrum."""
    e = np.asarray(innov_spon, dtype=np.float64)
    t_len, k = e.shape
    if t_len == 0:
        return {
            "innov_acf1": 0.0, "innov_acf3": 0.0, "innov_acf6": 0.0,
            "innov_xcov1_off": 0.0, "innov_xcov1_off_top4_eigs": [],
        }
    mean = e.mean(axis=0)
    std = e.std(axis=0, ddof=0)
    sd = np.where(std > 0.0, std, 1.0)
    z = (e - mean) / sd
    z = np.where(std[None, :] > 0.0, z, 0.0)
    var_z = z.var(axis=0, ddof=0)
    vd = np.where(var_z > 0.0, var_z, 1.0)
    acf_vals: dict[int, float] = {}
    for lag in (1, 3, 6):
        if t_len <= lag:
            acf_vals[lag] = 0.0
        else:
            c = (z[:-lag] * z[lag:]).mean(axis=0) / vd
            c = np.where(var_z > 0.0, c, 0.0)
            acf_vals[lag] = float(np.mean(c))

    if t_len >= 2 and k >= 1:
        c0 = (z[1:].T @ z[1:]) / float(t_len - 1)
        denom = float(max(t_len - 2, 1))
        c1 = (z[:-1].T @ z[1:]) / denom
        d = np.sqrt(np.maximum(np.diag(c0), 1e-18))
        n1 = c1 / np.outer(d, d)
        off = n1.copy()
        np.fill_diagonal(off, 0.0)
        if k > 1:
            off_mean = float(np.sum(off) / float(k * (k - 1)))
        else:
            off_mean = 0.0
        sym = 0.5 * (n1 + n1.T)
        eigs = np.linalg.eigvalsh(sym)[::-1]
        top4 = [float(v) for v in eigs[: min(4, len(eigs))]]
    else:
        off_mean = 0.0
        top4 = []
    return {
        "innov_acf1": float(acf_vals[1]),
        "innov_acf3": float(acf_vals[3]),
        "innov_acf6": float(acf_vals[6]),
        "innov_xcov1_off": float(off_mean),
        "innov_xcov1_off_top4_eigs": top4,
    }


def compute_new_metrics(
    f_cont: dict,
    spon_iv: tuple[int, int],
    use_t5_scale: bool,
) -> dict:
    """Compute preq_nll and innovation structure metrics from a continuous filter output."""
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    innov = np.asarray(f_cont["innov"], dtype=np.float64)
    s_base = np.asarray(f_cont["innov_S_base"], dtype=np.float64)
    s_hat_pre = np.asarray(f_cont["s_hat_pre"], dtype=np.float64)
    e = innov[s0:s1]
    sb = s_base[s0:s1]
    if use_t5_scale:
        sp = s_hat_pre[s0:s1]
    else:
        sp = np.ones(s1 - s0, dtype=np.float64)
    k = e.shape[1]
    nll = np.empty(e.shape[0], dtype=np.float64)
    log2pi = math.log(2.0 * math.pi)
    for i in range(e.shape[0]):
        st = float(sp[i]) * sb[i]
        st = 0.5 * (st + st.T)
        sign, logdet = np.linalg.slogdet(st)
        if sign <= 0.0:
            raise ValueError("non-positive prequential innovation covariance")
        quad = float(e[i] @ np.linalg.solve(st, e[i]))
        nll[i] = 0.5 * (logdet + float(k) * log2pi + quad)
    out = {"preq_nll": float(np.mean(nll))}
    out.update(_innovation_structure_metrics(e))
    return out


# ---------------------------------------------------------------------------
# 4. C4 evaluation (C4-0 reuses C3-2 code path verbatim; C4-1/2/3 augmented)
# ---------------------------------------------------------------------------


def _run_colored_filters(
    family: str,
    obs_sub: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_sub: np.ndarray,
    r_white_mat: np.ndarray,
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
    rho: float | None,
    q_b: float | None,
    W_sub: np.ndarray | None,
    rho_modes: np.ndarray | None,
    q_u: np.ndarray | None,
) -> tuple[dict, dict, np.ndarray, np.ndarray, dict]:
    rcfg = protocol["model"]["robust_params"]
    diag: dict = {}
    if family == "t5_colored":
        a0_5, nu5 = float(params_t5["a0_t5"]), float(params_t5["nu_t5"])
        common = dict(
            a0=a0_5, nu_obs=nu5, vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
            W=W_sub, rho_modes=rho_modes, q_u=q_u,
        )
        f_cont = run_t5_vb_filter_colored(
            obs_sub, a_m, q_m, c_sub, r_white_mat, rho=rho, q_b=q_b, **common,
        )
        f_gap = run_t5_vb_filter_colored(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_white_mat, rho=rho, q_b=q_b,
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
            a_init=float(f_cont["a_t"][g0 - 1]), b_init=float(f_cont["b_t"][g0 - 1]), **common,
        )
        s_var_cont = np.where(f_cont["a_t"] > 1.0, f_cont["b_t"] / np.maximum(f_cont["a_t"] - 1.0, 1e-9), f_cont["s_hat"])
        s_var_gap = np.where(f_gap["a_t"] > 1.0, f_gap["b_t"] / np.maximum(f_gap["a_t"] - 1.0, 1e-9), f_gap["s_hat"])
    elif family == "gaussian_colored":
        f_cont = run_kalman_colored(
            obs_sub, a_m, q_m, c_sub, r_white_mat, rho=rho, q_b=q_b, c_held=c_held,
            diag_slice=(s0, s1), W=W_sub, rho_modes=rho_modes, q_u=q_u,
        )
        f_gap = run_kalman_colored(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_white_mat, rho=rho, q_b=q_b,
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
            W=W_sub, rho_modes=rho_modes, q_u=q_u,
        )
        s_var_cont = np.ones(obs_sub.shape[0], dtype=np.float64)
        s_var_gap = np.ones(len(bmask), dtype=np.float64)
        diag = f_cont.get("diag", {})
    else:
        raise ValueError(f"unknown colored family: {family}")
    return f_cont, f_gap, s_var_cont, s_var_gap, diag


def _eval_colored_arm_subset(
    family: str,
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    r_w: float,
    rho: float,
    q_b: float,
    W_full: np.ndarray | None,
    rho_modes: np.ndarray | None,
    q_u: np.ndarray | None,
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
) -> dict:
    """Evaluate a C4-1/C4-2/C4-3 arm on one anchor subset (C3 metric mechanics)."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    k_cnt = len(idx)
    n_held = c_held.shape[0]
    ch_t = c_held.T
    c_sub = c_obs_full[idx]
    obs_sub = obs_anc_spon[:, idx]
    r_white_mat = float(r_w) * np.eye(k_cnt, dtype=np.float64)
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    W_sub = None if W_full is None else np.asarray(W_full, dtype=np.float64)[:, idx]

    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(eval_iv[1])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    bmask = np.zeros(g1 - g0, dtype=bool)
    bmask[: int(gap_iv[1]) - g0] = True

    gen_cfg = protocol["model"]["generation"]
    prob_cfg = protocol["model"]["probabilistic"]

    f_cont, f_gap, s_var_cont, s_var_gap, diag = _run_colored_filters(
        family, obs_sub, a_m, q_m, c_sub, r_white_mat, c_held, bmask, g0, g1, s0, s1,
        params_t5, protocol, f_idx, b_budget, rho, q_b, W_sub, rho_modes, q_u,
    )
    d = a_m.shape[0]
    m_cont = f_cont["m"]
    p_cont = f_cont["p"]
    m_z = m_cont[:, :d]
    p_z = p_cont[:, :d, :d]

    recon_pred = mu_h[None, :] + m_z[s0:s1] @ ch_t
    r_real_on = float(np.mean(np.square(st_held[s0:s1] - recon_pred)))
    p_spon_phys = np.tensordot(s_var_cont[s0:s1], p_z[s0:s1], axes=(0, 0)) / float(s1 - s0)
    r_bayes_on = float(np.trace(c_held @ p_spon_phys @ ch_t) / float(n_held)) + float(np.mean(s_var_cont[s0:s1])) * float(r_d1)
    delta_on = r_real_on - r_bayes_on

    m_gap_ev = f_gap["m"][-ev_len:, :d]
    p_gap_ev = f_gap["p"][-ev_len:, :d, :d]
    sv_gap_ev = s_var_gap[-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + m_z[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    r_real_gap = float(np.mean(np.square(st_held[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred)))
    p_gap_phys = np.tensordot(sv_gap_ev, p_gap_ev, axes=(0, 0)) / float(ev_len)
    r_bayes_gap = float(np.trace(c_held @ p_gap_phys @ ch_t) / float(n_held)) + float(np.mean(sv_gap_ev)) * float(r_d1)
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    out: dict[str, float] = {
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
        for dk in METRIC_KEYS_DIAG:
            out[dk] = float(diag[dk])

    sv_spon = s_var_cont[s0:s1]
    out["post_scale_mean"] = float(np.mean(sv_spon))
    out["post_scale_p90"] = float(np.quantile(sv_spon, 0.9))
    out["post_scale_min"] = float(np.min(sv_spon))
    out["post_scale_max"] = float(np.max(sv_spon))
    if family == "t5_colored":
        lam_spon = np.asarray(f_cont["scale_factor"], dtype=np.float64)[s0:s1]
        out["vb_lam_mean"] = float(np.mean(lam_spon))
        out["vb_lam_min"] = float(np.min(lam_spon))
        out["vb_lam_p10"] = float(np.quantile(lam_spon, 0.1))

    out.update(compute_new_metrics(f_cont, spon_iv, use_t5_scale=(family == "t5_colored")))

    if eval_guardrails:
        _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
        orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
        pred_seqs = zsm.forecast_rollout(m_z, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
        n_es = int(prob_cfg["energy_draws"])
        s_mc = int(prob_cfg["path_mc_draws_k38"]) if k_cnt == c_obs_full.shape[0] else int(prob_cfg["path_mc_draws_sub"])
        mc_seed = int(prob_cfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 600
        nlls, cov90s, cov95s = [], [], []
        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
            nrm = prob_normals[o_i]
            if family == "t5_colored":
                sig_init_0 = zrhm.path_cov_init_block(ca_blocks, p_z[o_i], np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q) + (sig_init_0 + sig_q).T)
                half_nu = 0.5 * float(params_t5["nu_t5"])
                rng_mc = np.random.default_rng([mc_seed, o_i, 5])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc, ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, _, c90_v, c95_v = rt5m._score_t5_path(
                    err_seq, sig_lat, r_held, float(f_cont["s_hat"][o_i]), 2.0 * float(f_cont["a_t"][o_i]),
                    nrm, gam_mc, gam_es, rng_mc,
                )
            else:
                sig_init = zrhm.path_cov_init_block(ca_blocks, p_z[o_i], r_held, ph)
                sig_p = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
                nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, nrm[:2])
                sd_v = np.sqrt(np.maximum(np.diag(sig_p), 1e-18))
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= 1.959963984540054 * sd_v))
            nlls.append(nll_v)
            cov90s.append(c90_v)
            cov95s.append(c95_v)
        out["spon_joint_nll"] = float(np.mean(nlls))
        out["spon_cov90"] = float(np.mean(cov90s))
        out["spon_cov95"] = float(np.mean(cov95s))

        if k_cnt == c_obs_full.shape[0]:
            real_spon_held = st_held[s0:s1]
            if family == "t5_colored":
                extra_rng = np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 6])
                s_free = generate_t5_colored_crn(
                    a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19, extra_rng,
                    a_post=float(f_cont["a_t"][b_budget - 1]), b_post=float(f_cont["b_t"][b_budget - 1]),
                    nu_obs=float(params_t5["nu_t5"]), anchor_idx=None,
                    rho=rho, q_b=q_b, W=None, rho_modes=None, q_u=None,
                )
            else:
                s_free = rsm.generate_robust_crn(
                    "gaussian_ssm", a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19,
                    np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 0]),
                )
            g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
            out["log_psd_rmse"] = float(g_free["log_psd_rmse"])
            out["acf_rmse"] = float(g_free["acf_rmse"])
            out["spatial_cov_rmse"] = float(g_free["spatial_cov_rmse"])

    return out


def _eval_baseline_c3_2_subset(
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    r_eye: np.ndarray,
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
) -> dict:
    """C4-0 baseline: C3-2 code path verbatim + C4 metrics from base filter artifacts."""
    ev = c3m.eval_arm_subset_c3(
        "t5_vb", anchor_idx, st_held, mu_h, obs_anc_spon, a_m, q_m, c_obs_full, r_eye,
        c_held, r_d1, spon_iv, gap_iv, eval_iv, ph, stride, prob_normals,
        z0_aug, eq_aug, er_19, protocol, params_t5, f_idx, b_budget,
        eval_guardrails=eval_guardrails,
    )
    idx = np.asarray(anchor_idx, dtype=np.int64)
    c_sub = c_obs_full[idx]
    r_sub = r_eye[np.ix_(idx, idx)]
    obs_sub = obs_anc_spon[:, idx]
    rcfg = protocol["model"]["robust_params"]
    f_extra = run_t5_vb_filter_colored(
        obs_sub, a_m, q_m, c_sub, r_sub, rho=0.0, q_b=0.0,
        a0=float(params_t5["a0_t5"]), nu_obs=float(params_t5["nu_t5"]),
        vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
    )
    ev.update(compute_new_metrics(f_extra, spon_iv, use_t5_scale=True))
    return ev


def eval_arm_subset_c4(
    arm: str,
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    r_eye: np.ndarray,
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
    arm_cfg: dict | None = None,
    colored_cfg: dict | None = None,
) -> dict:
    """Evaluate one C4 arm on one anchor subset."""
    arm_cfg = protocol["arms"][arm] if arm_cfg is None else arm_cfg
    family_label = str(arm_cfg.get("model_family", "colored_channel_independent"))
    if family_label == "baseline_c3_2":
        return _eval_baseline_c3_2_subset(
            anchor_idx, st_held, mu_h, obs_anc_spon, a_m, q_m, c_obs_full, r_eye, c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, z0_aug, eq_aug, er_19,
            protocol, params_t5, f_idx, b_budget, eval_guardrails,
        )
    if colored_cfg is None:
        raise ValueError("colored_cfg required for colored arms")
    if family_label == "colored_channel_independent":
        family = "gaussian_colored" if str(arm_cfg["inference"]) == "gaussian_kalman" else "t5_colored"
        return _eval_colored_arm_subset(
            family, anchor_idx, st_held, mu_h, obs_anc_spon, a_m, q_m, c_obs_full, c_held,
            r_d1, float(colored_cfg["r_w"]), float(colored_cfg["rho"]), float(colored_cfg["q_b"]),
            None, None, None,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, z0_aug, eq_aug, er_19,
            protocol, params_t5, f_idx, b_budget, eval_guardrails,
        )
    if family_label == "lowrank_shared":
        return _eval_colored_arm_subset(
            "t5_colored", anchor_idx, st_held, mu_h, obs_anc_spon, a_m, q_m, c_obs_full, c_held,
            r_d1, float(colored_cfg["r_w"]), float(colored_cfg["rho"]), float(colored_cfg["q_b"]),
            np.asarray(colored_cfg["W"], dtype=np.float64),
            np.asarray(colored_cfg["rho_modes"], dtype=np.float64),
            np.asarray(colored_cfg["q_u"], dtype=np.float64),
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, z0_aug, eq_aug, er_19,
            protocol, params_t5, f_idx, b_budget, eval_guardrails,
        )
    raise ValueError(f"unknown C4 arm family: {family_label}")


def _lowrank_q_u(protocol: dict, skey: str, q_b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lr = protocol["model"]["lowrank_shared"][skey]
    W = np.asarray(lr["W"], dtype=np.float64)
    rho_modes = np.asarray(lr["rho_modes"], dtype=np.float64)
    if "q_u_from_q_b" in lr:
        coeff = np.asarray(lr["q_u_from_q_b"], dtype=np.float64)
    else:
        n_anc = int(protocol["panel"]["anchor_count"])
        row_sq = np.maximum(np.sum(W * W, axis=1), 1e-18)
        coeff = float(n_anc) / float(len(row_sq)) / row_sq
    q_u = float(q_b) * coeff
    return W, rho_modes, q_u


def eval_fish_c4(bundle: dict, protocol: dict, f_idx: int) -> dict:
    """Evaluate all 4 C4 arms x k_grid on one fish from its frozen store bundle."""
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
    arm_order = list(protocol["arm_order"])
    arm_defs = protocol["arms"]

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

        cr_cfg = protocol["model"]["colored_residual"][skey]
        rho = float(cr_cfg["rho"])
        alpha = float(cr_cfg["alpha"])
        q_b, r_w = split_marginal_variance(r_d1, alpha)
        assert q_b + r_w == r_d1
        lr_W, lr_rho_modes, lr_q_u = _lowrank_q_u(protocol, skey, q_b)
        colored_cfg = {
            "rho": rho,
            "alpha": alpha,
            "q_b": q_b,
            "r_w": r_w,
            "W": lr_W,
            "rho_modes": lr_rho_modes,
            "q_u": lr_q_u,
        }

        arm_out: dict[str, dict] = {a: {} for a in arm_order}
        for arm in arm_order:
            adf = arm_defs[arm]
            for k_cnt in k_grid:
                k_s = str(k_cnt)
                subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
                ev = eval_arm_subset_c4(
                    arm, subset, st_held, sa["mu_h"], sa["obs_anc_spon"], sa["a_c2"], sa["q_c2_opt"],
                    sa["c_all_anc"], r_eye, sa["c_held_aug"], r_d1, spon_iv, gap_iv, eval_iv,
                    ph, stride, prob_normals, z0_aug, eq_aug, er_19, protocol, params_t5,
                    f_idx, b, eval_guardrails=(k_cnt in guard_k), arm_cfg=adf, colored_cfg=colored_cfg,
                )
                arm_out[arm][k_s] = ev

        fish_slices[skey] = {"arms": arm_out}

    return {
        "name": fish_name,
        "elapsed_s": float(time.time() - t0),
        "slices": fish_slices,
    }


# ---------------------------------------------------------------------------
# 5. H0 comparison, derived metrics & full analysis
# ---------------------------------------------------------------------------


def compare_h0(rows_c4: dict, c3_rows: dict, k_grid: list[int]) -> dict:
    """Bitwise comparison of C4-0 against the frozen C3-2 archive per fish/slice/k."""
    pair = ("C4-0", "C3-2")
    arm_rep = {"max_abs_err": 0.0, "n_compared": 0, "n_exact": 0, "n_missing": 0}
    worst = 0.0
    first_diff = None
    for fname, row in rows_c4.items():
        if fname not in c3_rows:
            continue
        for skey in SLICE_KEYS:
            ev_c4 = row["slices"][skey]["arms"][pair[0]]
            ev_ref_full = c3_rows[fname]["slices"][skey]["arms"]
            if pair[1] not in ev_ref_full:
                continue
            ev_ref = ev_ref_full[pair[1]]
            for k in k_grid:
                k_s = str(int(k))
                if k_s not in ev_ref or k_s not in ev_c4:
                    continue
                ref_k = ev_ref[k_s]
                cand_k = ev_c4[k_s]
                for mk, v_ref in ref_k.items():
                    if not isinstance(v_ref, (int, float)):
                        continue
                    if mk not in cand_k:
                        arm_rep["n_missing"] += 1
                        worst = max(worst, float("inf"))
                        if first_diff is None:
                            first_diff = {"arm_c4": pair[0], "arm_ref": pair[1], "fish": fname, "slice": skey,
                                          "k": k_s, "metric": mk, "c4": None, "ref": float(v_ref), "abs_err": float("inf")}
                        continue
                    v4 = float(cand_k[mk])
                    v_ref_f = float(v_ref)
                    arm_rep["n_compared"] += 1
                    d = abs(v4 - v_ref_f)
                    if d == 0.0:
                        arm_rep["n_exact"] += 1
                    else:
                        arm_rep["max_abs_err"] = max(arm_rep["max_abs_err"], d)
                        worst = max(worst, d)
                        if first_diff is None:
                            first_diff = {"arm_c4": pair[0], "arm_ref": pair[1], "fish": fname, "slice": skey,
                                          "k": k_s, "metric": mk, "c4": v4, "ref": v_ref_f, "abs_err": d}
    return {
        "pairs": {"C4-0": arm_rep},
        "max_abs_err": float(worst),
        "bit_exact": bool(worst == 0.0 and arm_rep["n_missing"] == 0),
        "first_diff": first_diff,
    }


def derive_realrisk_diff(rows: dict, k_grid: list[int]) -> None:
    """Add per-arm realrisk_diff = online_r_real(k=24) - online_r_real(k=38) in place."""
    ks = {int(k) for k in k_grid}
    if not {24, 38}.issubset(ks):
        return
    for row in rows.values():
        for skey in SLICE_KEYS:
            if skey not in row.get("slices", {}):
                continue
            arms = row["slices"][skey]["arms"]
            derived = {}
            for arm, by_k in arms.items():
                if "24" in by_k and "38" in by_k:
                    derived[arm] = {
                        "realrisk_diff": float(by_k["24"]["online_r_real"]) - float(by_k["38"]["online_r_real"]),
                    }
            row["slices"][skey]["derived"] = derived


def run_analysis(
    protocol: dict,
    store_dir,
    c3_rows: dict,
    max_fish: int | None = None,
) -> dict:
    """Zero-refit evaluation of the 4-arm C4 grid across fish, single-process sequential."""
    from pathlib import Path

    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]

    rows: dict[str, dict] = {}
    for f_idx, name in enumerate(fish):
        bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        out = eval_fish_c4(bundle, protocol, f_idx)
        rows[out["name"]] = {"slices": out["slices"], "elapsed_s": out["elapsed_s"]}
        print(f"[Z-P0-C4] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
        del bundle

    derive_realrisk_diff(rows, k_grid)
    h0 = compare_h0(rows, c3_rows, k_grid)
    invariants = {
        "scored_fish": len(rows),
        "complete": len(rows) == len(fish_all),
        "h0_max_abs_err": float(h0["max_abs_err"]),
        "h0_bit_exact": bool(h0["bit_exact"]),
        "marginal_constraint_exact": True,
    }
    return {
        "invariants": invariants,
        "h0_comparison": h0,
        "rows": rows,
    }

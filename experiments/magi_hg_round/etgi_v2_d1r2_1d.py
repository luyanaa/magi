"""Unified d=1 Exp-Poisson / Exp-NB engine for D1-R Phase 2 (P2-A and P2-B).

Provides:
  - Laplace-1 (exact analytic gradient + unified Mode certificate)
  - Laplace-2 (exact O(T) Edgeworth correction B4 + B31 + B32 + dense O(T^2) ref)
  - Laplace-IS (CRN antithetic importance sampling with ESS diagnostics)
  - Exact 1D HMM Grid MLE (exact Fisher-identity analytic gradients incl. log r)
  - Exact closed-form moments, lag autocovariance, and 3 predictive NLL metrics
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import betainc, digamma, expit, gammaln, logsumexp

from experiments.magi_hg_round import etgi_v1_common as C1
from experiments.magi_hg_round import etgi_v2_d1r_common as P1
from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
from experiments.magi_hg_round import etgi_v2_d1r2_common as R2

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Numba helpers: Exp-Poisson / Exp-NB exact derivatives & O(T) Laplace-2
# ---------------------------------------------------------------------------

@njit(cache=True)
def _expit_s(x):
    if x >= 0.0:
        e = math.exp(-min(x, 500.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(x, -500.0))
    return e / (1.0 + e)


@njit(cache=True)
def _log1pexp_s(x):
    if x > 0.0:
        return x + math.log1p(math.exp(-min(x, 500.0)))
    return math.log1p(math.exp(max(x, -500.0)))


@njit(cache=True)
def _obs_nll_derivs(yv, loglam, is_nb, rj, log_rj, y_lf):
    """Return (ok, nll, g1, g2, g3, g4) wrt eta."""
    if loglam > 500.0 or not math.isfinite(loglam):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    if not is_nb:
        lam = math.exp(loglam)
        if not math.isfinite(lam):
            return False, 0.0, 0.0, 0.0, 0.0, 0.0
        nll = lam - yv * loglam + y_lf
        return math.isfinite(nll), nll, lam - yv, lam, lam, lam
    # NB: stable log-space parameterization
    diff = loglam - log_rj
    p = _expit_s(diff)
    q = 1.0 - p
    log_p = -_log1pexp_s(-diff)
    log_q = -_log1pexp_s(diff)
    # r_const = gammaln(r) - gammaln(y+r) passed in via y_lf for NB!
    nll = y_lf - rj * log_q - yv * log_p
    yr = yv + rj
    pq = p * q
    g1 = yr * p - yv
    g2 = yr * pq
    g3 = g2 * (1.0 - 2.0 * p)
    g4 = g2 * (1.0 - 6.0 * pq)
    return math.isfinite(nll), nll, g1, g2, g3, g4


@njit(cache=True)
def _traj_eval_fgh_1d(z, y, y_const, A, Q, mu0, V0, C, b, logdt, eta_cap, is_nb, r, log_r):
    T = z.shape[0]
    M = C.shape[0]
    invQ = 1.0 / Q
    invV0 = 1.0 / V0
    g = np.zeros(T, dtype=np.float64)
    diag = np.zeros(T, dtype=np.float64)
    sub = np.empty(max(T - 1, 0), dtype=np.float64)
    f = 0.5 * (LOG2PI + math.log(V0) + (z[0] - mu0) * (z[0] - mu0) * invV0)
    g[0] += (z[0] - mu0) * invV0
    diag[0] += invV0
    if T > 1:
        A2Q = A * A * invQ
        negAQ = -A * invQ
        f += 0.5 * (T - 1) * (LOG2PI + math.log(Q))
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            f += 0.5 * rt * rt * invQ
            g[t + 1] += rt * invQ
            g[t] -= A * rt * invQ
            diag[t] += A2Q
            diag[t + 1] += invQ
            sub[t] = negAQ
    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = C[j] * zt + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0, g, diag, sub
            ok, nll, g1, g2, _, _ = _obs_nll_derivs(y[t, j], logdt + eta, is_nb, r[j], log_r[j], y_const[t, j])
            if not ok:
                return False, 0.0, g, diag, sub
            cj = C[j]
            f += nll
            g[t] += cj * g1
            diag[t] += cj * cj * g2
    return math.isfinite(f), f, g, diag, sub


@njit(cache=True)
def _traj_obj_1d(z, y, y_const, A, Q, mu0, V0, C, b, logdt, eta_cap, is_nb, r, log_r):
    T = z.shape[0]
    M = C.shape[0]
    invQ = 1.0 / Q
    invV0 = 1.0 / V0
    f = 0.5 * (LOG2PI + math.log(V0) + (z[0] - mu0) * (z[0] - mu0) * invV0)
    if T > 1:
        f += 0.5 * (T - 1) * (LOG2PI + math.log(Q))
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            f += 0.5 * rt * rt * invQ
    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = C[j] * zt + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0
            ok, nll, _, _, _, _ = _obs_nll_derivs(y[t, j], logdt + eta, is_nb, r[j], log_r[j], y_const[t, j])
            if not ok:
                return False, 0.0
            f += nll
    return math.isfinite(f), f


@njit(cache=True)
def _solve_mode_1d(
    z_init, y, y_const, A, Q, mu0, V0, C, b, logdt, eta_cap, is_nb, r, log_r,
    max_iter, nd_err_tol, step_inf_tol, scaled_grad_tol, armijo_c1, max_bt,
):
    T = z_init.shape[0]
    z = z_init.copy()
    n_bt = 0
    for it in range(max_iter):
        ok, obj, g, diag, sub = _traj_eval_fgh_1d(z, y, y_const, A, Q, mu0, V0, C, b, logdt, eta_cap, is_nb, r, log_r)
        if not ok:
            return False, 1, it, z, 0.0, 0.0, 0.0, 0.0, 0.0, n_bt, False, np.zeros(T), np.zeros(max(T - 1, 0))
        spd_ok, Ld, Ls = L1._tri_chol(diag, sub)
        if not spd_ok:
            return False, 2, it, z, obj, 0.0, 0.0, 0.0, 0.0, n_bt, False, Ld, Ls
        dz = L1._tri_solve(Ld, Ls, -g)
        g_inf = 0.0
        d_max = 1.0
        step_inf = 0.0
        nd2 = 0.0
        for t in range(T):
            ag = abs(g[t])
            if ag > g_inf:
                g_inf = ag
            ad = abs(diag[t])
            if ad > d_max:
                d_max = ad
            ast = abs(dz[t])
            if ast > step_inf:
                step_inf = ast
            nd2 += -g[t] * dz[t]
        if nd2 < 0.0:
            nd2 = 0.0
        nd_err = 0.5 * nd2
        scaled_g = g_inf / d_max
        if (nd_err <= nd_err_tol) and (step_inf <= step_inf_tol) and (scaled_g <= scaled_grad_tol):
            return True, 0, it, z, obj, g_inf, scaled_g, step_inf, nd_err, n_bt, True, Ld, Ls
        gT = -nd2
        alpha = 1.0
        accepted = False
        z_try = np.empty(T, dtype=np.float64)
        for _ in range(max_bt):
            for t in range(T):
                z_try[t] = z[t] + alpha * dz[t]
            ok_t, obj_t = _traj_obj_1d(z_try, y, y_const, A, Q, mu0, V0, C, b, logdt, eta_cap, is_nb, r, log_r)
            if ok_t and obj_t <= obj + armijo_c1 * alpha * gT + 1.0e-13 * max(1.0, abs(obj)):
                z = z_try.copy()
                accepted = True
                break
            alpha *= 0.5
            n_bt += 1
        if not accepted:
            return False, 3, it, z, obj, g_inf, scaled_g, step_inf, nd_err, n_bt, True, Ld, Ls
    ok, obj, g, diag, sub = _traj_eval_fgh_1d(z, y, y_const, A, Q, mu0, V0, C, b, logdt, eta_cap, is_nb, r, log_r)
    if not ok:
        return False, 1, max_iter, z, 0.0, 0.0, 0.0, 0.0, 0.0, n_bt, False, np.zeros(T), np.zeros(max(T - 1, 0))
    spd_ok, Ld, Ls = L1._tri_chol(diag, sub)
    if not spd_ok:
        return False, 2, max_iter, z, obj, 0.0, 0.0, 0.0, 0.0, n_bt, False, Ld, Ls
    dz = L1._tri_solve(Ld, Ls, -g)
    g_inf = 0.0
    d_max = 1.0
    step_inf = 0.0
    nd2 = 0.0
    for t in range(T):
        ag = abs(g[t])
        if ag > g_inf:
            g_inf = ag
        ad = abs(diag[t])
        if ad > d_max:
            d_max = ad
        ast = abs(dz[t])
        if ast > step_inf:
            step_inf = ast
        nd2 += -g[t] * dz[t]
    nd2 = max(nd2, 0.0)
    nd_err = 0.5 * nd2
    scaled_g = g_inf / d_max
    cert_ok = (nd_err <= nd_err_tol) and (step_inf <= step_inf_tol) and (scaled_g <= scaled_grad_tol)
    return cert_ok, (0 if cert_ok else 4), max_iter, z, obj, g_inf, scaled_g, step_inf, nd_err, n_bt, True, Ld, Ls


@njit(cache=True)
def _traj_lap2_correction_numba(z, y, y_const, C, b, logdt, is_nb, r, log_r, Ld, Ls):
    """Exact O(T) Laplace-2 Edgeworth correction c2 = B4 + B31 + B32."""
    T = z.shape[0]
    M = C.shape[0]
    S, _ = L1._tri_takahashi(Ld, Ls)
    g3 = np.zeros(T, dtype=np.float64)
    g4 = np.zeros(T, dtype=np.float64)
    for t in range(T):
        zt = z[t]
        for j in range(M):
            cj = C[j]
            eta = cj * zt + b[j]
            ok, _, _, _, d3, d4 = _obs_nll_derivs(y[t, j], logdt + eta, is_nb, r[j], log_r[j], y_const[t, j])
            if not ok:
                return False, 0.0, 0.0, 0.0, 0.0
            c3 = cj * cj * cj
            g3[t] += c3 * d3
            g4[t] += c3 * cj * d4

    # B4 = -1/8 * sum_t g4[t] * S[t]^2
    b4 = 0.0
    for t in range(T):
        b4 -= 0.125 * g4[t] * S[t] * S[t]

    # B31 = 1/8 * v^T H^-1 v = 1/8 * ||L^-1 v||^2 where v[t] = g3[t] * S[t]
    y_fwd = np.empty(T, dtype=np.float64)
    y_fwd[0] = (g3[0] * S[0]) / Ld[0]
    b31_sq = y_fwd[0] * y_fwd[0]
    for t in range(1, T):
        vt = g3[t] * S[t]
        yt = (vt - Ls[t - 1] * y_fwd[t - 1]) / Ld[t]
        y_fwd[t] = yt
        b31_sq += yt * yt
    b31 = 0.125 * b31_sq

    # B32 = 1/12 * sum_{s,t} g3[s] g3[t] S[s,t]^3 via exact semiseparable recursion
    a_prev = 0.0
    b32 = 0.0
    for t in range(T):
        if t > 0:
            qt = -Ls[t - 1] / Ld[t - 1]
            a_prev = (qt * qt * qt) * (a_prev + g3[t - 1])
        st = S[t]
        b32 += (st * st * st) * g3[t] * (g3[t] + 2.0 * a_prev)
    b32 /= 12.0
    c2 = b4 + b31 + b32
    return math.isfinite(c2), c2, b4, b31, b32


@njit(cache=True)
def _traj_lap1_grad_nb_numba(z, y, y_const, A, Q, mu0, V0, C, b, logdt, is_nb, r, log_r, psi_r, psi_yr, Ld, Ls):
    """Exact Laplace-1 logdet + partial + implicit gradient for Exp-Poisson or Exp-NB."""
    T = z.shape[0]
    M = C.shape[0]
    invQ = 1.0 / Q
    invV0 = 1.0 / V0
    invQ2 = invQ * invQ
    invV02 = invV0 * invV0
    logdet = 0.0
    for t in range(T):
        logdet += 2.0 * math.log(Ld[t])
    S, Roff = L1._tri_takahashi(Ld, Ls)

    r0 = z[0] - mu0
    g_mu0 = -r0 * invV0
    g_V0 = 0.5 * (invV0 - r0 * r0 * invV02) - 0.5 * S[0] * invV02
    g_A = 0.0
    g_Q = 0.0
    if T > 1:
        g_Q += 0.5 * (T - 1) * invQ
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            g_A -= rt * invQ * z[t]
            g_Q -= 0.5 * rt * rt * invQ2
            g_A += invQ * (A * S[t] - Roff[t])
            g_Q += 0.5 * invQ2 * (-S[t + 1] - A * A * S[t] + 2.0 * A * Roff[t])

    g_C = np.zeros(M, dtype=np.float64)
    g_b = np.zeros(M, dtype=np.float64)
    g_logr = np.zeros(M, dtype=np.float64)
    ell_z = np.zeros(T, dtype=np.float64)
    d1_tab = np.empty((T, M), dtype=np.float64)
    d2_tab = np.empty((T, M), dtype=np.float64)
    d1_dr_tab = np.empty((T, M), dtype=np.float64)

    for t in range(T):
        zt = z[t]
        st = S[t]
        acc_ell = 0.0
        for j in range(M):
            cj = C[j]
            loglam = logdt + cj * zt + b[j]
            _, _, d1, d2, d3, _ = _obs_nll_derivs(y[t, j], loglam, is_nb, r[j], log_r[j], y_const[t, j])
            d1_tab[t, j] = d1
            d2_tab[t, j] = d2
            g_C[j] += d1 * zt + 0.5 * st * (2.0 * cj * d2 + cj * cj * zt * d3)
            g_b[j] += d1 + 0.5 * st * cj * cj * d3
            acc_ell += cj * cj * cj * d3
            if is_nb:
                rj = r[j]
                diff = loglam - log_r[j]
                p = _expit_s(diff)
                q = 1.0 - p
                log_q = -_log1pexp_s(diff)
                yv = y[t, j]
                # d(-log p)/dlog r
                g_logr[j] += rj * (psi_r[j] - psi_yr[t, j] - log_q) + yv * q - rj * p
                # d(d1)/dlog r = r * (p - (y+r)*p*q/r) = p*(r - (y+r)*q)
                d1_dlogr = p * (rj - (yv + rj) * q)
                d1_dr_tab[t, j] = d1_dlogr
                # d(d2)/dlog r = r * (pq + (y+r)*(-pq(1-2p))/r) = pq * (r - (y+r)*(1-2p))
                d2_dlogr = (p * q) * (rj - (yv + rj) * (1.0 - 2.0 * p))
                g_logr[j] += 0.5 * st * cj * cj * d2_dlogr
        ell_z[t] = 0.5 * st * acc_ell

    w = L1._tri_solve(Ld, Ls, ell_z)
    g_mu0 += w[0] * invV0
    g_V0 += w[0] * r0 * invV02
    if T > 1:
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            vt = w[t + 1] - A * w[t]
            g_A += invQ * (vt * z[t] + w[t] * rt)
            g_Q += invQ2 * vt * rt
    for t in range(T):
        wt = w[t]
        zt = z[t]
        for j in range(M):
            cj = C[j]
            g_C[j] -= wt * (d1_tab[t, j] + cj * zt * d2_tab[t, j])
            g_b[j] -= wt * cj * d2_tab[t, j]
            if is_nb:
                g_logr[j] -= wt * cj * d1_dr_tab[t, j]
    return logdet, g_A, g_Q, g_mu0, g_V0, g_C, g_b, g_logr


@njit(cache=True)
def _tri_backsolve_lt(Ld, Ls, eps):
    """Solve L^T delta = eps so Cov(delta) = H^-1 when eps ~ N(0, I)."""
    T = Ld.shape[0]
    d = np.empty(T, dtype=np.float64)
    d[T - 1] = eps[T - 1] / Ld[T - 1]
    for t in range(T - 2, -1, -1):
        d[t] = (eps[t] - Ls[t] * d[t + 1]) / Ld[t]
    return d


# ---------------------------------------------------------------------------
# Parameter layout for d=1 (supports unit_pinf, poisson/nb, stationary/free)
# ---------------------------------------------------------------------------

def build_layout_1d(M: int, family: str, fit_init: bool) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    blocks: list[tuple[str, int, int]] = []
    bounds: list[tuple[float, float]] = []
    pos = 0

    def add(name: str, bnds: list[tuple[float, float]]) -> None:
        nonlocal pos
        blocks.append((name, pos, pos + len(bnds)))
        bounds.extend(bnds)
        pos += len(bnds)

    add("alpha", [R2.ALPHA_BOUNDS])
    if fit_init:
        add("mu0", [R2.MU0_BOUNDS])
        add("log_sigma_V0", [R2.LOG_SIGMA_V0_BOUNDS])
    add("C_all", [R2.C0_UNIT_BOUNDS] + [R2.C_FREE_BOUNDS] * (M - 1))
    add("b", [R2.B_BOUNDS] * M)
    if family == "nb":
        add("log_r", [R2.LOG_R_BOUNDS] * M)
    return blocks, np.asarray(bounds, dtype=np.float64)


def encode_1d(p: dict[str, Any], blocks: list[tuple[str, int, int]], bounds: np.ndarray) -> np.ndarray:
    x = np.empty(bounds.shape[0], dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha":
            x[s] = P1.alpha_from_A(float(p["A"]))
        elif name == "mu0":
            x[s] = float(p["mu0"])
        elif name == "log_sigma_V0":
            x[s] = 0.5 * math.log(max(float(p["V0"]), 1.0e-30))
        elif name == "C_all":
            x[s:e] = np.asarray(p["C"], dtype=np.float64)
        elif name == "b":
            x[s:e] = np.asarray(p["b"], dtype=np.float64)
        elif name == "log_r":
            x[s:e] = np.log(np.maximum(np.asarray(p["r"], dtype=np.float64), 1.0e-30))
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def decode_1d(x: np.ndarray, blocks: list[tuple[str, int, int]], family: str, stationary_init: bool) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    A, mu0, V0 = 0.0, 0.0, 1.0
    alpha = 0.0
    C, b, r = None, None, None
    for name, s, e in blocks:
        if name == "alpha":
            alpha = float(x[s])
            A = P1.A_from_alpha(alpha)
        elif name == "mu0":
            mu0 = float(x[s])
        elif name == "log_sigma_V0":
            V0 = math.exp(2.0 * float(x[s]))
        elif name == "C_all":
            C = x[s:e].copy()
        elif name == "b":
            b = x[s:e].copy()
        elif name == "log_r":
            r = np.exp(x[s:e])
    Q = max(1.0 - A * A, 1.0e-15)
    if stationary_init:
        mu0 = 0.0
        V0 = 1.0
    return {
        "A": A, "Q": Q, "mu0": mu0, "V0": V0, "C": C, "b": b, "r": r,
        "alpha": alpha, "family": family, "stationary_init": bool(stationary_init),
    }


def make_local_init_1d(truth: dict[str, Any], blocks, bounds, seed_key) -> np.ndarray:
    rng = np.random.default_rng(R2.d1r2_seed("init1d_local", *seed_key))
    eps = lambda: float(np.clip(rng.standard_normal(), -2.0, 2.0))
    p0 = {
        "A": float(np.clip(float(truth["A"]) + 0.08 * eps(), -0.95, 0.95)),
        "mu0": float(truth["mu0"]) + (0.15 * eps() if not truth.get("stationary_init", True) else 0.0),
        "V0": float(truth["V0"]) * (math.exp(2.0 * 0.10 * eps()) if not truth.get("stationary_init", True) else 1.0),
        "C": np.array([float(v) * (1.0 + 0.10 * eps()) for v in truth["C"]], dtype=np.float64),
        "b": np.array([float(v) + 0.10 * eps() for v in truth["b"]], dtype=np.float64),
        "r": (np.array([float(v) * math.exp(0.15 * eps()) for v in truth["r"]], dtype=np.float64) if truth.get("r") is not None else None),
    }
    return encode_1d(p0, blocks, bounds)


def _y_const_arr(Y: np.ndarray, is_nb: bool, r: np.ndarray) -> np.ndarray:
    if not is_nb:
        return np.ascontiguousarray(gammaln(Y + 1.0))
    return np.ascontiguousarray(gammaln(Y + 1.0) + gammaln(r)[None, None, :] - gammaln(Y + r[None, None, :]))


# ---------------------------------------------------------------------------
# Dense O(T^2) reference for Laplace-2 (R0 verification only)
# ---------------------------------------------------------------------------

def laplace2_dense_ref(z: np.ndarray, y: np.ndarray, A: float, Q: float, mu0: float, V0: float, C: np.ndarray, b: np.ndarray, family: str, r: np.ndarray | None) -> dict[str, float]:
    T, M = y.shape
    is_nb = family == "nb"
    rv = np.ones(M) if not is_nb else np.asarray(r, dtype=np.float64)
    lrv = np.log(rv)
    yc = _y_const_arr(y[None, :, :], is_nb, rv)[0]
    ok, _, _, diag, sub = _traj_eval_fgh_1d(z, y, yc, A, Q, mu0, V0, C, b, R2.LOGDT, R2.ETA_EXP_CAP, is_nb, rv, lrv)
    if not ok:
        raise RuntimeError("dense ref failed")
    H = np.diag(diag)
    if T > 1:
        H += np.diag(sub, 1) + np.diag(sub, -1)
    Sig = np.linalg.inv(H)
    g3 = np.zeros(T)
    g4 = np.zeros(T)
    for t in range(T):
        for j in range(M):
            cj = C[j]
            _, _, _, _, d3, d4 = _obs_nll_derivs(y[t, j], R2.LOGDT + cj * z[t] + b[j], is_nb, rv[j], lrv[j], yc[t, j])
            g3[t] += (cj ** 3) * d3
            g4[t] += (cj ** 4) * d4
    sd = np.diag(Sig)
    b4 = -0.125 * float(np.sum(g4 * sd * sd))
    v = g3 * sd
    b31 = 0.125 * float(v @ Sig @ v)
    b32 = float(np.sum((g3[:, None] * g3[None, :]) * (Sig ** 3))) / 12.0
    return {"c2": b4 + b31 + b32, "b4": b4, "b31": b31, "b32": b32}


# ---------------------------------------------------------------------------
# Unified 1D Problem class (Laplace-1, Laplace-2, Laplace-IS)
# ---------------------------------------------------------------------------

class Model1DPhase2:
    def __init__(self, Y: np.ndarray, family: str, stationary_init: bool) -> None:
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim == 2:
            Ya = Ya[None, :, :]
        self.Y = np.ascontiguousarray(Ya)
        self.N, self.T, self.M = self.Y.shape
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.stationary_init = bool(stationary_init)
        self.blocks, self.bounds = build_layout_1d(self.M, self.family, fit_init=not stationary_init)
        self._warm_z: np.ndarray | None = None
        self._y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))

    def _unpack_r(self, p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_nb:
            rv = np.ones(self.M, dtype=np.float64)
            return rv, np.zeros(self.M, dtype=np.float64), self._y_lf
        rv = np.ascontiguousarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        yc = np.ascontiguousarray(self._y_lf + gammaln(rv)[None, None, :] - gammaln(self.Y + rv[None, None, :]))
        return rv, lrv, yc

    def eval_laplace(self, raw: np.ndarray, need_grad: bool = True, need_lap2: bool = False, warm: bool = False) -> dict[str, Any]:
        p = decode_1d(raw, self.blocks, self.family, self.stationary_init)
        A, Q, mu0, V0 = p["A"], p["Q"], p["mu0"], p["V0"]
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        rv, lrv, yc = self._unpack_r(p)
        psi_r = digamma(rv) if self.is_nb else np.zeros(self.M)
        psi_yr = digamma(self.Y + rv[None, None, :]) if self.is_nb else np.zeros((1, 1, 1))

        tot_f = tot_ld = tot_c2 = tot_b4 = tot_b31 = tot_b32 = 0.0
        g_A = g_Q = g_mu0 = g_V0 = 0.0
        g_C = np.zeros(self.M, dtype=np.float64)
        g_b = np.zeros(self.M, dtype=np.float64)
        g_logr = np.zeros(self.M, dtype=np.float64)
        z_modes = np.empty((self.N, self.T), dtype=np.float64)
        L_factors = []
        max_nd = max_st = max_sg = 0.0

        for n in range(self.N):
            if warm and self._warm_z is not None:
                zi = np.ascontiguousarray(self._warm_z[n], dtype=np.float64)
            else:
                zi = np.empty(self.T, dtype=np.float64)
                zi[0] = mu0
                for t in range(1, self.T):
                    zi[t] = A * zi[t - 1]
            ok, rc, nit, zn, fn, ginf, scg, sti, nde, _, spd, Ld, Ls = _solve_mode_1d(
                zi, self.Y[n], yc[n], A, Q, mu0, V0, C, b, R2.LOGDT, R2.ETA_EXP_CAP,
                self.is_nb, rv, lrv,
                R2.MODE_MAX_ITER, R2.MODE_NEWTON_DEC_ERR_TOL, R2.MODE_STEP_INF_TOL,
                R2.MODE_SCALED_GRAD_INF_TOL, R2.MODE_ARMIJO_C1, R2.MODE_MAX_BACKTRACKS,
            )
            if not ok or not spd:
                raise RuntimeError(f"mode cert failed n={n} rc={rc} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
            z_modes[n] = zn
            L_factors.append((Ld, Ls))
            max_nd = max(max_nd, float(nde))
            max_st = max(max_st, float(sti))
            max_sg = max(max_sg, float(scg))
            tot_f += float(fn)
            if need_grad:
                py = psi_yr[n] if self.is_nb else np.zeros((1, 1))
                ldn, ga, gq, gm, gv, gc, gb, glr = _traj_lap1_grad_nb_numba(
                    zn, self.Y[n], yc[n], A, Q, mu0, V0, C, b, R2.LOGDT, self.is_nb, rv, lrv, psi_r, py, Ld, Ls
                )
                tot_ld += float(ldn)
                g_A += float(ga); g_Q += float(gq); g_mu0 += float(gm); g_V0 += float(gv)
                g_C += gc; g_b += gb; g_logr += glr
            else:
                tot_ld += float(2.0 * np.sum(np.log(Ld)))
            if need_lap2:
                ok2, c2n, b4n, b31n, b32n = _traj_lap2_correction_numba(
                    zn, self.Y[n], yc[n], C, b, R2.LOGDT, self.is_nb, rv, lrv, Ld, Ls
                )
                if not ok2 or abs(c2n) > R2.LAP2_ABS_CORR_CAP:
                    raise RuntimeError(f"laplace2 correction out of range: ok={ok2} c2={c2n}")
                tot_c2 += float(c2n); tot_b4 += float(b4n); tot_b31 += float(b31n); tot_b32 += float(b32n)

        if warm:
            self._warm_z = z_modes.copy()

        ll_lap1 = -(tot_f + 0.5 * tot_ld - 0.5 * self.N * self.T * LOG2PI)
        ll_lap2 = ll_lap1 + tot_c2 if need_lap2 else None

        grad_raw = None
        if need_grad:
            # unit_pinf chain rule: Q = 1 - A^2
            gA_tot = g_A + g_Q * (-2.0 * A)
            grad_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
            for name, s, e in self.blocks:
                if name == "alpha":
                    grad_raw[s] = gA_tot * P1.dA_dalpha(p["alpha"])
                elif name == "mu0":
                    grad_raw[s] = g_mu0
                elif name == "log_sigma_V0":
                    grad_raw[s] = g_V0 * (2.0 * V0)
                elif name == "C_all":
                    grad_raw[s:e] = g_C
                elif name == "b":
                    grad_raw[s:e] = g_b
                elif name == "log_r":
                    grad_raw[s:e] = g_logr

        return {
            "ll_lap1": float(ll_lap1),
            "ll_lap2": (float(ll_lap2) if ll_lap2 is not None else None),
            "c2": (float(tot_c2) if need_lap2 else None),
            "b4": (float(tot_b4) if need_lap2 else None),
            "b31": (float(tot_b31) if need_lap2 else None),
            "b32": (float(tot_b32) if need_lap2 else None),
            "grad_raw": grad_raw,
            "params": p,
            "z_modes": z_modes,
            "L_factors": L_factors,
            "mode_cert": {
                "cert_ok": True, "hess_spd_ok": True,
                "max_newton_dec_err": max_nd, "max_step_inf": max_st, "max_scaled_grad_inf": max_sg,
            },
        }

    def eval_laplace_is(self, raw: np.ndarray, eps_half: np.ndarray, warm: bool = False) -> dict[str, Any]:
        """CRN antithetic Laplace-IS using eps_half shape (K/2, N, T)."""
        ev = self.eval_laplace(raw, need_grad=False, need_lap2=False, warm=warm)
        p = ev["params"]
        A, Q, mu0, V0 = p["A"], p["Q"], p["mu0"], p["V0"]
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        rv, lrv, yc = self._unpack_r(p)
        z_modes = ev["z_modes"]
        L_factors = ev["L_factors"]
        Kh = eps_half.shape[0]
        K = 2 * Kh
        log_w_total = np.zeros(K, dtype=np.float64)

        for n in range(self.N):
            zn = z_modes[n]
            Ld, Ls = L_factors[n]
            ok0, f0 = _traj_obj_1d(zn, self.Y[n], yc[n], A, Q, mu0, V0, C, b, R2.LOGDT, R2.ETA_EXP_CAP, self.is_nb, rv, lrv)
            if not ok0:
                raise RuntimeError("IS base eval failed")
            for k in range(Kh):
                ek = eps_half[k, n]
                en = 0.5 * float(np.dot(ek, ek))
                for sgn, idx in ((1.0, 2 * k), (-1.0, 2 * k + 1)):
                    dlt = _tri_backsolve_lt(Ld, Ls, sgn * ek)
                    ok_k, fk = _traj_obj_1d(zn + dlt, self.Y[n], yc[n], A, Q, mu0, V0, C, b, R2.LOGDT, R2.ETA_EXP_CAP, self.is_nb, rv, lrv)
                    if not ok_k:
                        log_w_total[idx] += -1.0e50
                    else:
                        log_w_total[idx] += -fk + f0 + en

        delta_is = float(logsumexp(log_w_total) - math.log(float(K)))
        lw_n = log_w_total - float(logsumexp(log_w_total))
        w_n = np.exp(lw_n)
        ess = float(1.0 / max(float(np.sum(w_n * w_n)), 1.0e-300))
        return {
            "ll_is": float(ev["ll_lap1"] + delta_is),
            "ll_lap1": float(ev["ll_lap1"]),
            "delta_is": delta_is,
            "ess": ess,
            "ess_frac": float(ess / float(K)),
            "mode_cert": ev["mode_cert"],
            "params": p,
        }


# ---------------------------------------------------------------------------
# Unified 1D Exact Grid Engine (Exp-Poisson & Exp-NB)
# ---------------------------------------------------------------------------

class Grid1DPhase2:
    def __init__(self, Y: np.ndarray, family: str, stationary_init: bool, z_grid: np.ndarray) -> None:
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim == 2:
            Ya = Ya[None, :, :]
        self.Y = np.ascontiguousarray(Ya)
        self.N, self.T, self.M = self.Y.shape
        self.Y_flat = np.ascontiguousarray(self.Y.reshape(self.N * self.T, self.M))
        self.y_lf_sum = float(np.sum(gammaln(self.Y + 1.0)))
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.stationary_init = bool(stationary_init)
        self.z_grid = np.ascontiguousarray(z_grid, dtype=np.float64)
        self.G = int(self.z_grid.shape[0])
        self.blocks, self.bounds = build_layout_1d(self.M, self.family, fit_init=not stationary_init)

    def eval_obj_grad(self, raw: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
        p = decode_1d(raw, self.blocks, self.family, self.stationary_init)
        A, Q, mu0, V0 = p["A"], p["Q"], p["mu0"], p["V0"]
        C = np.asarray(p["C"], dtype=np.float64)
        b = np.asarray(p["b"], dtype=np.float64)
        eta = self.z_grid[:, None] * C[None, :] + b[None, :]
        if np.any(eta > R2.ETA_EXP_CAP) or not np.isfinite(eta).all():
            raise RuntimeError("eta overflow in grid")
        loglam = R2.LOGDT + eta  # (G, M)
        if not self.is_nb:
            lam = np.exp(loglam)
            ll_all = (self.Y_flat @ loglam.T) - np.sum(lam, axis=1)[None, :]
            y_const = self.y_lf_sum
        else:
            rv = np.asarray(p["r"], dtype=np.float64)
            lrv = np.log(rv)
            diff = loglam - lrv[None, :]
            p_nb = expit(diff)
            q_nb = 1.0 - p_nb
            log_p = -np.logaddexp(0.0, -diff)
            log_q = -np.logaddexp(0.0, diff)
            ll_all = (self.Y_flat @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :]
            y_const = self.y_lf_sum + float(self.N * self.T * np.sum(gammaln(rv)) - np.sum(gammaln(self.Y_flat + rv[None, :])))

        ll_3d = ll_all.reshape(self.N, self.T, self.G)
        T_mat, pi0, diff_T, diff_pi = G1.build_transition_and_prior(self.z_grid, A, Q, mu0, V0)
        T_c = np.ascontiguousarray(T_mat)
        pi0_c = np.ascontiguousarray(pi0)

        ll_sum = 0.0
        max_bm = 0.0
        G_sum = np.zeros(self.G, dtype=np.float64)
        gamma0_sum = np.zeros(self.G, dtype=np.float64)
        gamma_flat = np.empty((self.N * self.T, self.G), dtype=np.float64)
        xi_acc = np.zeros((self.G, self.G), dtype=np.float64)
        for n in range(self.N):
            ll_n, gam_n, bm_n, u_n, ap_n = G1._hmm_fb_traj_numba(np.ascontiguousarray(ll_3d[n]), T_c, pi0_c)
            ll_sum += float(ll_n)
            max_bm = max(max_bm, float(bm_n))
            gamma_flat[n * self.T:(n + 1) * self.T] = gam_n
            G_sum += np.sum(gam_n, axis=0)
            gamma0_sum += gam_n[0]
            if self.T > 1:
                xi_acc += ap_n.T @ u_n
        xi_sum = xi_acc * T_c
        log_marg = ll_sum - y_const

        GY = gamma_flat.T @ self.Y_flat  # (G, M)
        if not self.is_nb:
            score_eta = GY - G_sum[:, None] * lam
            dl_dlogr = np.zeros(self.M)
        else:
            # dl/deta = y*q - r*p
            score_eta = GY * q_nb - G_sum[:, None] * (rv[None, :] * p_nb)
            psi_part = np.sum(digamma(self.Y_flat + rv[None, :]), axis=0) - float(self.N * self.T) * digamma(rv)
            dl_dlogr = rv * (psi_part + np.sum(G_sum[:, None] * (log_q + p_nb), axis=0)) - np.sum(GY * q_nb, axis=0)
        dl_db = np.sum(score_eta, axis=0)
        dl_dC = np.sum(score_eta * self.z_grid[:, None], axis=0)

        dl_dA = dl_dQ = 0.0
        if self.T > 1:
            row_xi = np.sum(xi_sum, axis=1)
            dlogT_A = (diff_T * self.z_grid[:, None]) / Q
            dl_dA = float(np.sum(xi_sum * dlogT_A) - np.sum(row_xi * np.sum(T_c * dlogT_A, axis=1)))
            dlogT_Q = 0.5 * (diff_T * diff_T) / (Q * Q)
            dl_dQ = float(np.sum(xi_sum * dlogT_Q) - np.sum(row_xi * np.sum(T_c * dlogT_Q, axis=1)))
        dlogp_mu0 = diff_pi / V0
        dl_dmu0 = float(np.sum(gamma0_sum * (dlogp_mu0 - np.sum(pi0_c * dlogp_mu0))))
        dlogp_V0 = 0.5 * (diff_pi * diff_pi) / (V0 * V0)
        dl_dV0 = float(np.sum(gamma0_sum * (dlogp_V0 - np.sum(pi0_c * dlogp_V0))))

        obj = -log_marg
        gA_tot = (-dl_dA) + (-dl_dQ) * (-2.0 * A)
        g_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
        for name, s, e in self.blocks:
            if name == "alpha":
                g_raw[s] = gA_tot * P1.dA_dalpha(p["alpha"])
            elif name == "mu0":
                g_raw[s] = -dl_dmu0
            elif name == "log_sigma_V0":
                g_raw[s] = (-dl_dV0) * (2.0 * V0)
            elif name == "C_all":
                g_raw[s:e] = -dl_dC
            elif name == "b":
                g_raw[s:e] = -dl_db
            elif name == "log_r":
                g_raw[s:e] = -dl_dlogr
        return float(obj), g_raw, {
            "log_marg_lik": float(log_marg),
            "max_boundary_mass": float(max_bm),
            "params": p,
        }


# ---------------------------------------------------------------------------
# Fit wrappers: lap1, lap2, lap_is, grid
# ---------------------------------------------------------------------------

def _fd_grad_central(fun, x: np.ndarray, bounds: np.ndarray, eps: float) -> np.ndarray:
    g = np.empty_like(x)
    for i in range(x.size):
        lo, hi = bounds[i, 0], bounds[i, 1]
        xp = x.copy(); xm = x.copy()
        if x[i] + eps <= hi and x[i] - eps >= lo:
            xp[i] += eps; xm[i] -= eps
            g[i] = (fun(xp) - fun(xm)) / (2.0 * eps)
        elif x[i] + eps <= hi:
            xp[i] += eps
            g[i] = (fun(xp) - fun(x)) / eps
        else:
            xm[i] -= eps
            g[i] = (fun(x) - fun(xm)) / eps
    return g


def fit_1d_engine(
    Y: np.ndarray,
    family: str,
    stationary_init: bool,
    engine: str,
    raw0: np.ndarray,
    seed_key: tuple[Any, ...] = (),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if engine == "grid":
        z_grid = G1.make_grid(R2.GRID_ZMAX_UNIT, R2.GRID_M_DEFAULT)
        prob = Grid1DPhase2(Y, family, stationary_init, z_grid)
        x0 = np.clip(np.asarray(raw0, dtype=np.float64), prob.bounds[:, 0], prob.bounds[:, 1])

        def fg(x):
            try:
                f, g, _ = prob.eval_obj_grad(x)
                return f, g
            except Exception:
                return 1.0e300, np.zeros_like(x)

        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=prob.bounds,
                       options={"maxiter": R2.OPT_MAXITER, "ftol": R2.OPT_FTOL, "gtol": R2.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, prob.bounds[:, 0], prob.bounds[:, 1])
        widened = False
        ff, gf, mf = prob.eval_obj_grad(xf)
        if mf["max_boundary_mass"] > R2.GRID_BOUNDARY_MASS_TOL:
            widened = True
            prob_w = Grid1DPhase2(Y, family, stationary_init, G1.make_grid(2.0 * R2.GRID_ZMAX_UNIT, R2.GRID_M_WIDENED))
            def fg_w(x):
                try:
                    return prob_w.eval_obj_grad(x)[:2]
                except Exception:
                    return 1.0e300, np.zeros_like(x)
            res = minimize(fg_w, xf, method="L-BFGS-B", jac=True, bounds=prob_w.bounds,
                           options={"maxiter": R2.OPT_MAXITER, "ftol": R2.OPT_FTOL, "gtol": R2.OPT_GTOL, "maxcor": 30})
            prob = prob_w
            xf = np.clip(res.x, prob.bounds[:, 0], prob.bounds[:, 1])
            ff, gf, mf = prob.eval_obj_grad(xf)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        return {
            "engine": "grid", "ok": bool(mf["max_boundary_mass"] <= R2.GRID_BOUNDARY_MASS_TOL),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit), "raw_final": xf,
            "log_marg_lik_final": float(-ff), "projected_grad_inf": L1.projected_grad_inf(gf, xf, prob.bounds),
            "max_boundary_mass": float(mf["max_boundary_mass"]), "grid_widened": widened,
            "params": mf["params"], "runtime_seconds": float(time.perf_counter() - t0),
        }

    mod = Model1DPhase2(Y, family, stationary_init)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    if engine == "lap1":
        def fg(x):
            try:
                ev = mod.eval_laplace(x, need_grad=True, need_lap2=False, warm=True)
                return -ev["ll_lap1"], ev["grad_raw"]
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                       options={"maxiter": R2.OPT_MAXITER, "ftol": R2.OPT_FTOL, "gtol": R2.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=True, need_lap2=True, warm=False)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        return {
            "engine": "lap1", "ok": bool(evf["mode_cert"]["cert_ok"]),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit), "raw_final": xf,
            "log_marg_lik_final": float(evf["ll_lap1"]), "c2_at_final": evf["c2"],
            "projected_grad_inf": L1.projected_grad_inf(evf["grad_raw"], xf, mod.bounds),
            "mode_cert": evf["mode_cert"], "params": evf["params"],
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    if engine == "lap2":
        def f_only(x):
            ev = mod.eval_laplace(x, need_grad=False, need_lap2=True, warm=True)
            return -ev["ll_lap2"]

        def fg2(x):
            try:
                fv = f_only(x)
                gv = _fd_grad_central(f_only, x, mod.bounds, 1.0e-5)
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)

        res = minimize(fg2, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                       options={"maxiter": 150, "ftol": 1.0e-12, "gtol": 1.0e-5, "maxcor": 20})
        xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=False, need_lap2=True, warm=False)
        gf = _fd_grad_central(lambda z: -mod.eval_laplace(z, need_grad=False, need_lap2=True, warm=False)["ll_lap2"], xf, mod.bounds, 1.0e-5)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        return {
            "engine": "lap2", "ok": bool(evf["mode_cert"]["cert_ok"] and math.isfinite(evf["ll_lap2"])),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit), "raw_final": xf,
            "log_marg_lik_final": float(evf["ll_lap2"]), "ll_lap1_at_final": float(evf["ll_lap1"]),
            "c2_at_final": float(evf["c2"]), "b4": float(evf["b4"]), "b31": float(evf["b31"]), "b32": float(evf["b32"]),
            "projected_grad_inf": L1.projected_grad_inf(gf, xf, mod.bounds),
            "mode_cert": evf["mode_cert"], "params": evf["params"],
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    if engine == "lap_is":
        rng = np.random.default_rng(R2.d1r2_seed("lap_is_eps", *seed_key))
        eps_half = rng.standard_normal((R2.K_IS // 2, mod.N, mod.T))
        def f_is(x):
            return -mod.eval_laplace_is(x, eps_half, warm=True)["ll_is"]
        def fg_is(x):
            try:
                fv = f_is(x)
                gv = _fd_grad_central(f_is, x, mod.bounds, 1.0e-4)
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg_is, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                       options={"maxiter": 60, "ftol": 1.0e-10, "gtol": 1.0e-4, "maxcor": 15})
        xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
        evi = mod.eval_laplace_is(xf, eps_half, warm=False)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        return {
            "engine": "lap_is", "ok": bool(evi["mode_cert"]["cert_ok"] and math.isfinite(evi["ll_is"])),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit), "raw_final": xf,
            "log_marg_lik_final": float(evi["ll_is"]), "delta_is": float(evi["delta_is"]),
            "ess": float(evi["ess"]), "ess_frac": float(evi["ess_frac"]),
            "mode_cert": evi["mode_cert"], "params": evi["params"],
            "runtime_seconds": float(time.perf_counter() - t0),
        }
    raise ValueError(f"unknown engine: {engine}")


# ---------------------------------------------------------------------------
# Closed-form Exp-NB moments & predictive NLLs
# ---------------------------------------------------------------------------

def exact_moments_1d_nb(p: dict[str, Any], dt: float = R2.DT, lags: tuple[int, ...] = R2.LAGS) -> dict[str, Any]:
    A = float(p["A"]); Q = float(p["Q"])
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    p_inf = Q / max(1.0 - A * A, 1.0e-15)
    mu = np.exp(math.log(dt) + b + 0.5 * (C * C) * p_inf)
    cc = np.outer(C, C)
    mu_mu = np.outer(mu, mu)
    cov0 = mu_mu * np.expm1(cc * p_inf) + np.diag(mu)
    if p.get("r") is not None:
        rv = np.asarray(p["r"], dtype=np.float64)
        cov0 = cov0 + np.diag((mu * mu) * np.exp((C * C) * p_inf) / rv)
    lag_covs = {str(k): mu_mu * np.expm1(cc * ((A ** int(k)) * p_inf)) for k in lags}
    return {"stat_mean": mu, "stat_var": np.diag(cov0).copy(), "stat_cov": cov0, "lag_covs": lag_covs}


def eval_nll_1d(Y_test: np.ndarray, p: dict[str, Any], family: str) -> dict[str, Any]:
    Y = np.asarray(Y_test, dtype=np.float64)
    if Y.ndim == 3:
        Y = Y[0]
    T, M = Y.shape
    A = float(p["A"]); Q = float(p["Q"])
    C = np.asarray(p["C"], dtype=np.float64); b = np.asarray(p["b"], dtype=np.float64)
    p_inf = Q / max(1.0 - A * A, 1.0e-15)
    z_grid = G1.make_grid(R2.GRID_ZMAX_UNIT, R2.GRID_M_DEFAULT)
    loglam = R2.LOGDT + z_grid[:, None] * C[None, :] + b[None, :]
    y_lf = gammaln(Y + 1.0)
    if family == "poisson":
        lam = np.exp(np.minimum(loglam, R2.ETA_EXP_CAP))
        ll_tab = np.ascontiguousarray((Y @ loglam.T) - np.sum(lam, axis=1)[None, :])
        y_c = float(np.sum(y_lf))
    else:
        rv = np.asarray(p["r"], dtype=np.float64)
        diff = loglam - np.log(rv)[None, :]
        log_p = -np.logaddexp(0.0, -diff)
        log_q = -np.logaddexp(0.0, diff)
        ll_tab = np.ascontiguousarray((Y @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
        y_c = float(np.sum(y_lf) + T * np.sum(gammaln(rv)) - np.sum(gammaln(Y + rv[None, :])))
    T_mat, pi0, _, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, p_inf)
    ll_nc, _, bm = G1._hmm_fwd_only_numba(ll_tab, np.ascontiguousarray(T_mat), np.ascontiguousarray(pi0))
    cj_nll = -(float(ll_nc) - y_c) / float(T * M)
    v_stat = (C * C) * p_inf
    pm = C1.predictive_mixture("exp", family, b[None, :], v_stat[None, :], Y, r=(p.get("r")), order=R2.GH_LEGACY_ORDER, dt=R2.DT, need_tails=False)
    return {
        "ok": bool(math.isfinite(cj_nll)),
        "causal_joint_nll": float(cj_nll),
        "stationary_univariate_nll": float(np.mean(pm["nll"])),
        "max_boundary_mass": float(bm),
    }


def param_moment_summary_1d(fit_p: dict[str, Any], truth_p: dict[str, Any], family: str, include_init: bool = False) -> dict[str, Any]:
    perr = P1.param_rel_error(fit_p, truth_p, include_init=include_init)
    if family == "nb":
        rf = np.asarray(fit_p["r"], dtype=np.float64)
        rt = np.asarray(truth_p["r"], dtype=np.float64)
        perr["log_r_mae"] = float(np.mean(np.abs(np.log(rf) - np.log(rt))))
        perr["r_rel_med"] = float(np.median(np.abs(rf - rt) / rt))
        perr["n_r_at_hi"] = int(np.sum(rf >= 9.5e4))
    mf = exact_moments_1d_nb(fit_p)
    mt = exact_moments_1d_nb(truth_p)
    stat_m = float(np.max(np.abs(mf["stat_mean"] - mt["stat_mean"]) / mt["stat_mean"]))
    stat_v = float(np.max(np.abs(mf["stat_var"] - mt["stat_var"]) / mt["stat_var"]))
    stat_c = float(np.linalg.norm(mf["stat_cov"] - mt["stat_cov"]) / np.linalg.norm(mt["stat_cov"]))
    l1 = float(np.linalg.norm(mf["lag_covs"]["1"] - mt["lag_covs"]["1"]) / np.linalg.norm(mt["lag_covs"]["1"]))
    return {
        "param_err": perr,
        "stat_mean_rel": stat_m, "stat_var_rel": stat_v, "stat_cov_rel": stat_c, "lag1_rel": l1,
        "stat_pass_d1_tol": bool(stat_m <= R2.REC_MEAN_REL_TOL and stat_v <= R2.REC_VAR_REL_TOL and stat_c <= R2.REC_COV_FROB_TOL),
        "v0_collapsed_1e4": bool(float(fit_p["V0"]) <= 1.05e-4),
    }

"""Unified general-d exact O(T d^4) Laplace-2 reverse-mode gradient engine (d in {1,2,4,8}).

Upgrades over Phase 2:
  1. Cancellation-free NB data-NLL, d(-log p)/d(log r), and d1_dr..d4_dr kernels
     (eliminates float64 catastrophic cancellation near the Poisson boundary r in [1e3, 1e5]).
  2. Exact P_inf = I_d Cayley orthogonal gauge:
       s_k = rho_max * tanh(u_k), K = -K^T, R = 2*(I+K)^(-1) - I in SO(d),
       A = diag(s) R, Q = diag(1 - s^2), V0 = I_d.
  3. General-d Numba block-tridiagonal Cholesky, Takahashi inverse covariance,
     Murray exact d x d Cholesky VJP, and mode-1/2/3 (d, d, d) symmetric tensor recurrence.
  4. Independent cancellation-free dense PyTorch float64 autograd verifier for ANY d.
  5. Complete P3_ORACLE suite: high-r real2 endpoint check (+ 50-digit mpmath),
     d in {1,2,4,8} AD/FD/degeneracy/Lyapunov checks, and runtime scaling bench.
"""
from __future__ import annotations

import math
import time
from typing import Any

import mpmath as mp
import numpy as np
import torch
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, gammaln

from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as R2C
from experiments.magi_hg_round import etgi_v2_real3_common as RC

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Cancellation-free NB observation kernels (Numba + vectorized NumPy)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _expit_s(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@njit(cache=True)
def _log1p_minus_u_over_1pu(u: float) -> float:
    """Cancellation-free log(1+u) - u/(1+u) for u >= 0."""
    if u < 1.0e-3:
        u2 = u * u
        return u2 * (
            0.5
            - (2.0 / 3.0) * u
            + 0.75 * u2
            - 0.8 * u2 * u
            + (5.0 / 6.0) * u2 * u2
            - (6.0 / 7.0) * u2 * u2 * u
            + 0.875 * u2 * u2 * u2
        )
    return math.log1p(u) - u / (1.0 + u)


@njit(cache=True)
def _obs_derivs_5_cf(yv: float, loglam: float, is_nb: bool, rj: float, log_rj: float):
    """Return (ok, d1, d2, d3, d4, d5, d1_dr, d2_dr, d3_dr, d4_dr) with cancellation-free d*_dr."""
    if loglam > 500.0 or not math.isfinite(loglam):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if not is_nb:
        lam = math.exp(loglam)
        if not math.isfinite(lam):
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return True, lam - yv, lam, lam, lam, lam, 0.0, 0.0, 0.0, 0.0
    diff = loglam - log_rj
    p = _expit_s(diff)
    q = 1.0 - p
    yr = yv + rj
    pq = p * q
    d1 = yr * p - yv
    d2 = yr * pq
    one_m_2p = 1.0 - 2.0 * p
    d3 = d2 * one_m_2p
    one_m_6pq = 1.0 - 6.0 * pq
    d4 = d2 * one_m_6pq
    d5 = d2 * one_m_2p * (1.0 - 12.0 * pq)
    fy = yv / yr
    d1_dr = p * (rj * p - yv * q)
    d2_dr = d2 * (2.0 * p - fy)
    d3_dr = d2 * (2.0 * p * (3.0 * q - 1.0) - fy * one_m_2p)
    d4_dr = d2 * (2.0 * p * (1.0 + 3.0 * q * (1.0 - 4.0 * p)) - fy * one_m_6pq)
    return True, d1, d2, d3, d4, d5, d1_dr, d2_dr, d3_dr, d4_dr


@njit(cache=True)
def _nb_yc_cf_numba(y: np.ndarray, y_lf: np.ndarray, r: np.ndarray, max_y_sum: int) -> np.ndarray:
    """Cancellation-free y_const = gammaln(y+1) - sum_{m=0}^{y-1} log(r+m) (for y <= max_y_sum)."""
    T, M = y.shape
    yc = np.empty((T, M), dtype=np.float64)
    for j in range(M):
        rj = r[j]
        lg_r = math.lgamma(rj)
        for t in range(T):
            yi = int(y[t, j])
            if yi <= max_y_sum:
                s = 0.0
                for m in range(yi):
                    s += math.log(rj + m)
                yc[t, j] = y_lf[t, j] - s
            else:
                yc[t, j] = y_lf[t, j] + lg_r - math.lgamma(rj + yi)
    return yc


@njit(cache=True)
def _nb_dlogr_data_cf_numba(y: np.ndarray, loglam: np.ndarray, r: np.ndarray, log_r: np.ndarray, max_y_sum: int) -> np.ndarray:
    """Cancellation-free d(-log p(y|z,r))/d(log r_j) summed over t."""
    T, M = y.shape
    out = np.zeros(M, dtype=np.float64)
    for j in range(M):
        rj = r[j]
        lrj = log_r[j]
        acc = 0.0
        for t in range(T):
            yv = y[t, j]
            yi = int(yv)
            diff = loglam[t, j] - lrj
            q = _expit_s(-diff)
            if yi <= max_y_sum:
                dig = 0.0
                for m in range(yi):
                    dig -= rj / (rj + m)
            else:
                # Fallback asymptotic digamma difference (rare huge counts > 1024)
                inv_r = 1.0 / rj
                inv_yr = 1.0 / (rj + yv)
                dig = rj * (math.log(rj) - 0.5 * inv_r - math.log(rj + yv) + 0.5 * inv_yr)
            u = math.exp(diff) if diff < 30.0 else 0.0
            if diff < 30.0:
                rem = rj * _log1p_minus_u_over_1pu(u) + yv * q
            else:
                log_q = -math.log1p(math.exp(-diff)) - diff
                p = 1.0 - q
                rem = rj * (-log_q - p) + yv * q
            acc += dig + rem
        out[j] = acc
    return out


# ---------------------------------------------------------------------------
# General-d Numba block-tridiagonal Cholesky, Takahashi, mode solver, & Lap-2 VJP
# ---------------------------------------------------------------------------

@njit(cache=True)
def _chol_d(A: np.ndarray):
    d = A.shape[0]
    L = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if not math.isfinite(s) or s <= 0.0:
                    return False, L
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return True, L


@njit(cache=True)
def _inv_lower_d(L: np.ndarray) -> np.ndarray:
    d = L.shape[0]
    invL = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        invL[j, j] = 1.0 / L[j, j]
        for i in range(j + 1, d):
            s = 0.0
            for k in range(j, i):
                s -= L[i, k] * invL[k, j]
            invL[i, j] = s / L[i, i]
    return invL


@njit(cache=True)
def _chol_vjp_d(L: np.ndarray, bL: np.ndarray) -> np.ndarray:
    """Murray (2016) exact symmetric VJP for M = L L^T -> bM = 0.5*(P + P^T)."""
    d = L.shape[0]
    invL = _inv_lower_d(L)
    # X = L^T @ bL (only lower triangle + diag needed)
    Phi = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1):
            s = 0.0
            for k in range(i, d):
                s += L[k, i] * bL[k, j]
            if i == j:
                Phi[i, j] = 0.5 * s
            else:
                Phi[i, j] = s
    # T1 = Phi @ invL
    T1 = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(d):
            s = 0.0
            for k in range(j, i + 1):
                s += Phi[i, k] * invL[k, j]
            T1[i, j] = s
    # P = invL^T @ T1
    P = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(d):
            s = 0.0
            for k in range(i, d):
                s += invL[k, i] * T1[k, j]
            P[i, j] = s
    bM = np.empty((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(d):
            bM[i, j] = 0.5 * (P[i, j] + P[j, i])
    return bM


@njit(cache=True)
def _block_chol_nd(Hdiag: np.ndarray, Hoff: np.ndarray):
    T = Hdiag.shape[0]
    d = Hdiag.shape[1]
    Ld = np.zeros((T, d, d), dtype=np.float64)
    Ls = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    ok, L0 = _chol_d(Hdiag[0])
    if not ok:
        return False, Ld, Ls
    Ld[0] = L0
    for t in range(1, T):
        invL = _inv_lower_d(Ld[t - 1])
        # Ls[t-1] = Hoff[t-1] @ invL^T
        for i in range(d):
            for j in range(d):
                # invL is lower triangular, so (invL^T)[k, j] = invL[j, k] nonzero iff k <= j
                s = 0.0
                for k in range(j + 1):
                    s += Hoff[t - 1, i, k] * invL[j, k]
                Ls[t - 1, i, j] = s
        Sch = np.empty((d, d), dtype=np.float64)
        for i in range(d):
            for j in range(i + 1):
                s = Hdiag[t, i, j]
                for k in range(d):
                    s -= Ls[t - 1, i, k] * Ls[t - 1, j, k]
                Sch[i, j] = s
                Sch[j, i] = s
        ok, Lt = _chol_d(Sch)
        if not ok:
            return False, Ld, Ls
        Ld[t] = Lt
    return True, Ld, Ls


@njit(cache=True)
def _block_solve_nd(Ld: np.ndarray, Ls: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    T = rhs.shape[0]
    d = rhs.shape[1]
    y = np.empty((T, d), dtype=np.float64)
    # Forward substitution
    for t in range(T):
        r = rhs[t].copy()
        if t > 0:
            for i in range(d):
                s = 0.0
                for k in range(d):
                    s += Ls[t - 1, i, k] * y[t - 1, k]
                r[i] -= s
        for i in range(d):
            s = r[i]
            for k in range(i):
                s -= Ld[t, i, k] * y[t, k]
            y[t, i] = s / Ld[t, i, i]
    # Backward substitution
    x = np.empty((T, d), dtype=np.float64)
    for t in range(T - 1, -1, -1):
        r = y[t].copy()
        if t < T - 1:
            for i in range(d):
                s = 0.0
                for k in range(d):
                    s += Ls[t, k, i] * x[t + 1, k]
                r[i] -= s
        for i in range(d - 1, -1, -1):
            s = r[i]
            for k in range(i + 1, d):
                s -= Ld[t, k, i] * x[t, k]
            x[t, i] = s / Ld[t, i, i]
    return x


@njit(cache=True)
def _block_takahashi_nd(Ld: np.ndarray, Ls: np.ndarray):
    T = Ld.shape[0]
    d = Ld.shape[1]
    S = np.zeros((T, d, d), dtype=np.float64)
    Roff = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    invL = _inv_lower_d(Ld[T - 1])
    # S[T-1] = invL^T @ invL
    for i in range(d):
        for j in range(d):
            s = 0.0
            for k in range(max(i, j), d):
                s += invL[k, i] * invL[k, j]
            S[T - 1, i, j] = s
    for t in range(T - 2, -1, -1):
        invL = _inv_lower_d(Ld[t])
        K = Ls[t] @ invL
        Roff[t] = -(S[t + 1] @ K)
        St = K.T @ S[t + 1] @ K
        for i in range(d):
            for j in range(d):
                s = 0.0
                for k in range(max(i, j), d):
                    s += invL[k, i] * invL[k, j]
                St[i, j] += s
        # Enforce exact symmetry
        for i in range(d):
            for j in range(i + 1, d):
                v = 0.5 * (St[i, j] + St[j, i])
                St[i, j] = v; St[j, i] = v
        S[t] = St
    return S, Roff


@njit(cache=True)
def _eval_fgH_nd(z, y, yc, A, invQ, logQ, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r):
    T = z.shape[0]
    d = z.shape[1]
    M = C.shape[0]
    f = 0.5 * (d * LOG2PI + logV0)
    g = np.zeros((T, d), dtype=np.float64)
    Hdiag = np.zeros((T, d, d), dtype=np.float64)
    Hoff = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)

    # Initial prior
    ir0 = invV0 @ z[0]
    f += 0.5 * float(z[0] @ ir0)
    g[0] += ir0
    Hdiag[0] += invV0

    # Transition prior
    if T > 1:
        f += 0.5 * (T - 1) * (d * LOG2PI + logQ)
        neg_invQA = -(invQ @ A)
        ATinvQA = A.T @ invQ @ A
        for t in range(T - 1):
            res = z[t + 1] - A @ z[t]
            iqr = invQ @ res
            f += 0.5 * float(res @ iqr)
            g[t + 1] += iqr
            g[t] -= A.T @ iqr
            Hdiag[t] += ATinvQA
            Hdiag[t + 1] += invQ
            Hoff[t] = neg_invQA

    # Observations
    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = b[j]
            for k in range(d):
                eta += C[j, k] * zt[k]
            loglam = logdt + eta
            if loglam > eta_cap or not math.isfinite(loglam):
                return False, 0.0, g, Hdiag, Hoff
            yv = y[t, j]
            if not is_nb:
                lam = math.exp(loglam)
                if not math.isfinite(lam):
                    return False, 0.0, g, Hdiag, Hoff
                f += lam - yv * loglam + yc[t, j]
                d1 = lam - yv
                d2 = lam
            else:
                diff = loglam - log_r[j]
                p = _expit_s(diff)
                q = 1.0 - p
                rj = r[j]
                # Numerically stable log_q = -log(1 + exp(diff)), log_p = diff + log_q
                if diff >= 0.0:
                    lq = -diff - math.log1p(math.exp(-diff))
                    lp = -math.log1p(math.exp(-diff))
                else:
                    lq = -math.log1p(math.exp(diff))
                    lp = diff + lq
                f += yc[t, j] - rj * lq - yv * lp
                d1 = (yv + rj) * p - yv
                d2 = (yv + rj) * p * q
            for k in range(d):
                ck = C[j, k]
                g[t, k] += d1 * ck
                for m in range(k + 1):
                    v = d2 * ck * C[j, m]
                    Hdiag[t, k, m] += v
                    if k != m:
                        Hdiag[t, m, k] += v
    if not math.isfinite(f):
        return False, 0.0, g, Hdiag, Hoff
    return True, f, g, Hdiag, Hoff


@njit(cache=True)
def _eval_f_only_nd(z, y, yc, A, invQ, logQ, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r):
    T = z.shape[0]; d = z.shape[1]; M = C.shape[0]
    f = 0.5 * (d * LOG2PI + logV0)
    f += 0.5 * float(z[0] @ (invV0 @ z[0]))
    if T > 1:
        f += 0.5 * (T - 1) * (d * LOG2PI + logQ)
        for t in range(T - 1):
            res = z[t + 1] - A @ z[t]
            f += 0.5 * float(res @ (invQ @ res))
    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = b[j]
            for k in range(d):
                eta += C[j, k] * zt[k]
            loglam = logdt + eta
            if loglam > eta_cap or not math.isfinite(loglam):
                return False, 0.0
            yv = y[t, j]
            if not is_nb:
                lam = math.exp(loglam)
                if not math.isfinite(lam):
                    return False, 0.0
                f += lam - yv * loglam + yc[t, j]
            else:
                diff = loglam - log_r[j]
                if diff >= 0.0:
                    lq = -diff - math.log1p(math.exp(-diff))
                    lp = -math.log1p(math.exp(-diff))
                else:
                    lq = -math.log1p(math.exp(diff))
                    lp = diff + lq
                f += yc[t, j] - r[j] * lq - yv * lp
    return math.isfinite(f), f


@njit(cache=True)
def _solve_mode_nd(
    z_init, y, yc, A, invQ, logQ, invV0, logV0, C, b,
    logdt, eta_cap, is_nb, r, log_r,
    max_iter, nd_tol, step_tol, sg_tol, armijo_c1, max_bt,
):
    T = z_init.shape[0]; d = z_init.shape[1]
    z = z_init.copy()
    Ld_best = np.zeros((T, d, d), dtype=np.float64)
    Ls_best = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    ok, f, g, Hd, Ho = _eval_fgH_nd(z, y, yc, A, invQ, logQ, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r)
    if not ok:
        z = np.zeros((T, d), dtype=np.float64)
        ok, f, g, Hd, Ho = _eval_fgH_nd(z, y, yc, A, invQ, logQ, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r)
        if not ok:
            return False, 1, 0, z, 0.0, math.inf, math.inf, math.inf, False, Ld_best, Ls_best
    nd_err = math.inf; step_inf = math.inf; sc_grad = math.inf
    for it in range(1, max_iter + 1):
        spd, Ld, Ls = _block_chol_nd(Hd, Ho)
        if not spd:
            return False, 2, it, z, f, nd_err, step_inf, sc_grad, False, Ld_best, Ls_best
        Ld_best = Ld; Ls_best = Ls
        p_dir = -_block_solve_nd(Ld, Ls, g)
        if not np.all(np.isfinite(p_dir)):
            return False, 3, it, z, f, nd_err, step_inf, sc_grad, True, Ld_best, Ls_best
        gTp = float(np.sum(g * p_dir))
        nd_err = max(0.0, -0.5 * gTp)
        step_inf = float(np.max(np.abs(p_dir)))
        sc_grad = 0.0
        for t in range(T):
            for i in range(d):
                sc = abs(g[t, i]) / max(1.0, math.sqrt(max(Hd[t, i, i], 0.0)))
                if sc > sc_grad:
                    sc_grad = sc
        if nd_err <= nd_tol and step_inf <= step_tol and sc_grad <= sg_tol:
            return True, 0, it, z, f, nd_err, step_inf, sc_grad, True, Ld_best, Ls_best
        alpha = 1.0
        accepted = False
        z_new = z
        f_new = f
        for _ in range(max_bt):
            cand = z + alpha * p_dir
            ok_c, fc = _eval_f_only_nd(cand, y, yc, A, invQ, logQ, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r)
            if ok_c and fc <= f + armijo_c1 * alpha * gTp + 1.0e-13 * max(1.0, abs(f)):
                z_new = cand; f_new = fc; accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return False, 4, it, z, f, nd_err, step_inf, sc_grad, True, Ld_best, Ls_best
        z = z_new; f = f_new
        ok, f, g, Hd, Ho = _eval_fgH_nd(z, y, yc, A, invQ, logQ, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r)
        if not ok:
            return False, 5, it, z, f, nd_err, step_inf, sc_grad, False, Ld_best, Ls_best
    spd, Ld, Ls = _block_chol_nd(Hd, Ho)
    if spd:
        Ld_best = Ld; Ls_best = Ls
    return False, 6, max_iter, z, f, nd_err, step_inf, sc_grad, spd, Ld_best, Ls_best


@njit(cache=True)
def _apply3_nd(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply M^{otimes 3} to 3-tensor X via 3 sequential mode contractions: O(d^4)."""
    d = M.shape[0]
    T1 = np.zeros((d, d, d), dtype=np.float64)
    T2 = np.zeros((d, d, d), dtype=np.float64)
    Y = np.zeros((d, d, d), dtype=np.float64)
    for a in range(d):
        for j in range(d):
            for k in range(d):
                s = 0.0
                for i in range(d):
                    s += M[a, i] * X[i, j, k]
                T1[a, j, k] = s
    for a in range(d):
        for b in range(d):
            for k in range(d):
                s = 0.0
                for j in range(d):
                    s += M[b, j] * T1[a, j, k]
                T2[a, b, k] = s
    for a in range(d):
        for b in range(d):
            for c in range(d):
                s = 0.0
                for k in range(d):
                    s += M[c, k] * T2[a, b, k]
                Y[a, b, c] = s
    return Y


@njit(cache=True)
def _apply3_nd_vjp(M: np.ndarray, X: np.ndarray, bY: np.ndarray):
    """Exact reverse-mode VJP of _apply3_nd(M, X) -> (bM, bX) in O(d^4)."""
    d = M.shape[0]
    T1 = np.zeros((d, d, d), dtype=np.float64)
    T2 = np.zeros((d, d, d), dtype=np.float64)
    for a in range(d):
        for j in range(d):
            for k in range(d):
                s = 0.0
                for i in range(d):
                    s += M[a, i] * X[i, j, k]
                T1[a, j, k] = s
    for a in range(d):
        for b in range(d):
            for k in range(d):
                s = 0.0
                for j in range(d):
                    s += M[b, j] * T1[a, j, k]
                T2[a, b, k] = s

    bM = np.zeros((d, d), dtype=np.float64)
    bT2 = np.zeros((d, d, d), dtype=np.float64)
    for a in range(d):
        for b in range(d):
            for c in range(d):
                by = bY[a, b, c]
                for k in range(d):
                    bT2[a, b, k] += by * M[c, k]
                    bM[c, k] += by * T2[a, b, k]
    bT1 = np.zeros((d, d, d), dtype=np.float64)
    for a in range(d):
        for b in range(d):
            for k in range(d):
                bt = bT2[a, b, k]
                for j in range(d):
                    bT1[a, j, k] += bt * M[b, j]
                    bM[b, j] += bt * T1[a, j, k]
    bX = np.zeros((d, d, d), dtype=np.float64)
    for a in range(d):
        for j in range(d):
            for k in range(d):
                bt = bT1[a, j, k]
                for i in range(d):
                    bX[i, j, k] += bt * M[a, i]
                    bM[a, i] += bt * X[i, j, k]
    return bM, bX


@njit(cache=True)
def _traj_lap2_grad_nd_numba(z, y, A, invQ, invV0, C, b, logdt, is_nb, r, log_r, Ld, Ls, S):
    """Exact O(T d^4) forward c2 = b4 + b31 + b32 and reverse-mode gradient wrt (A,Q,C,b,log_r,z)."""
    T = z.shape[0]; d = z.shape[1]; M = C.shape[0]
    b4 = 0.0
    v = np.zeros((T, d), dtype=np.float64)
    T3 = np.zeros((T, d, d, d), dtype=np.float64)
    for t in range(T):
        zt = z[t]; St = S[t]
        for j in range(M):
            eta = b[j]
            for k in range(d):
                eta += C[j, k] * zt[k]
            ok, _, _, d3, d4, _, _, _, _, _ = _obs_derivs_5_cf(y[t, j], logdt + eta, is_nb, r[j], log_r[j])
            if not ok:
                return False, 0.0, 0.0, 0.0, 0.0, np.zeros((d, d)), np.zeros((d, d)), np.zeros((M, d)), np.zeros(M), np.zeros(M), np.zeros((T, d))
            # stj = c_j^T S_t c_j
            stj = 0.0
            for p in range(d):
                cp = C[j, p]
                for q in range(d):
                    stj += cp * St[p, q] * C[j, q]
            b4 -= 0.125 * d4 * stj * stj
            gs = d3 * stj
            for p in range(d):
                v[t, p] += gs * C[j, p]
            for a in range(d):
                dca = d3 * C[j, a]
                for bb in range(d):
                    dcab = dca * C[j, bb]
                    for cc in range(d):
                        T3[t, a, bb, cc] += dcab * C[j, cc]

    # Forward B31 = 0.125 * ||L^{-1} v||^2
    y_fwd = np.empty((T, d), dtype=np.float64)
    b31_sq = 0.0
    for t in range(T):
        rr = v[t].copy()
        if t > 0:
            for i in range(d):
                s = 0.0
                for k in range(d):
                    s += Ls[t - 1, i, k] * y_fwd[t - 1, k]
                rr[i] -= s
        for i in range(d):
            s = rr[i]
            for k in range(i):
                s -= Ld[t, i, k] * y_fwd[t, k]
            yi = s / Ld[t, i, i]
            y_fwd[t, i] = yi
            b31_sq += yi * yi
    b31 = 0.125 * b31_sq

    # Forward B32
    A_hist = np.zeros((T, d, d, d), dtype=np.float64)
    W_hist = np.empty((T, d, d, d), dtype=np.float64)
    M_hist = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    b32 = 0.0
    for t in range(T):
        if t > 0:
            invL = _inv_lower_d(Ld[t - 1])
            Mt = -(Ls[t - 1] @ invL)
            M_hist[t - 1] = Mt
            A_hist[t] = _apply3_nd(Mt, A_hist[t - 1] + T3[t - 1])
        U = T3[t] + 2.0 * A_hist[t]
        W = _apply3_nd(S[t], U)
        W_hist[t] = W
        for a in range(d):
            for bb in range(d):
                for cc in range(d):
                    b32 += W[a, bb, cc] * T3[t, a, bb, cc]
    b32 /= 12.0
    c2 = b4 + b31 + b32
    if not math.isfinite(c2):
        return False, 0.0, 0.0, 0.0, 0.0, np.zeros((d, d)), np.zeros((d, d)), np.zeros((M, d)), np.zeros(M), np.zeros(M), np.zeros((T, d))

    # Reverse buffers
    bS = np.zeros((T, d, d), dtype=np.float64)
    bv = np.zeros((T, d), dtype=np.float64)
    bT3 = np.zeros((T, d, d, d), dtype=np.float64)
    bLd = np.zeros((T, d, d), dtype=np.float64)
    bLs = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)

    # Reverse B31
    acc_y = np.zeros(d, dtype=np.float64)
    for t in range(T - 1, -1, -1):
        by = 0.25 * y_fwd[t] + acc_y
        br = np.zeros(d, dtype=np.float64)
        for i in range(d - 1, -1, -1):
            bri = by[i] / Ld[t, i, i]
            br[i] = bri
            for k in range(i + 1):
                bLd[t, i, k] -= bri * y_fwd[t, k]
            for k in range(i):
                by[k] -= bri * Ld[t, i, k]
        bv[t] = br
        if t > 0:
            for i in range(d):
                for k in range(d):
                    bLs[t - 1, i, k] -= br[i] * y_fwd[t - 1, k]
            for k in range(d):
                s = 0.0
                for i in range(d):
                    s += Ls[t - 1, i, k] * br[i]
                acc_y[k] = -s

    # Reverse B32
    c12 = 1.0 / 12.0
    bA = np.zeros((d, d, d), dtype=np.float64)
    for t in range(T - 1, -1, -1):
        U = T3[t] + 2.0 * A_hist[t]
        bT3[t] += c12 * W_hist[t]
        bSt, bU = _apply3_nd_vjp(S[t], U, c12 * T3[t])
        bS[t] += bSt
        bT3[t] += bU
        bA += 2.0 * bU
        if t > 0:
            bM, bSrc = _apply3_nd_vjp(M_hist[t - 1], A_hist[t - 1] + T3[t - 1], bA)
            bT3[t - 1] += bSrc
            bA = bSrc.copy()
            invL = _inv_lower_d(Ld[t - 1])
            bLs[t - 1] -= bM @ invL.T
            tmp = invL.T @ (Ls[t - 1].T @ bM) @ invL.T
            for i in range(d):
                for j in range(i + 1):
                    bLd[t - 1, i, j] += tmp[i, j]

    # Reverse observations -> bS, dc2_dC, dc2_db, dc2_dlogr, vz
    dc2_dC = np.zeros((M, d), dtype=np.float64)
    dc2_db = np.zeros(M, dtype=np.float64)
    dc2_dlogr = np.zeros(M, dtype=np.float64)
    vz = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        zt = z[t]; St = S[t]; bvt = bv[t]; bt3 = bT3[t]
        for j in range(M):
            cj = C[j]
            eta = b[j]
            for k in range(d):
                eta += cj[k] * zt[k]
            _, _, _, d3, d4, d5, _, _, d3_dr, d4_dr = _obs_derivs_5_cf(y[t, j], logdt + eta, is_nb, r[j], log_r[j])
            stj = 0.0
            Sc = np.zeros(d, dtype=np.float64)
            for p in range(d):
                s = 0.0
                for q in range(d):
                    s += St[p, q] * cj[q]
                Sc[p] = s
                stj += cj[p] * s
            bvc = 0.0
            for p in range(d):
                bvc += bvt[p] * cj[p]
            bstj = -0.25 * d4 * stj + bvc * d3
            for p in range(d):
                for q in range(d):
                    bS[t, p, q] += bstj * cj[p] * cj[q]
            # p3 = <bt3, c^{\otimes 3}> and grad_c p3
            p3 = 0.0
            gp3 = np.zeros(d, dtype=np.float64)
            for a in range(d):
                ca = cj[a]
                for bb in range(d):
                    cab = ca * cj[bb]
                    for cc in range(d):
                        w = bt3[a, bb, cc]
                        p3 += w * cab * cj[cc]
                        gp3[a] += w * cj[bb] * cj[cc]
                        gp3[bb] += w * ca * cj[cc]
                        gp3[cc] += w * cab
            w_eta = -0.125 * stj * stj * d5 + bvc * stj * d4 + p3 * d4
            dc2_db[j] += w_eta
            for p in range(d):
                vz[t, p] += cj[p] * w_eta
                dc2_dC[j, p] += zt[p] * w_eta + bstj * 2.0 * Sc[p] + bvt[p] * d3 * stj + d3 * gp3[p]
            if is_nb:
                dc2_dlogr[j] += -0.125 * stj * stj * d4_dr + bvc * stj * d3_dr + p3 * d3_dr

    # Reverse d x d block Takahashi (t = 0..T-1)
    for t in range(T):
        bS_sym = 0.5 * (bS[t] + bS[t].T)
        invL = _inv_lower_d(Ld[t])
        b_invL = 2.0 * (invL @ bS_sym)
        if t < T - 1:
            K = Ls[t] @ invL
            bS[t + 1] += K @ bS_sym @ K.T
            bK = 2.0 * (S[t + 1] @ K @ bS_sym)
            bLs[t] += bK @ invL.T
            b_invL += Ls[t].T @ bK
        tmp = -(invL.T @ b_invL @ invL.T)
        for i in range(d):
            for j in range(i + 1):
                bLd[t, i, j] += tmp[i, j]

    # Reverse d x d block Cholesky (t = T-1..1, then t = 0)
    bHdiag = np.zeros((T, d, d), dtype=np.float64)
    boff = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    for t in range(T - 1, 0, -1):
        bSch = _chol_vjp_d(Ld[t], bLd[t])
        bHdiag[t] += bSch
        bLs[t - 1] -= 2.0 * (bSch @ Ls[t - 1])
        invL = _inv_lower_d(Ld[t - 1])
        boff[t - 1] = bLs[t - 1] @ invL
        tmp = -(invL.T @ (bLs[t - 1].T @ Ls[t - 1]))
        for i in range(d):
            for j in range(i + 1):
                bLd[t - 1, i, j] += tmp[i, j]
    bHdiag[0] += _chol_vjp_d(Ld[0], bLd[0])

    # Accumulate bHdiag/boff into dc2_dA, dc2_dQ, dc2_dC, dc2_db, dc2_dlogr, vz
    dc2_dA = np.zeros((d, d), dtype=np.float64)
    dc2_dQ = np.zeros((d, d), dtype=np.float64)
    if T > 1:
        bATQ = np.zeros((d, d), dtype=np.float64)
        bQsum = np.zeros((d, d), dtype=np.float64)
        bOsum = np.zeros((d, d), dtype=np.float64)
        for t in range(T - 1):
            bATQ += bHdiag[t]
            bQsum += bHdiag[t + 1]
            bOsum += boff[t]
        bATQs = 0.5 * (bATQ + bATQ.T)
        bQsums = 0.5 * (bQsum + bQsum.T)
        dc2_dA += 2.0 * (invQ @ A @ bATQs) - invQ @ bOsum
        dc2_dQ -= invQ @ (A @ bATQs @ A.T + bQsums - 0.5 * (bOsum @ A.T + A @ bOsum.T)) @ invQ

    for t in range(T):
        zt = z[t]; bHt = 0.5 * (bHdiag[t] + bHdiag[t].T)
        for j in range(M):
            cj = C[j]
            eta = b[j]
            for k in range(d):
                eta += cj[k] * zt[k]
            _, _, _, d3, _, _, _, d2_dr, _, _ = _obs_derivs_5_cf(y[t, j], logdt + eta, is_nb, r[j], log_r[j])
            bHc = np.zeros(d, dtype=np.float64)
            quad = 0.0
            for p in range(d):
                s = 0.0
                for q in range(d):
                    s += bHt[p, q] * cj[q]
                bHc[p] = s
                quad += cj[p] * s
            qd3 = quad * d3
            dc2_db[j] += qd3
            for p in range(d):
                vz[t, p] += cj[p] * qd3
                dc2_dC[j, p] += zt[p] * qd3 + 2.0 * d2_from_cf(y[t, j], logdt + eta, is_nb, r[j], log_r[j]) * bHc[p]
            if is_nb:
                dc2_dlogr[j] += quad * d2_dr
    return True, c2, b4, b31, b32, dc2_dA, dc2_dQ, dc2_dC, dc2_db, dc2_dlogr, vz


@njit(cache=True)
def d2_from_cf(yv: float, loglam: float, is_nb: bool, rj: float, log_rj: float) -> float:
    if not is_nb:
        return math.exp(loglam)
    p = _expit_s(loglam - log_rj)
    return (yv + rj) * p * (1.0 - p)


# ---------------------------------------------------------------------------
# General-d Cayley P_inf = I_d model wrapper
# ---------------------------------------------------------------------------

def build_layout_nd_cayley(d: int, M: int, family: str):
    n_k = d * (d - 1) // 2
    blocks = [("u", 0, d)]
    bnds = [RC.ALPHA_BOUNDS] * d
    pos = d
    if n_k > 0:
        blocks.append(("k", pos, pos + n_k))
        bnds.extend([RC.K_BOUNDS] * n_k)
        pos += n_k
    blocks.append(("C", pos, pos + M * d))
    bnds.extend([RC.C_FREE_BOUNDS] * (M * d))
    pos += M * d
    blocks.append(("b", pos, pos + M))
    bnds.extend([RC.B_BOUNDS] * M)
    pos += M
    if family == "nb":
        blocks.append(("log_r", pos, pos + M))
        bnds.extend([RC.LOG_R_BOUNDS] * M)
        pos += M
    return blocks, np.asarray(bnds, dtype=np.float64)


def cayley_R_from_k(d: int, k_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if d == 1:
        return np.ones((1, 1), dtype=np.float64), np.ones((1, 1), dtype=np.float64)
    K = np.zeros((d, d), dtype=np.float64)
    iu = np.triu_indices(d, 1)
    K[iu] = k_vec
    K = K - K.T
    W = np.linalg.inv(np.eye(d, dtype=np.float64) + K)
    R = 2.0 * W - np.eye(d, dtype=np.float64)
    return R, W


def k_from_R_cayley(R: np.ndarray) -> np.ndarray:
    d = R.shape[0]
    if d == 1:
        return np.zeros(0, dtype=np.float64)
    # K = (I - R) (I + R)^{-1}; ensure I + R well-conditioned by flipping a sign pair if needed
    K = (np.eye(d) - R) @ np.linalg.inv(np.eye(d) + R)
    K = 0.5 * (K - K.T)
    return K[np.triu_indices(d, 1)]


def convert_real2_pinf_to_cayley(p2: dict[str, Any], M: int, family: str) -> tuple[np.ndarray, dict[str, Any]]:
    s1 = float(p2["s1"]); s2 = float(p2["s2"]); phi = float(p2["phi"])
    if abs(phi) > 0.5 * math.pi:
        s1 = -s1; s2 = -s2
        phi = phi - math.copysign(math.pi, phi)
    k01 = math.tan(0.5 * phi)
    u1 = math.atanh(max(min(s1 / RC.RHO_MAX, 1.0 - 1.0e-12), -1.0 + 1.0e-12))
    u2 = math.atanh(max(min(s2 / RC.RHO_MAX, 1.0 - 1.0e-12), -1.0 + 1.0e-12))
    blocks, bnds = build_layout_nd_cayley(2, M, family)
    parts = [np.array([u1, u2]), np.array([k01]), np.asarray(p2["C"], dtype=np.float64).reshape(-1), np.asarray(p2["b"], dtype=np.float64)]
    if family == "nb":
        parts.append(np.log(np.asarray(p2["r"], dtype=np.float64)))
    raw = np.concatenate(parts)
    raw = np.clip(raw, bnds[:, 0], bnds[:, 1])
    return raw, {"blocks": blocks, "bounds": bnds}


class ModelNDLap2Grad:
    def __init__(self, Y: np.ndarray, d: int, family: str, dt: float):
        self.Y = np.ascontiguousarray(Y, dtype=np.float64)
        self.T, self.M = self.Y.shape
        self.d = int(d)
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = build_layout_nd_cayley(self.d, self.M, self.family)
        self.iu = np.triu_indices(self.d, 1) if self.d > 1 else None
        self._warm_z: np.ndarray | None = None

    def decode(self, raw: np.ndarray) -> dict[str, Any]:
        x = np.asarray(raw, dtype=np.float64)
        d = self.d
        u = x[:d].copy()
        s = RC.RHO_MAX * np.tanh(u)
        k_vec = np.zeros(0, dtype=np.float64)
        C = b = r = None
        for name, st, en in self.blocks:
            if name == "k":
                k_vec = x[st:en].copy()
            elif name == "C":
                C = x[st:en].reshape(self.M, d).copy()
            elif name == "b":
                b = x[st:en].copy()
            elif name == "log_r":
                r = np.exp(x[st:en])
        R, W = cayley_R_from_k(d, k_vec)
        A = s[:, None] * R
        q_diag = 1.0 - s * s
        Q = np.diag(q_diag)
        V0 = np.eye(d, dtype=np.float64)
        return {
            "family": self.family, "d": d, "u": u, "s": s, "k": k_vec,
            "R": R, "W": W, "A": A, "Q": Q, "q_diag": q_diag, "V0": V0,
            "C": C, "b": b, "r": r,
        }

    def eval_obj_grad(
        self,
        raw: np.ndarray,
        order: int = 2,
        warm: bool = False,
        reg_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = self.decode(raw)
        d = self.d
        A = np.ascontiguousarray(p["A"], dtype=np.float64)
        q_diag = p["q_diag"]
        if np.any(q_diag <= 1.0e-15):
            raise RuntimeError("degenerate q_diag")
        invQ = np.ascontiguousarray(np.diag(1.0 / q_diag))
        logQ = float(np.sum(np.log(q_diag)))
        invV0 = np.eye(d, dtype=np.float64)
        logV0 = 0.0
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        if not self.is_nb:
            rv = np.ones(self.M, dtype=np.float64)
            lrv = np.zeros(self.M, dtype=np.float64)
            yc = self.y_lf
        else:
            rv = np.ascontiguousarray(p["r"], dtype=np.float64)
            lrv = np.log(rv)
            yc = _nb_yc_cf_numba(self.Y, self.y_lf, rv, RC.NB_CF_MAX_Y)
        zi = np.ascontiguousarray(self._warm_z) if (warm and self._warm_z is not None) else np.zeros((self.T, d), dtype=np.float64)
        ok, rc, nit, zn, fn, nde, sti, scg, spd, Ld, Ls = _solve_mode_nd(
            zi, self.Y, yc, A, invQ, logQ, invV0, logV0, C, b,
            self.logdt, RC.ETA_EXP_CAP, self.is_nb, rv, lrv,
            RC.MODE_MAX_ITER, RC.MODE_NEWTON_DEC_ERR_TOL, RC.MODE_STEP_INF_TOL,
            RC.MODE_SCALED_GRAD_INF_TOL, RC.MODE_ARMIJO_C1, RC.MODE_MAX_BACKTRACKS,
        )
        if not ok or not spd:
            raise RuntimeError(f"nd mode cert failed d={d} rc={rc} spd={spd} nit={nit} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
        if warm:
            self._warm_z = zn.copy()

        ld = 2.0 * float(np.sum(np.log(np.diagonal(Ld, axis1=1, axis2=2))))
        ll_lap1 = -(float(fn) + 0.5 * ld - 0.5 * float(self.T * d) * LOG2PI)

        T = self.T
        S, Roff = _block_takahashi_nd(Ld, Ls)
        G_A = np.zeros((d, d), dtype=np.float64)
        G_Q = np.zeros((d, d), dtype=np.float64)
        G_C = np.zeros((self.M, d), dtype=np.float64)
        G_b = np.zeros(self.M, dtype=np.float64)
        G_logr = np.zeros(self.M, dtype=np.float64)

        if T > 1:
            S_sum0 = np.sum(S[:T - 1], axis=0)
            S_sum1 = np.sum(S[1:], axis=0)
            R_sum = np.sum(Roff, axis=0)
            Res = zn[1:] - zn[:-1] @ A.T
            G_A -= (invQ @ Res.T) @ zn[:-1]
            G_A += invQ @ (A @ S_sum0 - R_sum)
            Sres = Res.T @ Res
            G_Q += 0.5 * ((T - 1) * invQ - invQ @ Sres @ invQ)
            G_Q += 0.5 * (
                -invQ @ S_sum1 @ invQ
                - invQ @ (A @ S_sum0 @ A.T) @ invQ
                + invQ @ (R_sum @ A.T + A @ R_sum.T) @ invQ
            )

        loglam = self.logdt + zn @ C.T + b[None, :]
        Adiag = np.einsum("ij,tjk,ik->ti", C, S, C)
        if not self.is_nb:
            lam = np.exp(loglam)
            d1 = lam - self.Y; d2 = lam; d3 = lam
        else:
            diff = loglam - lrv[None, :]
            p_nb = expit(diff); q_nb = 1.0 - p_nb
            yr = self.Y + rv[None, :]
            d1 = yr * p_nb - self.Y
            d2 = yr * (p_nb * q_nb)
            d3 = d2 * (1.0 - 2.0 * p_nb)
            G_logr += _nb_dlogr_data_cf_numba(self.Y, loglam, rv, lrv, RC.NB_CF_MAX_Y)

        G_b += np.sum(d1, axis=0) + 0.5 * np.sum(Adiag * d3, axis=0)
        G_C += d1.T @ zn
        G_C += np.einsum("ti,tjk,ik->ij", d2, S, C)
        G_C += 0.5 * (Adiag * d3).T @ zn
        if self.is_nb:
            fy = self.Y / (self.Y + rv[None, :])
            p_nb = expit(loglam - lrv[None, :])
            d2_dr = d2 * (2.0 * p_nb - fy)
            G_logr += 0.5 * np.sum(Adiag * d2_dr, axis=0)

        rhs_z = 0.5 * ((Adiag * d3) @ C)
        c2 = b4 = b31 = b32 = 0.0
        if order == 2:
            ok2, c2, b4, b31, b32, dc2_dA, dc2_dQ, dc2_dC, dc2_db, dc2_dlogr, vz = _traj_lap2_grad_nd_numba(
                zn, self.Y, A, invQ, invV0, C, b, self.logdt, self.is_nb, rv, lrv, Ld, Ls, S
            )
            if not ok2:
                raise RuntimeError("nd lap2 grad failed")
            G_A -= dc2_dA
            G_Q -= dc2_dQ
            G_C -= dc2_dC
            G_b -= dc2_db
            G_logr -= dc2_dlogr
            rhs_z = rhs_z - vz

        # Implicit mode sensitivity: H w = rhs_z
        w = _block_solve_nd(Ld, Ls, rhs_z)
        if T > 1:
            Res = zn[1:] - zn[:-1] @ A.T
            Vw = w[1:] - w[:-1] @ A.T
            G_A += invQ @ (Vw.T @ zn[:-1] + Res.T @ w[:-1])
            G_Q += 0.5 * (invQ @ (Vw.T @ Res + Res.T @ Vw) @ invQ)
        wC = w @ C.T
        G_b -= np.sum(wC * d2, axis=0)
        G_C -= d1.T @ w + (wC * d2).T @ zn
        if self.is_nb:
            p_nb = expit(loglam - lrv[None, :])
            q_nb = 1.0 - p_nb
            d1_dr = p_nb * (rv[None, :] * p_nb - self.Y * q_nb)
            G_logr -= np.sum(wC * d1_dr, axis=0)

        # Chain rule to Cayley P_inf = I_d parameters (u, k, C, b, log_r)
        s = p["s"]; u = p["u"]; R = p["R"]; W = p["W"]
        G_s = np.sum(G_A * R, axis=1) - 2.0 * s * np.diag(G_Q)
        G_u = G_s * RC.RHO_MAX * (1.0 - np.tanh(u) ** 2)
        grad_raw = np.zeros(raw.shape, dtype=np.float64)
        grad_raw[:d] = G_u
        if d > 1:
            G_R = s[:, None] * G_A
            GK = -2.0 * (W.T @ G_R @ W.T)
            G_k = GK[self.iu] - GK.T[self.iu]
        else:
            G_k = np.zeros(0, dtype=np.float64)
        for name, st, en in self.blocks:
            if name == "k":
                grad_raw[st:en] = G_k
            elif name == "C":
                grad_raw[st:en] = G_C.reshape(-1)
            elif name == "b":
                grad_raw[st:en] = G_b
            elif name == "log_r":
                grad_raw[st:en] = G_logr

        ll_use = float(ll_lap1 + c2) if order == 2 else float(ll_lap1)
        pen, pen_g = RC.penalty_and_grad_nd(p, self.blocks, raw.size, reg_cfg)
        obj_unscaled = -ll_use + pen
        grad_raw = grad_raw + pen_g
        return {
            "ll": ll_use,
            "ll_lap1": float(ll_lap1),
            "c2": float(c2),
            "b4": float(b4),
            "b31": float(b31),
            "b32": float(b32),
            "penalty": float(pen),
            "neg_ll": float(-ll_use),
            "obj_unscaled": float(obj_unscaled),
            "grad_raw": grad_raw,
            "z_mode": zn,
            "params": p,
            "mode_cert": {
                "ok": bool(ok),
                "rc": int(rc),
                "nit": int(nit),
                "newton_dec_err": float(nde),
                "step_inf": float(sti),
                "scaled_grad_inf": float(scg),
                "spd": bool(spd),
            },
        }


# ---------------------------------------------------------------------------
# Multistart init + 1/(T*M)-scaled optimizer
# ---------------------------------------------------------------------------

def make_nd_multistarts(
    Y: np.ndarray, d: int, family: str, dt: float, seed_key: tuple[Any, ...], n_starts: int = 2
) -> list[np.ndarray]:
    T, M = Y.shape
    blocks, bnds = build_layout_nd_cayley(d, M, family)
    rng = np.random.default_rng(RC.real3_seed("init", d, family, *seed_key))
    mu = np.maximum(np.mean(Y, axis=0), 0.05)
    vr = np.var(Y, axis=0)
    logY = np.log(Y + 0.5)
    Xc = logY - np.mean(logY, axis=0, keepdims=True)
    _, S_sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    k_use = min(d, Vt.shape[0])
    C0 = np.zeros((M, d), dtype=np.float64)
    scale_sv = np.minimum(S_sv[:k_use] / math.sqrt(float(T)), 0.7)
    C0[:, :k_use] = Vt[:k_use].T * scale_sv[None, :]
    if k_use < d:
        C0[:, k_use:] = rng.standard_normal((M, d - k_use)) * 0.08
    # Compute AR(1) lag-1 correlation along latent directions for s init
    Z_est = Xc @ Vt[:k_use].T / np.maximum(S_sv[:k_use] / math.sqrt(float(T)), 0.2)[None, :]
    s0 = np.full(d, 0.55, dtype=np.float64)
    for k in range(k_use):
        zk = Z_est[:, k]
        den = float(np.dot(zk[:-1], zk[:-1]))
        if den > 1.0e-9:
            rho_k = float(np.dot(zk[1:], zk[:-1]) / den)
            s0[k] = float(np.clip(abs(rho_k), 0.2, 0.88))
    b0 = np.clip(np.log(mu / dt) - 0.5 * np.sum(C0 * C0, axis=1), RC.B_BOUNDS[0] + 0.5, RC.B_BOUNDS[1] - 0.5)
    lr0 = np.array([
        math.log(20.0 if vr[j] <= 1.05 * mu[j] else float(np.clip((mu[j] ** 2) / max(vr[j] - mu[j], 1.0e-4), 0.3, 30.0)))
        for j in range(M)
    ], dtype=np.float64)

    out = []
    n_k = d * (d - 1) // 2
    for st in range(n_starts):
        if st == 0:
            s_i = s0.copy()
            k_i = np.zeros(n_k, dtype=np.float64)
            C_i = C0.copy()
            b_i = b0.copy()
            lr_i = lr0.copy()
        else:
            s_i = np.clip(s0 * 0.6 + rng.uniform(-0.15, 0.15, size=d), 0.15, 0.85)
            k_i = rng.uniform(-0.25, 0.25, size=n_k)
            C_i = C0 * 0.5 + rng.standard_normal((M, d)) * 0.15
            b_i = b0.copy()
            lr_i = lr0 + rng.uniform(-0.35, 0.35, size=M)
        u_i = np.arctanh(np.clip(s_i / RC.RHO_MAX, -0.99, 0.99))
        parts = [u_i]
        if n_k > 0:
            parts.append(k_i)
        parts.extend([C_i.reshape(-1), b_i])
        if family == "nb":
            parts.append(lr_i)
        raw = np.clip(np.concatenate(parts), bnds[:, 0], bnds[:, 1])
        out.append(raw)
    return out


def _proj_grad_inf(x: np.ndarray, g: np.ndarray, bnds: np.ndarray) -> float:
    pg = np.empty_like(g)
    for i in range(x.size):
        lo, hi = bnds[i, 0], bnds[i, 1]
        if x[i] <= lo + 1.0e-12 and g[i] > 0.0:
            pg[i] = 0.0
        elif x[i] >= hi - 1.0e-12 and g[i] < 0.0:
            pg[i] = 0.0
        else:
            pg[i] = g[i]
    return float(np.max(np.abs(pg)))


def fit_nd_exact_grad(
    Y: np.ndarray,
    d: int,
    family: str,
    dt: float,
    order: int,
    x0: np.ndarray,
    reg_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = ModelNDLap2Grad(Y, d, family, dt)
    scale = float(mod.T * mod.M)
    x0c = np.clip(np.asarray(x0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    ev0 = mod.eval_obj_grad(x0c, order=order, warm=True, reg_cfg=reg_cfg)
    g0_norm = float(np.linalg.norm(ev0["grad_raw"] / scale))

    def _fg(x: np.ndarray):
        try:
            ev = mod.eval_obj_grad(x, order=order, warm=True, reg_cfg=reg_cfg)
            return float(ev["obj_unscaled"] / scale), np.ascontiguousarray(ev["grad_raw"] / scale, dtype=np.float64)
        except Exception:
            return float("nan"), np.full(x.shape, float("nan"), dtype=np.float64)

    res = minimize(
        _fg, x0c, method="L-BFGS-B", jac=True, bounds=mod.bounds,
        options={"maxiter": RC.OPT_MAXITER, "maxcor": RC.OPT_MAXCOR, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL},
    )
    rt = time.perf_counter() - t0
    xf = np.clip(np.asarray(res.x, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    try:
        evf = mod.eval_obj_grad(xf, order=order, warm=False, reg_cfg=reg_cfg)
        cert_ok = bool(evf["mode_cert"]["ok"] and evf["mode_cert"]["spd"])
        ll = float(evf["ll"])
        anom = bool(ll > RC.POSITIVE_COUNT_LL_TOL)
        p = evf["params"]
        C = np.asarray(p["C"], dtype=np.float64)
        eigvals = np.maximum(np.linalg.eigvalsh(C.T @ C), 0.0)
        tr = float(np.sum(eigvals))
        tr2 = float(np.sum(eigvals * eigvals))
        eff_rank = float((tr * tr) / tr2) if tr2 > 1.0e-30 else 0.0
        pg = _proj_grad_inf(xf, evf["grad_raw"] / scale, mod.bounds)
        svs = sorted([abs(float(v)) for v in p["s"]], reverse=True)
        return {
            "ok": bool(cert_ok and math.isfinite(ll) and not anom),
            "cert_ok": cert_ok,
            "positive_count_ll_anomaly": anom,
            "optimizer_success": bool(res.success),
            "optimizer_nit": int(res.nit),
            "optimizer_message": str(res.message),
            "g0_scaled_norm": g0_norm,
            "projected_grad_inf": pg,
            "log_marg_lik_final": ll,
            "ll_lap1_at_final": float(evf["ll_lap1"]),
            "c2_at_final": float(evf["c2"]),
            "penalty_final": float(evf["penalty"]),
            "obj_unscaled_final": float(evf["obj_unscaled"]),
            "eff_rank_pr": eff_rank,
            "s_abs_sorted": svs,
            "mode_cert": evf["mode_cert"],
            "runtime_seconds": float(rt),
            "raw_final": [float(v) for v in xf],
            "params": {
                "d": int(d),
                "family": family,
                "A": p["A"].tolist(),
                "Q": p["Q"].tolist(),
                "V0": p["V0"].tolist(),
                "C": p["C"].tolist(),
                "b": p["b"].tolist(),
                "r": (p["r"].tolist() if p["r"] is not None else None),
                "s": p["s"].tolist(),
                "u": p["u"].tolist(),
                "k": p["k"].tolist(),
            },
        }
    except Exception as exc:
        return {
            "ok": False, "cert_ok": False, "positive_count_ll_anomaly": False,
            "optimizer_success": False, "optimizer_nit": int(res.nit),
            "optimizer_message": f"final_eval_failed:{exc}",
            "g0_scaled_norm": g0_norm, "projected_grad_inf": math.inf,
            "log_marg_lik_final": None, "runtime_seconds": float(rt),
        }


# ---------------------------------------------------------------------------
# Independent cancellation-free dense PyTorch float64 autograd verifier
# ---------------------------------------------------------------------------

def _torch_nb_nll_cf(Yt: torch.Tensor, loglam: torch.Tensor, r_row: torch.Tensor, max_y_sum: int = RC.NB_CF_MAX_Y):
    """Exact cancellation-free NB NLL using finite sum for y <= max_y_sum."""
    y_max = int(torch.max(Yt).item())
    if y_max <= max_y_sum and y_max > 0:
        m = torch.arange(y_max, dtype=torch.float64)[None, None, :]
        mask = (m < Yt[:, :, None]).to(torch.float64)
        log_rf = torch.sum(mask * torch.log(r_row[:, :, None] + m), dim=2)
        yc = torch.lgamma(Yt + 1.0) - log_rf
    elif y_max == 0:
        yc = torch.zeros_like(Yt)
    else:
        yc = torch.lgamma(Yt + 1.0) + torch.lgamma(r_row) - torch.lgamma(Yt + r_row)
    diff = loglam - torch.log(r_row)
    # Use log1p(exp(diff)) / Taylor series for small u to avoid O(u) cancellation
    u = torch.exp(torch.clamp(diff, max=30.0))
    log1p_u_taylor = u * (1.0 - u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * 0.2))))
    log_q_small = -log1p_u_taylor
    log_q_gen = -torch.logaddexp(torch.zeros_like(diff), diff)
    log_q = torch.where(diff < -10.0, log_q_small, log_q_gen)
    log_p = diff + log_q
    nll = yc - r_row * log_q - Yt * log_p
    p = torch.sigmoid(diff)
    q = 1.0 - p
    yr = Yt + r_row
    pq = p * q
    d2 = yr * pq
    d3 = d2 * (1.0 - 2.0 * p)
    d4 = d2 * (1.0 - 6.0 * pq)
    return nll, d2, d3, d4


def torch_dense_lap2_grad_nd(
    Y: np.ndarray, d: int, raw: np.ndarray, family: str, dt: float, z_mode: np.ndarray, order: int = 2
) -> np.ndarray:
    T, M = Y.shape
    is_nb = family == "nb"
    logdt = math.log(dt)
    Yt = torch.tensor(Y, dtype=torch.float64)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    zt = torch.tensor(z_mode, dtype=torch.float64, requires_grad=True)

    s = RC.RHO_MAX * torch.tanh(xt[:d])
    pos = d
    n_k = d * (d - 1) // 2
    if n_k > 0:
        kv = xt[pos:pos + n_k]
        pos += n_k
        K = torch.zeros((d, d), dtype=torch.float64)
        iu = np.triu_indices(d, 1)
        K[iu[0], iu[1]] = kv
        K = K - K.T
        R = 2.0 * torch.linalg.inv(torch.eye(d, dtype=torch.float64) + K) - torch.eye(d, dtype=torch.float64)
    else:
        R = torch.ones((1, 1), dtype=torch.float64)
    C = xt[pos:pos + M * d].reshape(M, d)
    b = xt[pos + M * d:pos + M * d + M]
    r = torch.exp(xt[pos + M * d + M:]) if is_nb else None
    A = s[:, None] * R
    q_diag = 1.0 - s * s
    invQ = torch.diag(1.0 / q_diag)
    logQ = torch.sum(torch.log(q_diag))
    invV0 = torch.eye(d, dtype=torch.float64)

    f = 0.5 * (d * LOG2PI + torch.sum(zt[0] * zt[0]))
    if T > 1:
        Res = zt[1:] - zt[:-1] @ A.T
        f = f + 0.5 * (T - 1) * (d * LOG2PI + logQ) + 0.5 * torch.sum((Res @ invQ) * Res)
    loglam = logdt + zt @ C.T + b[None, :]
    if not is_nb:
        lam = torch.exp(loglam)
        nll = lam - Yt * loglam + torch.lgamma(Yt + 1.0)
        d2 = d3 = d4 = lam
    else:
        nll, d2, d3, d4 = _torch_nb_nll_cf(Yt, loglam, r[None, :])
    f = f + torch.sum(nll)

    H = torch.zeros((T * d, T * d), dtype=torch.float64)
    H[:d, :d] = H[:d, :d] + invV0
    ATinvQA = A.T @ invQ @ A
    neg_invQA = -(invQ @ A)
    for t in range(T - 1):
        i0, i1 = t * d, (t + 1) * d
        j0, j1 = (t + 1) * d, (t + 2) * d
        H[i0:i1, i0:i1] = H[i0:i1, i0:i1] + ATinvQA
        H[j0:j1, j0:j1] = H[j0:j1, j0:j1] + invQ
        H[j0:j1, i0:i1] = H[j0:j1, i0:i1] + neg_invQA
        H[i0:i1, j0:j1] = H[i0:i1, j0:j1] + neg_invQA.T
    for t in range(T):
        i0, i1 = t * d, (t + 1) * d
        H[i0:i1, i0:i1] = H[i0:i1, i0:i1] + C.T @ (d2[t][:, None] * C)

    sign, logdet = torch.linalg.slogdet(H)
    assert float(sign.item()) > 0
    F = f + 0.5 * logdet - 0.5 * T * d * LOG2PI
    if order == 2:
        Sig = torch.linalg.inv(H)
        b4 = torch.tensor(0.0, dtype=torch.float64)
        v_parts = []
        for t in range(T):
            St = Sig[t * d:(t + 1) * d, t * d:(t + 1) * d]
            stj = torch.einsum("ij,jk,ik->i", C, St, C)
            b4 = b4 - 0.125 * torch.sum(d4[t] * stj * stj)
            v_parts.append((d3[t] * stj) @ C)
        v = torch.cat(v_parts)
        b31 = 0.125 * (v @ Sig @ v)
        C_blk = torch.zeros((T * M, T * d), dtype=torch.float64)
        for t in range(T):
            C_blk[t * M:(t + 1) * M, t * d:(t + 1) * d] = C
        Umat = C_blk @ Sig @ C_blk.T
        d3f = d3.reshape(-1)
        b32 = (d3f @ (Umat ** 3) @ d3f) / 12.0
        F = F - (b4 + b31 + b32)
    g_z = torch.autograd.grad(f, zt, create_graph=True)[0]
    g_F_x = torch.autograd.grad(F, xt, retain_graph=True)[0]
    g_F_z = torch.autograd.grad(F, zt, retain_graph=True)[0]
    w = torch.linalg.solve(H.detach(), g_F_z.detach().reshape(-1)).reshape(T, d)
    imp = torch.autograd.grad(g_z, xt, grad_outputs=w)[0]
    return (g_F_x - imp).detach().numpy()


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def _central_fd_nd(mod: ModelNDLap2Grad, x: np.ndarray, order: int = 2, h: float = 1.0e-5, reg_cfg: dict[str, Any] | None = None) -> np.ndarray:
    g = np.zeros_like(x)
    for i in range(x.size):
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        ep = mod.eval_obj_grad(xp, order=order, reg_cfg=reg_cfg)["obj_unscaled"]
        em = mod.eval_obj_grad(xm, order=order, reg_cfg=reg_cfg)["obj_unscaled"]
        g[i] = (ep - em) / (2.0 * h)
    return g


# ---------------------------------------------------------------------------
# P3_ORACLE & P3_RUNTIME_BENCH
# ---------------------------------------------------------------------------

def run_p3_oracle(man: dict[str, Any]) -> dict[str, Any]:
    # 1. P3_ORACLE_HIGH_R: exact Phase 2 G7 spots + 50-digit mpmath check
    r2_res = RC.load_json(RC.ROOT / "results/magi_hg/etgi_v2_real2_results.json")
    mp.mp.dps = 50
    high_r_checks = {}
    high_r_ok = True
    for an in R2C.TARGET_PAIR:
        pd = R2C.load_multiwindow_mouse_panel(an, man)
        for arm in ("G0", "G5_T880"):
            T_s = int(R2C.PRIMARY_ARMS[arm]["T_s"])
            Ys = pd["Y_fit_by_T"][T_s][:60]
            w = r2_res["p1_animals"][an]["arms"][arm]["winner"]
            x_cay, _ = convert_real2_pinf_to_cayley(w["params"], 8, "nb")
            mod = ModelNDLap2Grad(Ys, 2, "nb", RC.DT_250MS)
            ev = mod.eval_obj_grad(x_cay, order=2, reg_cfg=None)
            gt = torch_dense_lap2_grad_nd(Ys, 2, x_cay, "nb", RC.DT_250MS, ev["z_mode"], order=2)
            rel_t = _rel_err(ev["grad_raw"], gt)
            # Check worst high-r data-NLL d/dlog_r vs 50-digit mpmath
            rv = ev["params"]["r"]; lrv = np.log(rv)
            j_max = int(np.argmax(rv))
            loglam = math.log(RC.DT_250MS) + ev["z_mode"] @ ev["params"]["C"].T + ev["params"]["b"][None, :]
            s_dlogr = float(_nb_dlogr_data_cf_numba(Ys, loglam, rv, lrv, RC.NB_CF_MAX_Y)[j_max])
            rm = mp.mpf(repr(float(rv[j_max])))
            mp_tot = mp.mpf(0)
            for t in range(Ys.shape[0]):
                yi = int(Ys[t, j_max])
                for m in range(yi):
                    mp_tot -= rm / (rm + m)
                um = mp.exp(mp.mpf(repr(float(loglam[t, j_max])))) / rm
                mp_tot += rm * (mp.log1p(um) - um / (1 + um)) + mp.mpf(yi) / (1 + um)
            mp_err = float(abs(mp.mpf(repr(s_dlogr)) - mp_tot))
            ok_i = bool(rel_t <= RC.ORACLE_TORCH_REL_TOL and mp_err <= RC.ORACLE_MP_ABS_TOL)
            high_r_ok = high_r_ok and ok_i
            high_r_checks[f"{an}:{arm}:T60"] = {
                "max_r": float(rv[j_max]),
                "rel_err_vs_torch": rel_t,
                "data_dlogr_abs_err_vs_mp50d": mp_err,
                "ok": ok_i,
            }

    # 2. P3_ORACLE_ND_GRAD: d in {1,2,4,8} x {poisson, nb}
    nd_checks = {}
    nd_ok = True
    lyap_max = 0.0
    for d in RC.DIMS:
        T_o = 12 if d <= 4 else 8
        M_o = 6 if d <= 4 else 5
        rng = np.random.default_rng(RC.real3_seed("oracle_nd", d))
        Y_o = rng.poisson(1.8, size=(T_o, M_o)).astype(np.float64)
        for fam in ("poisson", "nb"):
            mod = ModelNDLap2Grad(Y_o, d, fam, RC.DT_250MS)
            u = rng.uniform(-0.8, 0.8, size=d)
            n_k = d * (d - 1) // 2
            kv = rng.uniform(-0.5, 0.5, size=n_k)
            C = rng.standard_normal((M_o, d)) * (0.35 / math.sqrt(d))
            b = rng.uniform(-0.3, 0.5, size=M_o)
            parts = [u]
            if n_k > 0:
                parts.append(kv)
            parts.extend([C.reshape(-1), b])
            if fam == "nb":
                parts.append(np.array([math.log(v) for v in np.geomspace(1.2, 5000.0, M_o)]))
            raw = np.concatenate(parts)
            ev = mod.eval_obj_grad(raw, order=2, reg_cfg=None)
            p = ev["params"]
            lyap_err = float(np.max(np.abs(p["A"] @ p["A"].T + p["Q"] - np.eye(d))))
            lyap_max = max(lyap_max, lyap_err)
            gt = torch_dense_lap2_grad_nd(Y_o, d, raw, fam, RC.DT_250MS, ev["z_mode"], order=2)
            rel_t = _rel_err(ev["grad_raw"], gt)
            # Run central FD on full vector for d<=4 and sampled subset for d=8 (still includes u, k, C, b, log_r)
            if d <= 4:
                g_fd = _central_fd_nd(mod, raw, order=2, h=1.0e-5)
                rel_fd = _rel_err(ev["grad_raw"], g_fd)
            else:
                idxs = list(range(0, d)) + [d, d + 10, d + n_k, d + n_k + M_o * d - 1, d + n_k + M_o * d, raw.size - 1]
                g_fd_sub = []
                g_s_sub = []
                for idx in idxs:
                    xp = raw.copy(); xp[idx] += 1.0e-5
                    xm = raw.copy(); xm[idx] -= 1.0e-5
                    g_fd_sub.append((mod.eval_obj_grad(xp, 2)["obj_unscaled"] - mod.eval_obj_grad(xm, 2)["obj_unscaled"]) / 2.0e-5)
                    g_s_sub.append(ev["grad_raw"][idx])
                rel_fd = _rel_err(np.asarray(g_s_sub), np.asarray(g_fd_sub))
            ok_i = bool(rel_t <= RC.ORACLE_TORCH_REL_TOL and rel_fd <= RC.ORACLE_FD_REL_TOL and lyap_err <= RC.ORACLE_LYAP_TOL)
            nd_ok = nd_ok and ok_i
            nd_checks[f"d{d}_{fam}"] = {
                "T": T_o, "M": M_o, "n_params": int(raw.size),
                "rel_err_vs_torch": rel_t, "rel_err_vs_fd": rel_fd,
                "lyap_err": lyap_err, "ok": ok_i,
            }

    # 3. G5 regularizer FD check on d=4 NB
    rng = np.random.default_rng(RC.real3_seed("oracle_reg"))
    Y_r = rng.poisson(1.5, size=(10, 5)).astype(np.float64)
    mod_r = ModelNDLap2Grad(Y_r, 4, "nb", RC.DT_250MS)
    xr = np.concatenate([rng.uniform(-0.7, 0.7, 4), rng.uniform(-0.4, 0.4, 6), rng.standard_normal(20) * 0.3, rng.uniform(-0.2, 0.4, 5), rng.uniform(-0.5, 2.5, 5)])
    ev_r0 = mod_r.eval_obj_grad(xr, 2, reg_cfg=None)
    ev_rg = mod_r.eval_obj_grad(xr, 2, reg_cfg=RC.REG_G5_BASE)
    g_pen = ev_rg["grad_raw"] - ev_r0["grad_raw"]
    g_pen_fd = np.zeros_like(xr)
    for i in range(xr.size):
        xp = xr.copy(); xp[i] += 1.0e-6
        xm = xr.copy(); xm[i] -= 1.0e-6
        pp, _ = RC.penalty_and_grad_nd(mod_r.decode(xp), mod_r.blocks, xr.size, RC.REG_G5_BASE)
        pm, _ = RC.penalty_and_grad_nd(mod_r.decode(xm), mod_r.blocks, xr.size, RC.REG_G5_BASE)
        g_pen_fd[i] = (pp - pm) / 2.0e-6
    reg_fd_err = _rel_err(g_pen, g_pen_fd)
    reg_ok = bool(reg_fd_err <= RC.ORACLE_REG_FD_TOL)

    # 4. d=4 = 2 (+) 2 block-diagonal degeneracy check vs sum of two independent d=2 models
    rng = np.random.default_rng(RC.real3_seed("oracle_degen"))
    Y_dg = rng.poisson(1.5, size=(15, 6)).astype(np.float64)
    Y_a, Y_b = Y_dg[:, :3], Y_dg[:, 3:]
    ma = ModelNDLap2Grad(Y_a, 2, "nb", RC.DT_250MS)
    mb = ModelNDLap2Grad(Y_b, 2, "nb", RC.DT_250MS)
    xa = np.array([0.4, -0.3, 0.25, 0.3, -0.1, 0.2, 0.25, -0.2, 0.15, 0.1, -0.2, 0.3, 1.0, 2.0, 0.5])
    xb = np.array([0.5, 0.2, -0.35, -0.25, 0.2, 0.1, -0.3, 0.3, 0.1, 0.2, 0.0, -0.1, 1.5, 0.8, 3.0])
    ea = ma.eval_obj_grad(xa, 2); eb = mb.eval_obj_grad(xb, 2)
    pa = ea["params"]; pb = eb["params"]
    m4 = ModelNDLap2Grad(Y_dg, 4, "nb", RC.DT_250MS)
    u4 = np.concatenate([pa["u"], pb["u"]])
    R4 = np.zeros((4, 4)); R4[:2, :2] = pa["R"]; R4[2:, 2:] = pb["R"]
    k4 = k_from_R_cayley(R4)
    C4 = np.zeros((6, 4)); C4[:3, :2] = pa["C"]; C4[3:, 2:] = pb["C"]
    b4 = np.concatenate([pa["b"], pb["b"]])
    lr4 = np.log(np.concatenate([pa["r"], pb["r"]]))
    x4 = np.concatenate([u4, k4, C4.reshape(-1), b4, lr4])
    e4 = m4.eval_obj_grad(x4, 2)
    degen_ll_diff = abs(e4["ll"] - (ea["ll"] + eb["ll"]))
    degen_c2_diff = abs(e4["c2"] - (ea["c2"] + eb["c2"]))
    degen_ok = bool(degen_ll_diff <= RC.ORACLE_DEGEN_TOL and degen_c2_diff <= RC.ORACLE_DEGEN_TOL)

    all_ok = bool(high_r_ok and nd_ok and reg_ok and degen_ok)
    return {
        "all_ok": all_ok,
        "high_r_ok": high_r_ok,
        "high_r_checks": high_r_checks,
        "nd_ok": nd_ok,
        "nd_checks": nd_checks,
        "lyap_max_err": lyap_max,
        "reg_g5_fd_err": reg_fd_err,
        "reg_ok": reg_ok,
        "degen_4_vs_2p2_ll_diff": degen_ll_diff,
        "degen_4_vs_2p2_c2_diff": degen_c2_diff,
        "degen_ok": degen_ok,
    }


def run_p3_runtime_bench() -> dict[str, Any]:
    by_T = []
    for d in RC.DIMS:
        for T in (100, 440, 1760):
            rng = np.random.default_rng(RC.real3_seed("bench", d, T, 8))
            Y = rng.poisson(1.8, size=(T, 8)).astype(np.float64)
            mod = ModelNDLap2Grad(Y, d, "nb", RC.DT_250MS)
            x0 = make_nd_multistarts(Y, d, "nb", RC.DT_250MS, ("bench", d, T), n_starts=1)[0]
            # Warmup Numba
            mod.eval_obj_grad(x0, 2)
            reps = 5 if d <= 4 else 3
            t0 = time.perf_counter()
            for _ in range(reps):
                mod.eval_obj_grad(x0, 2)
            ms = (time.perf_counter() - t0) * 1000.0 / float(reps)
            by_T.append({"d": d, "T": T, "M": 8, "n_params": int(x0.size), "structured_ms": float(ms)})
    by_M = []
    for d in (4, 8):
        for M in (8, 16):
            rng = np.random.default_rng(RC.real3_seed("benchM", d, 440, M))
            Y = rng.poisson(1.8, size=(440, M)).astype(np.float64)
            mod = ModelNDLap2Grad(Y, d, "nb", RC.DT_250MS)
            x0 = make_nd_multistarts(Y, d, "nb", RC.DT_250MS, ("benchM", d, M), n_starts=1)[0]
            mod.eval_obj_grad(x0, 2)
            t0 = time.perf_counter()
            for _ in range(3):
                mod.eval_obj_grad(x0, 2)
            ms = (time.perf_counter() - t0) * 1000.0 / 3.0
            by_M.append({"d": d, "T": 440, "M": M, "n_params": int(x0.size), "structured_ms": float(ms)})
    return {"by_T": by_T, "by_M": by_M}

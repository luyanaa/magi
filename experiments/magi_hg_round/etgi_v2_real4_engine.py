"""Stabilized NB + right-anchored cosine drift O(T d^4) Laplace-2 gradient engine (etgi_v2_real4).

Upgrades over Phase 3 (zero edits to Phase 3 files):
  1. User's boxed zero-cancellation NB d(-log p)/d(log r) gradient:
       sum_{m=0}^{y-1} m/(r+m) - y*p + r*h(u),   h(u) = log(1+u) - u/(1+u),
     with 7-term Taylor series for u < 1e-3 and overflow-safe branch for diff >= 30.
  2. Poisson-referenced stabilized NB log-PMF for u < 1e-3 (eliminates line-search
     roundoff noise near the Poisson boundary r in [1e3, 1e6]).
  3. Optional right-anchored orthonormal cosine slow-drift basis Psi (T, K) with
     exact Psi[-1, :] == 0, physical Brownian-diffusivity H^1 penalty, and exact
     G_beta = G_b_t.T @ Psi reverse-mode gradient (zero extra block-tridiagonal cost).
  4. P4_ORACLE_NB_STAB verifying 50-digit mpmath (including true relative error wrt
     |g_mp|), Phase 2 high-r endpoints, and a K=4 drift model against dense PyTorch AD & FD.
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

from experiments.magi_hg_round import etgi_v2_real2_common as R2C
from experiments.magi_hg_round import etgi_v2_real3_engine as E3
from experiments.magi_hg_round import etgi_v2_real4_common as C4

LOG2PI = math.log(2.0 * math.pi)
LOG_1E_M3 = math.log(1.0e-3)  # -6.907755278982137

# Reuse verified general-d Numba helpers from Phase 3 without altering historical code
_expit_s = E3._expit_s
_inv_lower_d = E3._inv_lower_d
_chol_vjp_d = E3._chol_vjp_d
_block_chol_nd = E3._block_chol_nd
_block_solve_nd = E3._block_solve_nd
_block_takahashi_nd = E3._block_takahashi_nd
_apply3_nd = E3._apply3_nd
_apply3_nd_vjp = E3._apply3_nd_vjp
_obs_derivs_5_cf = E3._obs_derivs_5_cf
d2_from_cf = E3.d2_from_cf
cayley_R_from_k = E3.cayley_R_from_k
k_from_R_cayley = E3.k_from_R_cayley
convert_real2_pinf_to_cayley = E3.convert_real2_pinf_to_cayley
_proj_grad_inf = E3._proj_grad_inf
_rel_err = E3._rel_err


# ---------------------------------------------------------------------------
# Boxed zero-cancellation NB gradient & Poisson-referenced stabilized NB NLL
# ---------------------------------------------------------------------------

@njit(cache=True)
def _log1p_minus_u(u: float) -> float:
    """Cancellation-free log(1+u) - u for u >= 0 (12-term Horner Taylor for u < 0.05)."""
    if u < 0.05:
        acc = 0.0
        for j in range(11, -1, -1):
            sign = -1.0 if (j % 2 == 0) else 1.0
            acc = acc * u + sign / float(j + 2)
        return u * u * acc
    return math.log1p(u) - u


@njit(cache=True)
def _log1p_minus_u_over_1pu(u: float) -> float:
    """Cancellation-free h(u) = log(1+u) - u/(1+u) for u >= 0 (12-term Horner Taylor for u < 0.05)."""
    if u < 0.05:
        acc = 0.0
        for j in range(11, -1, -1):
            sign = 1.0 if (j % 2 == 0) else -1.0
            acc = acc * u + sign * float(j + 1) / float(j + 2)
        return u * u * acc
    return math.log1p(u) - u / (1.0 + u)


@njit(cache=True)
def _nb_nll_elem_stab(yv: float, loglam: float, rj: float, log_rj: float, y_lf: float, max_y_sum: int) -> float:
    """Poisson-referenced stabilized -log p_NB(y | exp(loglam), r)."""
    diff = loglam - log_rj
    yi = int(yv)
    if diff < -6.907755278982137:
        u = math.exp(diff)
        lam = math.exp(loglam)
        pois = y_lf + lam
        if yi > 0:
            pois -= yv * loglam
        if yi <= max_y_sum:
            sl = 0.0
            for m in range(yi):
                sl += math.log1p(float(m) / rj)
        else:
            sl = math.lgamma(rj + yv) - math.lgamma(rj) - yv * log_rj
        return pois - sl + yv * math.log1p(u) + rj * _log1p_minus_u(u)
    if diff >= 0.0:
        lq = -diff - math.log1p(math.exp(-diff))
        lp = -math.log1p(math.exp(-diff))
    else:
        lq = -math.log1p(math.exp(diff))
        lp = diff + lq
    if yi <= max_y_sum:
        acc = 0.0
        for m in range(yi):
            acc += math.log(rj + float(m))
        yc = y_lf - acc
    else:
        yc = y_lf + math.lgamma(rj) - math.lgamma(rj + yv)
    res = yc - rj * lq
    if yi > 0:
        res -= yv * lp
    return res


@njit(cache=True)
def _nb_dlogr_data_boxed_numba(y: np.ndarray, loglam: np.ndarray, r: np.ndarray, log_r: np.ndarray, max_y_sum: int) -> np.ndarray:
    """Boxed zero-cancellation d(-log p(y|z,r))/d(log r_j) summed over t."""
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
            p = _expit_s(diff)
            if yi <= max_y_sum:
                sum_m = 0.0
                for m in range(yi):
                    sum_m += float(m) / (rj + float(m))
            else:
                inv_r = 1.0 / rj
                inv_yr = 1.0 / (rj + yv)
                sum_m = rj * (math.log(rj) - 0.5 * inv_r - math.log(rj + yv) + 0.5 * inv_yr) + yv
            if diff < 30.0:
                u = math.exp(diff)
                h_u = _log1p_minus_u_over_1pu(u)
            else:
                h_u = diff + math.log1p(math.exp(-diff)) - p
            acc += sum_m - yv * p + rj * h_u
        out[j] = acc
    return out


# ---------------------------------------------------------------------------
# General-d drift-capable Numba mode solver & exact O(T d^4) Laplace-2 VJP
# ---------------------------------------------------------------------------

@njit(cache=True)
def _eval_fgH_nd_bm(z, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat, logdt, eta_cap, is_nb, r, log_r, max_y_sum):
    T = z.shape[0]; d = z.shape[1]; M = C.shape[0]
    f = 0.5 * (d * LOG2PI + logV0)
    g = np.zeros((T, d), dtype=np.float64)
    Hdiag = np.zeros((T, d, d), dtype=np.float64)
    Hoff = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)

    ir0 = invV0 @ z[0]
    f += 0.5 * float(z[0] @ ir0)
    g[0] += ir0
    Hdiag[0] += invV0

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

    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = b_mat[t, j]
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
                f += lam + y_lf[t, j]
                if int(yv) > 0:
                    f -= yv * loglam
                d1 = lam - yv
                d2 = lam
            else:
                rj = r[j]; lrj = log_r[j]
                f += _nb_nll_elem_stab(yv, loglam, rj, lrj, y_lf[t, j], max_y_sum)
                p = _expit_s(loglam - lrj)
                q = 1.0 - p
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
def _eval_f_only_nd_bm(z, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat, logdt, eta_cap, is_nb, r, log_r, max_y_sum):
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
            eta = b_mat[t, j]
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
                f += lam + y_lf[t, j]
                if int(yv) > 0:
                    f -= yv * loglam
            else:
                f += _nb_nll_elem_stab(yv, loglam, r[j], log_r[j], y_lf[t, j], max_y_sum)
    return math.isfinite(f), f


@njit(cache=True)
def _solve_mode_nd_bm(
    z_init, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat,
    logdt, eta_cap, is_nb, r, log_r, max_y_sum,
    max_iter, nd_tol, step_tol, sg_tol, armijo_c1, max_bt,
):
    T = z_init.shape[0]; d = z_init.shape[1]
    z = z_init.copy()
    Ld_best = np.zeros((T, d, d), dtype=np.float64)
    Ls_best = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    ok, f, g, Hd, Ho = _eval_fgH_nd_bm(z, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat, logdt, eta_cap, is_nb, r, log_r, max_y_sum)
    if not ok:
        z = np.zeros((T, d), dtype=np.float64)
        ok, f, g, Hd, Ho = _eval_fgH_nd_bm(z, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat, logdt, eta_cap, is_nb, r, log_r, max_y_sum)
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
            ok_c, fc = _eval_f_only_nd_bm(cand, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat, logdt, eta_cap, is_nb, r, log_r, max_y_sum)
            if ok_c and fc <= f + armijo_c1 * alpha * gTp + 1.0e-13 * max(1.0, abs(f)):
                z_new = cand; f_new = fc; accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return False, 4, it, z, f, nd_err, step_inf, sc_grad, True, Ld_best, Ls_best
        z = z_new; f = f_new
        ok, f, g, Hd, Ho = _eval_fgH_nd_bm(z, y, y_lf, A, invQ, logQ, invV0, logV0, C, b_mat, logdt, eta_cap, is_nb, r, log_r, max_y_sum)
        if not ok:
            return False, 5, it, z, f, nd_err, step_inf, sc_grad, False, Ld_best, Ls_best
    spd, Ld, Ls = _block_chol_nd(Hd, Ho)
    if spd:
        Ld_best = Ld; Ls_best = Ls
    return False, 6, max_iter, z, f, nd_err, step_inf, sc_grad, spd, Ld_best, Ls_best


@njit(cache=True)
def _traj_lap2_grad_nd_bm(z, y, A, invQ, invV0, C, b_mat, logdt, is_nb, r, log_r, Ld, Ls, S):
    """Exact O(T d^4) forward c2 = b4 + b31 + b32 and reverse-mode gradient wrt (A,Q,C,b_mat,log_r,z)."""
    T = z.shape[0]; d = z.shape[1]; M = C.shape[0]
    b4 = 0.0
    v = np.zeros((T, d), dtype=np.float64)
    T3 = np.zeros((T, d, d, d), dtype=np.float64)
    for t in range(T):
        zt = z[t]; St = S[t]
        for j in range(M):
            eta = b_mat[t, j]
            for k in range(d):
                eta += C[j, k] * zt[k]
            ok, _, _, d3, d4, _, _, _, _, _ = _obs_derivs_5_cf(y[t, j], logdt + eta, is_nb, r[j], log_r[j])
            if not ok:
                return False, 0.0, 0.0, 0.0, 0.0, np.zeros((d, d)), np.zeros((d, d)), np.zeros((M, d)), np.zeros((T, M)), np.zeros(M), np.zeros((T, d))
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
        return False, 0.0, 0.0, 0.0, 0.0, np.zeros((d, d)), np.zeros((d, d)), np.zeros((M, d)), np.zeros((T, M)), np.zeros(M), np.zeros((T, d))

    bS = np.zeros((T, d, d), dtype=np.float64)
    bv = np.zeros((T, d), dtype=np.float64)
    bT3 = np.zeros((T, d, d, d), dtype=np.float64)
    bLd = np.zeros((T, d, d), dtype=np.float64)
    bLs = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)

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

    dc2_dC = np.zeros((M, d), dtype=np.float64)
    dc2_db_t = np.zeros((T, M), dtype=np.float64)
    dc2_dlogr = np.zeros(M, dtype=np.float64)
    vz = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        zt = z[t]; St = S[t]; bvt = bv[t]; bt3 = bT3[t]
        for j in range(M):
            cj = C[j]
            eta = b_mat[t, j]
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
            dc2_db_t[t, j] += w_eta
            for p in range(d):
                vz[t, p] += cj[p] * w_eta
                dc2_dC[j, p] += zt[p] * w_eta + bstj * 2.0 * Sc[p] + bvt[p] * d3 * stj + d3 * gp3[p]
            if is_nb:
                dc2_dlogr[j] += -0.125 * stj * stj * d4_dr + bvc * stj * d3_dr + p3 * d3_dr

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
            eta = b_mat[t, j]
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
            dc2_db_t[t, j] += qd3
            for p in range(d):
                vz[t, p] += cj[p] * qd3
                dc2_dC[j, p] += zt[p] * qd3 + 2.0 * d2_from_cf(y[t, j], logdt + eta, is_nb, r[j], log_r[j]) * bHc[p]
            if is_nb:
                dc2_dlogr[j] += quad * d2_dr
    return True, c2, b4, b31, b32, dc2_dA, dc2_dQ, dc2_dC, dc2_db_t, dc2_dlogr, vz


# ---------------------------------------------------------------------------
# General-d Cayley P_inf = I_d + optional right-anchored drift model wrapper
# ---------------------------------------------------------------------------

def build_layout_nd_cayley_drift(d: int, M: int, family: str, K: int = 0):
    n_k = d * (d - 1) // 2
    blocks = [("u", 0, d)]
    bnds = [C4.ALPHA_BOUNDS] * d
    pos = d
    if n_k > 0:
        blocks.append(("k", pos, pos + n_k))
        bnds.extend([C4.K_BOUNDS] * n_k)
        pos += n_k
    blocks.append(("C", pos, pos + M * d))
    bnds.extend([C4.C_FREE_BOUNDS] * (M * d))
    pos += M * d
    blocks.append(("b", pos, pos + M))
    bnds.extend([C4.B_BOUNDS] * M)
    pos += M
    if K > 0:
        blocks.append(("beta", pos, pos + M * K))
        bnds.extend([C4.BETA_BOUNDS] * (M * K))
        pos += M * K
    if family == "nb":
        blocks.append(("log_r", pos, pos + M))
        bnds.extend([C4.LOG_R_BOUNDS] * M)
        pos += M
    return blocks, np.asarray(bnds, dtype=np.float64)


class ModelNDLap2Grad:
    def __init__(
        self,
        Y: np.ndarray,
        d: int,
        family: str,
        dt: float,
        Psi: np.ndarray | None = None,
        w_phys: np.ndarray | None = None,
    ):
        self.Y = np.ascontiguousarray(Y, dtype=np.float64)
        self.T, self.M = self.Y.shape
        self.d = int(d)
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        if Psi is not None:
            self.Psi = np.ascontiguousarray(Psi, dtype=np.float64)
            if self.Psi.shape[0] != self.T:
                raise ValueError(f"Psi rows {self.Psi.shape[0]} != T {self.T}")
            self.K = int(self.Psi.shape[1])
            self.w_phys = np.ascontiguousarray(w_phys, dtype=np.float64) if w_phys is not None else np.ones(self.K, dtype=np.float64)
        else:
            self.Psi = None
            self.K = 0
            self.w_phys = None
        self.blocks, self.bounds = build_layout_nd_cayley_drift(self.d, self.M, self.family, self.K)
        self.iu = np.triu_indices(self.d, 1) if self.d > 1 else None
        self._warm_z: np.ndarray | None = None

    def decode(self, raw: np.ndarray) -> dict[str, Any]:
        x = np.asarray(raw, dtype=np.float64)
        d = self.d
        u = x[:d].copy()
        s = C4.RHO_MAX * np.tanh(u)
        k_vec = np.zeros(0, dtype=np.float64)
        C = b = beta = r = None
        for name, st, en in self.blocks:
            if name == "k":
                k_vec = x[st:en].copy()
            elif name == "C":
                C = x[st:en].reshape(self.M, d).copy()
            elif name == "b":
                b = x[st:en].copy()
            elif name == "beta":
                beta = x[st:en].reshape(self.M, self.K).copy()
            elif name == "log_r":
                r = np.exp(x[st:en])
        R, W = cayley_R_from_k(d, k_vec)
        A = s[:, None] * R
        q_diag = 1.0 - s * s
        Q = np.diag(q_diag)
        V0 = np.eye(d, dtype=np.float64)
        return {
            "family": self.family, "d": d, "K": self.K, "u": u, "s": s, "k": k_vec,
            "R": R, "W": W, "A": A, "Q": Q, "q_diag": q_diag, "V0": V0,
            "C": C, "b": b, "beta": beta, "r": r,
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
        T = self.T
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
        if self.K > 0 and p["beta"] is not None:
            b_mat = np.ascontiguousarray(b[None, :] + self.Psi @ p["beta"].T, dtype=np.float64)
        else:
            b_mat = np.ascontiguousarray(np.broadcast_to(b[None, :], (T, self.M)), dtype=np.float64)
        if not self.is_nb:
            rv = np.ones(self.M, dtype=np.float64)
            lrv = np.zeros(self.M, dtype=np.float64)
        else:
            rv = np.ascontiguousarray(p["r"], dtype=np.float64)
            lrv = np.log(rv)

        zi = np.ascontiguousarray(self._warm_z) if (warm and self._warm_z is not None) else np.zeros((T, d), dtype=np.float64)
        ok, rc, nit, zn, fn, nde, sti, scg, spd, Ld, Ls = _solve_mode_nd_bm(
            zi, self.Y, self.y_lf, A, invQ, logQ, invV0, logV0, C, b_mat,
            self.logdt, C4.ETA_EXP_CAP, self.is_nb, rv, lrv, C4.NB_CF_MAX_Y,
            C4.MODE_MAX_ITER, C4.MODE_NEWTON_DEC_ERR_TOL, C4.MODE_STEP_INF_TOL,
            C4.MODE_SCALED_GRAD_INF_TOL, C4.MODE_ARMIJO_C1, C4.MODE_MAX_BACKTRACKS,
        )
        if not ok or not spd:
            raise RuntimeError(f"nd mode cert failed d={d} K={self.K} rc={rc} spd={spd} nit={nit} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
        if warm:
            self._warm_z = zn.copy()

        ld = 2.0 * float(np.sum(np.log(np.diagonal(Ld, axis1=1, axis2=2))))
        ll_lap1 = -(float(fn) + 0.5 * ld - 0.5 * float(T * d) * LOG2PI)

        S, Roff = _block_takahashi_nd(Ld, Ls)
        G_A = np.zeros((d, d), dtype=np.float64)
        G_Q = np.zeros((d, d), dtype=np.float64)
        G_C = np.zeros((self.M, d), dtype=np.float64)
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

        loglam = self.logdt + zn @ C.T + b_mat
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
            G_logr += _nb_dlogr_data_boxed_numba(self.Y, loglam, rv, lrv, C4.NB_CF_MAX_Y)

        G_b_t = d1 + 0.5 * (Adiag * d3)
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
            ok2, c2, b4, b31, b32, dc2_dA, dc2_dQ, dc2_dC, dc2_db_t, dc2_dlogr, vz = _traj_lap2_grad_nd_bm(
                zn, self.Y, A, invQ, invV0, C, b_mat, self.logdt, self.is_nb, rv, lrv, Ld, Ls, S
            )
            if not ok2:
                raise RuntimeError("nd lap2 grad failed")
            G_A -= dc2_dA
            G_Q -= dc2_dQ
            G_C -= dc2_dC
            G_b_t = G_b_t - dc2_db_t
            G_logr -= dc2_dlogr
            rhs_z = rhs_z - vz

        w = _block_solve_nd(Ld, Ls, rhs_z)
        if T > 1:
            Res = zn[1:] - zn[:-1] @ A.T
            Vw = w[1:] - w[:-1] @ A.T
            G_A += invQ @ (Vw.T @ zn[:-1] + Res.T @ w[:-1])
            G_Q += 0.5 * (invQ @ (Vw.T @ Res + Res.T @ Vw) @ invQ)
        wC = w @ C.T
        G_b_t = G_b_t - wC * d2
        G_C -= d1.T @ w + (wC * d2).T @ zn
        if self.is_nb:
            p_nb = expit(loglam - lrv[None, :])
            q_nb = 1.0 - p_nb
            d1_dr = p_nb * (rv[None, :] * p_nb - self.Y * q_nb)
            G_logr -= np.sum(wC * d1_dr, axis=0)

        G_b = np.sum(G_b_t, axis=0)
        G_beta = (G_b_t.T @ self.Psi) if self.K > 0 else None

        s = p["s"]; u = p["u"]; R = p["R"]; W = p["W"]
        G_s = np.sum(G_A * R, axis=1) - 2.0 * s * np.diag(G_Q)
        G_u = G_s * C4.RHO_MAX * (1.0 - np.tanh(u) ** 2)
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
            elif name == "beta":
                grad_raw[st:en] = G_beta.reshape(-1)
            elif name == "log_r":
                grad_raw[st:en] = G_logr

        ll_use = float(ll_lap1 + c2) if order == 2 else float(ll_lap1)
        pen, pen_g = C4.penalty_and_grad_nd_drift(p, self.blocks, raw.size, reg_cfg, self.w_phys)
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
# Multistart init (drift-aware ridge start 0 + zero-drift start 1) & fitter
# ---------------------------------------------------------------------------

def make_nd_multistarts(
    Y: np.ndarray,
    d: int,
    family: str,
    dt: float,
    seed_key: tuple[Any, ...],
    n_starts: int = 2,
    Psi: np.ndarray | None = None,
    w_phys: np.ndarray | None = None,
) -> list[np.ndarray]:
    T, M = Y.shape
    K = 0 if Psi is None else int(Psi.shape[1])
    _, bnds = build_layout_nd_cayley_drift(d, M, family, K)
    rng = np.random.default_rng(C4.real4_seed("init", d, K, family, *seed_key))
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
    Z_est = Xc @ Vt[:k_use].T / np.maximum(S_sv[:k_use] / math.sqrt(float(T)), 0.2)[None, :]
    s0 = np.full(d, 0.55, dtype=np.float64)
    for k in range(k_use):
        zk = Z_est[:, k]
        den = float(np.dot(zk[:-1], zk[:-1]))
        if den > 1.0e-9:
            rho_k = float(np.dot(zk[1:], zk[:-1]) / den)
            s0[k] = float(np.clip(abs(rho_k), 0.2, 0.88))

    if K > 0:
        tail_n = min(440, T)
        mu_anchor = np.maximum(np.mean(Y[-tail_n:], axis=0), 0.05)
        b0 = np.clip(np.log(mu_anchor / dt) - 0.5 * np.sum(C0 * C0, axis=1), C4.B_BOUNDS[0] + 0.5, C4.B_BOUNDS[1] - 0.5)
        wp = np.asarray(w_phys, dtype=np.float64) if w_phys is not None else np.ones(K, dtype=np.float64)
        log_y_t = np.log(np.maximum(Y, 0.0) + 0.25) - math.log(dt) - 0.5 * np.sum(C0 * C0, axis=1)[None, :]
        target = log_y_t - b0[None, :]
        G_mat = Psi.T @ Psi + (2.0 * C4.LAM_BETA_PHYS) * np.diag(wp)
        beta0 = np.linalg.solve(G_mat, Psi.T @ target).T  # (M, K)
        beta0 = np.clip(beta0, C4.BETA_BOUNDS[0] + 0.5, C4.BETA_BOUNDS[1] - 0.5)
    else:
        b0 = np.clip(np.log(mu / dt) - 0.5 * np.sum(C0 * C0, axis=1), C4.B_BOUNDS[0] + 0.5, C4.B_BOUNDS[1] - 0.5)
        beta0 = None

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
            beta_i = beta0.copy() if beta0 is not None else None
            lr_i = lr0.copy()
        else:
            s_i = np.clip(s0 * 0.6 + rng.uniform(-0.15, 0.15, size=d), 0.15, 0.85)
            k_i = rng.uniform(-0.25, 0.25, size=n_k)
            C_i = C0 * 0.5 + rng.standard_normal((M, d)) * 0.15
            b_i = b0.copy()
            beta_i = np.zeros((M, K), dtype=np.float64) if K > 0 else None
            lr_i = lr0 + rng.uniform(-0.35, 0.35, size=M)
        u_i = np.arctanh(np.clip(s_i / C4.RHO_MAX, -0.99, 0.99))
        parts = [u_i]
        if n_k > 0:
            parts.append(k_i)
        parts.extend([C_i.reshape(-1), b_i])
        if K > 0 and beta_i is not None:
            parts.append(beta_i.reshape(-1))
        if family == "nb":
            parts.append(lr_i)
        raw = np.clip(np.concatenate(parts), bnds[:, 0], bnds[:, 1])
        out.append(raw)
    return out


def fit_nd_exact_grad(
    Y: np.ndarray,
    d: int,
    family: str,
    dt: float,
    order: int,
    x0: np.ndarray,
    reg_cfg: dict[str, Any] | None = None,
    Psi: np.ndarray | None = None,
    w_phys: np.ndarray | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = ModelNDLap2Grad(Y, d, family, dt, Psi=Psi, w_phys=w_phys)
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
        options={"maxiter": C4.OPT_MAXITER, "maxcor": C4.OPT_MAXCOR, "ftol": C4.OPT_FTOL, "gtol": C4.OPT_GTOL},
    )
    rt = time.perf_counter() - t0
    xf = np.clip(np.asarray(res.x, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    try:
        evf = mod.eval_obj_grad(xf, order=order, warm=False, reg_cfg=reg_cfg)
        cert_ok = bool(evf["mode_cert"]["ok"] and evf["mode_cert"]["spd"])
        ll = float(evf["ll"])
        anom = bool(ll > C4.POSITIVE_COUNT_LL_TOL)
        p = evf["params"]
        C = np.asarray(p["C"], dtype=np.float64)
        eigvals = np.maximum(np.linalg.eigvalsh(C.T @ C), 0.0)
        tr = float(np.sum(eigvals))
        tr2 = float(np.sum(eigvals * eigvals))
        eff_rank = float((tr * tr) / tr2) if tr2 > 1.0e-30 else 0.0
        pg = _proj_grad_inf(xf, evf["grad_raw"] / scale, mod.bounds)
        svs = sorted([abs(float(v)) for v in p["s"]], reverse=True)
        if mod.K > 0 and p["beta"] is not None:
            beta = np.asarray(p["beta"], dtype=np.float64)
            delta = mod.Psi @ beta.T
            drift_diag = {
                "K": int(mod.K),
                "drift_amp_max": float(np.max(np.abs(delta))),
                "drift_amp_rms": float(np.sqrt(np.mean(delta * delta))),
                "drift_end_minus_start_max": float(np.max(np.abs(delta[-1] - delta[0]))),
                "drift_end_abs_max": float(np.max(np.abs(delta[-1]))),
                "beta_l2_norm": float(np.linalg.norm(beta)),
                "n_beta_at_bound": int(np.sum((beta <= C4.BETA_BOUNDS[0] + 1.0e-6) | (beta >= C4.BETA_BOUNDS[1] - 1.0e-6))),
            }
        else:
            drift_diag = None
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
            "drift_diag": drift_diag,
            "mode_cert": evf["mode_cert"],
            "runtime_seconds": float(rt),
            "raw_final": [float(v) for v in xf],
            "params": {
                "d": int(d),
                "K": int(mod.K),
                "family": family,
                "A": p["A"].tolist(),
                "Q": p["Q"].tolist(),
                "V0": p["V0"].tolist(),
                "C": p["C"].tolist(),
                "b": p["b"].tolist(),
                "beta": (p["beta"].tolist() if p["beta"] is not None else None),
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
# Independent matching dense PyTorch float64 autograd verifier (with drift)
# ---------------------------------------------------------------------------

def _torch_nb_nll_stab(Yt: torch.Tensor, loglam: torch.Tensor, r_row: torch.Tensor, max_y_sum: int = C4.NB_CF_MAX_Y):
    log_r = torch.log(r_row)
    diff = loglam - log_r
    y_max = int(torch.max(Yt).item())
    y_lf = torch.lgamma(Yt + 1.0)
    y_pos = Yt > 0

    if y_max <= max_y_sum and y_max > 0:
        m = torch.arange(y_max, dtype=torch.float64)[None, None, :]
        mask = (m < Yt[:, :, None]).to(torch.float64)
        sum_l1p = torch.sum(mask * torch.log1p(m / r_row[:, :, None]), dim=2)
        log_rf = torch.sum(mask * torch.log(r_row[:, :, None] + m), dim=2)
        yc = y_lf - log_rf
    elif y_max == 0:
        sum_l1p = torch.zeros_like(Yt)
        yc = torch.zeros_like(Yt)
    else:
        sum_l1p = torch.lgamma(r_row + Yt) - torch.lgamma(r_row) - Yt * log_r
        yc = y_lf + torch.lgamma(r_row) - torch.lgamma(r_row + Yt)

    # Branch 1 (Poisson-referenced small-u): clamp unused diff <= -1.0 to avoid backward overflow
    diff_s = torch.clamp(diff, max=-1.0)
    loglam_s = diff_s + log_r
    u_s = torch.exp(diff_s)
    lam_s = torch.exp(torch.clamp(loglam_s, max=50.0))
    u2 = u_s * u_s
    log1p_u_m_u = u2 * (
        -0.5
        + u_s / 3.0
        - 0.25 * u2
        + 0.2 * u2 * u_s
        - (1.0 / 6.0) * u2 * u2
        + (1.0 / 7.0) * u2 * u2 * u_s
        - 0.125 * u2 * u2 * u2
    )
    pois = y_lf + lam_s - torch.where(y_pos, Yt * loglam_s, torch.zeros_like(Yt))
    nll_small = pois - sum_l1p + Yt * torch.log1p(u_s) + r_row * log1p_u_m_u

    # Branch 2 (general finite-sum log-domain)
    log_q = -torch.logaddexp(torch.zeros_like(diff), diff)
    log_p = diff + log_q
    nll_gen = yc - r_row * log_q - torch.where(y_pos, Yt * log_p, torch.zeros_like(Yt))

    nll = torch.where(diff < LOG_1E_M3, nll_small, nll_gen)
    p = torch.sigmoid(diff)
    q = 1.0 - p
    yr = Yt + r_row
    pq = p * q
    d2 = yr * pq
    d3 = d2 * (1.0 - 2.0 * p)
    d4 = d2 * (1.0 - 6.0 * pq)
    return nll, d2, d3, d4


def torch_dense_lap2_grad_nd(
    Y: np.ndarray,
    d: int,
    raw: np.ndarray,
    family: str,
    dt: float,
    z_mode: np.ndarray,
    order: int = 2,
    Psi: np.ndarray | None = None,
) -> np.ndarray:
    T, M = Y.shape
    K = 0 if Psi is None else int(Psi.shape[1])
    is_nb = family == "nb"
    logdt = math.log(dt)
    Yt = torch.tensor(Y, dtype=torch.float64)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    zt = torch.tensor(z_mode, dtype=torch.float64, requires_grad=True)

    s = C4.RHO_MAX * torch.tanh(xt[:d])
    pos = d
    n_k = d * (d - 1) // 2
    if n_k > 0:
        kv = xt[pos:pos + n_k]
        pos += n_k
        Km = torch.zeros((d, d), dtype=torch.float64)
        iu = np.triu_indices(d, 1)
        Km[iu[0], iu[1]] = kv
        Km = Km - Km.T
        R = 2.0 * torch.linalg.inv(torch.eye(d, dtype=torch.float64) + Km) - torch.eye(d, dtype=torch.float64)
    else:
        R = torch.ones((1, 1), dtype=torch.float64)
    C = xt[pos:pos + M * d].reshape(M, d); pos += M * d
    b = xt[pos:pos + M]; pos += M
    if K > 0:
        beta = xt[pos:pos + M * K].reshape(M, K); pos += M * K
        Pt = torch.tensor(Psi, dtype=torch.float64)
        b_mat = b[None, :] + Pt @ beta.T
    else:
        b_mat = b[None, :].expand(T, M)
    r = torch.exp(xt[pos:pos + M]) if is_nb else None

    A = s[:, None] * R
    q_diag = 1.0 - s * s
    invQ = torch.diag(1.0 / q_diag)
    logQ = torch.sum(torch.log(q_diag))
    invV0 = torch.eye(d, dtype=torch.float64)

    f = 0.5 * (d * LOG2PI + torch.sum(zt[0] * zt[0]))
    if T > 1:
        Res = zt[1:] - zt[:-1] @ A.T
        f = f + 0.5 * (T - 1) * (d * LOG2PI + logQ) + 0.5 * torch.sum((Res @ invQ) * Res)
    loglam = logdt + zt @ C.T + b_mat
    if not is_nb:
        lam = torch.exp(loglam)
        nll = lam - torch.where(Yt > 0, Yt * loglam, torch.zeros_like(Yt)) + torch.lgamma(Yt + 1.0)
        d2 = d3 = d4 = lam
    else:
        nll, d2, d3, d4 = _torch_nb_nll_stab(Yt, loglam, r[None, :])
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
# P4_ORACLE_NB_STAB (50-digit mpmath + Phase 2 high-r + K=4 drift AD/FD)
# ---------------------------------------------------------------------------

def run_p4_oracle_nb_stab(man: dict[str, Any]) -> dict[str, Any]:
    mp.mp.dps = 50
    # 1. Synthetic grid sweep vs 50-digit mpmath across r in [0.2, 1e6], y in [0..40], lam in [0.05..25]
    rs = (0.2, 1.0, 10.0, 1.0e3, 1.0e5, 1.0e6)
    ys = (0, 1, 2, 5, 15, 40)
    lams = (0.05, 0.5, 2.0, 10.0, 25.0)
    nll_max_abs = 0.0
    gr_max_abs = 0.0
    gr_max_term_rel = 0.0
    gr_max_true_rel_nc = 0.0
    gr_max_true_rel_all = 0.0
    n_crossings = 0
    n_cases = 0
    for rv_f in rs:
        rm = mp.mpf(repr(rv_f))
        lr_f = math.log(rv_f)
        for yi in ys:
            y_lf = float(math.lgamma(yi + 1.0))
            for lv in lams:
                ll_f = math.log(lv)
                nll_num = float(_nb_nll_elem_stab(float(yi), ll_f, rv_f, lr_f, y_lf, C4.NB_CF_MAX_Y))
                gr_num = float(_nb_dlogr_data_boxed_numba(
                    np.array([[float(yi)]]), np.array([[ll_f]]), np.array([rv_f]), np.array([lr_f]), C4.NB_CF_MAX_Y
                )[0])
                lm = mp.mpf(repr(lv))
                um = lm / rm
                nll_mp = mp.loggamma(yi + 1) + mp.loggamma(rm) - mp.loggamma(yi + rm) + rm * mp.log1p(um) - yi * (mp.log(um) - mp.log1p(um))
                sum_m_mp = mp.mpf(0)
                for m in range(yi):
                    sum_m_mp += mp.mpf(m) / (rm + m)
                yp_mp = mp.mpf(yi) * (um / (1 + um))
                rh_mp = rm * (mp.log1p(um) - um / (1 + um))
                gr_mp = sum_m_mp - yp_mp + rh_mp
                en = float(abs(mp.mpf(repr(nll_num)) - nll_mp))
                eg = float(abs(mp.mpf(repr(gr_num)) - gr_mp))
                nll_max_abs = max(nll_max_abs, en)
                gr_max_abs = max(gr_max_abs, eg)
                term_scale = float(max(abs(gr_mp), sum_m_mp + yp_mp + rh_mp))
                if term_scale > 1.0e-30:
                    gr_max_term_rel = max(gr_max_term_rel, eg / term_scale)
                g_abs = float(abs(gr_mp))
                is_crossing = abs((float(yi) - lv) ** 2 - float(yi)) <= 1.0e-6
                if is_crossing:
                    n_crossings += 1
                if g_abs > 1.0e-30:
                    trel = eg / g_abs
                    gr_max_true_rel_all = max(gr_max_true_rel_all, trel)
                    if not is_crossing:
                        gr_max_true_rel_nc = max(gr_max_true_rel_nc, trel)
                n_cases += 1
    mp_grid_ok = bool(
        nll_max_abs <= C4.ORACLE_MP_ABS_TOL
        and gr_max_abs <= C4.ORACLE_MP_ABS_TOL
        and gr_max_term_rel <= C4.ORACLE_MP_ABS_TOL
        and gr_max_true_rel_nc <= C4.ORACLE_MP_TRUE_REL_TOL
    )

    # 2. Phase 2 high-r endpoints (CSH_ZAD_025, DY_009 x G0, G5_T880, T=60 slice)
    r2_res = C4.load_json(C4.ROOT / "results/magi_hg/etgi_v2_real2_results.json")
    high_r_checks = {}
    high_r_ok = True
    for an in R2C.TARGET_PAIR:
        pd = R2C.load_multiwindow_mouse_panel(an, man)
        for arm in ("G0", "G5_T880"):
            T_s = int(R2C.PRIMARY_ARMS[arm]["T_s"])
            Ys = pd["Y_fit_by_T"][T_s][:60]
            w = r2_res["p1_animals"][an]["arms"][arm]["winner"]
            x_cay, _ = convert_real2_pinf_to_cayley(w["params"], 8, "nb")
            mod = ModelNDLap2Grad(Ys, 2, "nb", C4.DT_250MS)
            ev = mod.eval_obj_grad(x_cay, order=2, reg_cfg=None)
            gt = torch_dense_lap2_grad_nd(Ys, 2, x_cay, "nb", C4.DT_250MS, ev["z_mode"], order=2)
            rel_t = _rel_err(ev["grad_raw"], gt)
            rv = ev["params"]["r"]; lrv = np.log(rv)
            j_max = int(np.argmax(rv))
            loglam = math.log(C4.DT_250MS) + ev["z_mode"] @ ev["params"]["C"].T + ev["params"]["b"][None, :]
            s_dlogr = float(_nb_dlogr_data_boxed_numba(Ys, loglam, rv, lrv, C4.NB_CF_MAX_Y)[j_max])
            rm = mp.mpf(repr(float(rv[j_max])))
            mp_tot = mp.mpf(0)
            for t in range(Ys.shape[0]):
                yi = int(Ys[t, j_max])
                for m in range(yi):
                    mp_tot += mp.mpf(m) / (rm + m)
                um = mp.exp(mp.mpf(repr(float(loglam[t, j_max])))) / rm
                mp_tot += -mp.mpf(yi) * (um / (1 + um)) + rm * (mp.log1p(um) - um / (1 + um))
            mp_err = float(abs(mp.mpf(repr(s_dlogr)) - mp_tot))
            ok_i = bool(rel_t <= C4.ORACLE_TORCH_REL_TOL and mp_err <= C4.ORACLE_MP_ABS_TOL)
            high_r_ok = high_r_ok and ok_i
            high_r_checks[f"{an}:{arm}:T60"] = {
                "max_r": float(rv[j_max]),
                "rel_err_vs_torch": rel_t,
                "data_dlogr_abs_err_vs_mp50d": mp_err,
                "ok": ok_i,
            }

    # 3. Drift K=4 oracle model (d=2, M=6, T=16, r spanning [0.5, 1e5])
    rng = np.random.default_rng(C4.real4_seed("oracle_drift_k4"))
    T_o, M_o, d_o, K_o = 16, 6, 2, 4
    Y_o = rng.poisson(1.8, size=(T_o, M_o)).astype(np.float64)
    Psi_o, wp_o = C4.make_drift_basis(T_o, 440)
    assert Psi_o.shape == (T_o, K_o)
    anchor_err = float(np.max(np.abs(Psi_o[-1, :])))
    mod_d = ModelNDLap2Grad(Y_o, d_o, "nb", C4.DT_250MS, Psi=Psi_o, w_phys=wp_o)
    u = rng.uniform(-0.7, 0.7, size=d_o)
    kv = rng.uniform(-0.4, 0.4, size=1)
    C = rng.standard_normal((M_o, d_o)) * 0.28
    b = rng.uniform(-0.2, 0.4, size=M_o)
    beta = rng.uniform(-0.3, 0.3, size=(M_o, K_o))
    lr = np.array([math.log(v) for v in np.geomspace(0.5, 1.0e5, M_o)])
    raw_d = np.concatenate([u, kv, C.reshape(-1), b, beta.reshape(-1), lr])
    ev_d = mod_d.eval_obj_grad(raw_d, order=2, reg_cfg=None)
    p_d = ev_d["params"]
    lyap_err = float(np.max(np.abs(p_d["A"] @ p_d["A"].T + p_d["Q"] - np.eye(d_o))))
    gt_d = torch_dense_lap2_grad_nd(Y_o, d_o, raw_d, "nb", C4.DT_250MS, ev_d["z_mode"], order=2, Psi=Psi_o)
    drift_torch_err = _rel_err(ev_d["grad_raw"], gt_d)
    g_fd_d = _central_fd_nd(mod_d, raw_d, order=2, h=1.0e-5, reg_cfg=None)
    drift_fd_err = _rel_err(ev_d["grad_raw"], g_fd_d)
    reg_cfg_d = dict(C4.REG_G5_BASE, lam_beta=C4.LAM_BETA_PHYS)
    ev_dr = mod_d.eval_obj_grad(raw_d, order=2, reg_cfg=reg_cfg_d)
    g_pen = ev_dr["grad_raw"] - ev_d["grad_raw"]
    g_pen_fd = np.zeros_like(raw_d)
    for i in range(raw_d.size):
        xp = raw_d.copy(); xp[i] += 1.0e-6
        xm = raw_d.copy(); xm[i] -= 1.0e-6
        pp, _ = C4.penalty_and_grad_nd_drift(mod_d.decode(xp), mod_d.blocks, raw_d.size, reg_cfg_d, wp_o)
        pm, _ = C4.penalty_and_grad_nd_drift(mod_d.decode(xm), mod_d.blocks, raw_d.size, reg_cfg_d, wp_o)
        g_pen_fd[i] = (pp - pm) / 2.0e-6
    drift_reg_fd_err = _rel_err(g_pen, g_pen_fd)
    drift_ok = bool(
        anchor_err == 0.0
        and lyap_err <= C4.ORACLE_LYAP_TOL
        and drift_torch_err <= C4.ORACLE_TORCH_REL_TOL
        and drift_fd_err <= C4.ORACLE_FD_REL_TOL
        and drift_reg_fd_err <= C4.ORACLE_REG_FD_TOL
    )

    all_ok = bool(mp_grid_ok and high_r_ok and drift_ok)
    return {
        "all_ok": all_ok,
        "mp50d_grid": {
            "n_cases": int(n_cases),
            "n_neyman_scott_crossings": int(n_crossings),
            "nll_max_abs_err": nll_max_abs,
            "dlogr_max_abs_err": gr_max_abs,
            "dlogr_max_term_rel_err": gr_max_term_rel,
            "dlogr_max_true_rel_err_noncrossing": gr_max_true_rel_nc,
            "dlogr_max_true_rel_err_all": gr_max_true_rel_all,
            "ok": mp_grid_ok,
        },
        "high_r_ok": high_r_ok,
        "high_r_checks": high_r_checks,
        "drift_k4_oracle": {
            "T": T_o, "M": M_o, "d": d_o, "K": K_o, "n_params": int(raw_d.size),
            "right_anchor_max_abs": anchor_err,
            "lyap_err": lyap_err,
            "rel_err_vs_torch": drift_torch_err,
            "rel_err_vs_fd": drift_fd_err,
            "reg_sobolev_fd_err": drift_reg_fd_err,
            "ok": drift_ok,
        },
    }

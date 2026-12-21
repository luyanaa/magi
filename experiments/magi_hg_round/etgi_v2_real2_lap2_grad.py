"""Exact O(T) structured Laplace-2 reverse-mode gradient engine (1D & 2D Sym^3(R^2)).

Provides:
  - Exact 5-derivative observation kernels for Exp-Poisson & Exp-NB (+ exact d/dlog_r)
  - Exact O(T) reverse-mode Laplace-2 gradient in 1D (scalar) & 2D (Sym^3(R^2))
  - Support for BOTH exact P_inf=I_d orthogonal gauge and free-(A, Q) Lyapunov gauge
  - 1/(T*M)-scaled L-BFGS-B optimization fixing d=2 Exp-Poisson nit=1 stalls
  - Positive count-LL sanity check (log_marg_lik <= 1e-9)
  - Independent dense PyTorch float64 autograd verification (zero hand-coded backward)
  - Complete P0 suite: P0_GRAD_VERIFY & P0_RUNTIME_BENCH
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from numba import njit
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
from experiments.magi_hg_round import etgi_v2_d1r2_1d as M1
from experiments.magi_hg_round import etgi_v2_d1r2_2d as M2
from experiments.magi_hg_round import etgi_v2_d1r3_2d_lap2 as M2G
from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as RC

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Numba exact 5-derivative + NB dispersion derivative observation kernel
# ---------------------------------------------------------------------------

@njit(cache=True)
def _obs_derivs_5(yv, loglam, is_nb, rj, log_rj):
    """Return (ok, d1, d2, d3, d4, d5, d1_dr, d2_dr, d3_dr, d4_dr)."""
    if loglam > 500.0 or not math.isfinite(loglam):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if not is_nb:
        lam = math.exp(loglam)
        if not math.isfinite(lam):
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return True, lam - yv, lam, lam, lam, lam, 0.0, 0.0, 0.0, 0.0
    diff = loglam - log_rj
    p = M1._expit_s(diff)
    q = 1.0 - p
    yr = yv + rj
    pq = p * q
    d1 = yr * p - yv
    d2 = yr * pq
    one_m_2p = 1.0 - 2.0 * p
    d3 = d2 * one_m_2p
    d4 = d2 * (1.0 - 6.0 * pq)
    d5 = d2 * one_m_2p * (1.0 - 12.0 * pq)
    inv_yr = rj / yr
    d1_dr = p * (rj - yr * q)
    d2_dr = inv_yr * d2 - d3
    d3_dr = inv_yr * d3 - d4
    d4_dr = inv_yr * d4 - d5
    return True, d1, d2, d3, d4, d5, d1_dr, d2_dr, d3_dr, d4_dr


# ---------------------------------------------------------------------------
# 1D exact O(T) reverse-mode Laplace-2 gradient
# ---------------------------------------------------------------------------

@njit(cache=True)
def _traj_lap2_grad_1d_numba(z, y, y_const, A, Q, mu0, V0, C, b, logdt, is_nb, r, log_r, Ld, Ls):
    T = z.shape[0]
    M = C.shape[0]
    S, _ = L1._tri_takahashi(Ld, Ls)

    g3 = np.zeros(T, dtype=np.float64)
    g4 = np.zeros(T, dtype=np.float64)
    for t in range(T):
        zt = z[t]
        for j in range(M):
            cj = C[j]
            ok, _, _, d3, d4, _, _, _, _, _ = _obs_derivs_5(y[t, j], logdt + cj * zt + b[j], is_nb, r[j], log_r[j])
            if not ok:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(T)
            c3 = cj * cj * cj
            g3[t] += c3 * d3
            g4[t] += c3 * cj * d4

    # Forward B4
    b4 = 0.0
    for t in range(T):
        b4 -= 0.125 * g4[t] * S[t] * S[t]

    # Forward B31
    y_fwd = np.empty(T, dtype=np.float64)
    y_fwd[0] = (g3[0] * S[0]) / Ld[0]
    b31_sq = y_fwd[0] * y_fwd[0]
    for t in range(1, T):
        y_fwd[t] = (g3[t] * S[t] - Ls[t - 1] * y_fwd[t - 1]) / Ld[t]
        b31_sq += y_fwd[t] * y_fwd[t]
    b31 = 0.125 * b31_sq

    # Forward B32
    a_hist = np.zeros(T, dtype=np.float64)
    b32 = 0.0
    for t in range(T):
        if t > 0:
            qt = -Ls[t - 1] / Ld[t - 1]
            a_hist[t] = (qt * qt * qt) * (a_hist[t - 1] + g3[t - 1])
        st = S[t]
        b32 += (st * st * st) * g3[t] * (g3[t] + 2.0 * a_hist[t])
    b32 /= 12.0
    c2 = b4 + b31 + b32
    if not math.isfinite(c2):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(T)

    # Reverse B4 + B31 + B32
    bg3 = np.zeros(T, dtype=np.float64)
    bg4 = np.zeros(T, dtype=np.float64)
    bS = np.zeros(T, dtype=np.float64)
    bLd = np.zeros(T, dtype=np.float64)
    bLs = np.zeros(max(T - 1, 0), dtype=np.float64)

    for t in range(T):
        bg4[t] -= 0.125 * S[t] * S[t]
        bS[t] -= 0.25 * g4[t] * S[t]

    by = 0.25 * y_fwd
    for t in range(T - 1, -1, -1):
        br = by[t] / Ld[t]
        bLd[t] -= br * y_fwd[t]
        if t > 0:
            bLs[t - 1] -= br * y_fwd[t - 1]
            by[t - 1] -= br * Ls[t - 1]
        bg3[t] += br * S[t]
        bS[t] += br * g3[t]

    ba = 0.0
    c12 = 1.0 / 12.0
    for t in range(T - 1, -1, -1):
        st = S[t]; gt = g3[t]; at = a_hist[t]
        st2 = st * st; st3 = st2 * st
        bS[t] += (3.0 * c12) * st2 * gt * (gt + 2.0 * at)
        bg3[t] += (2.0 * c12) * st3 * (gt + at)
        ba += (2.0 * c12) * st3 * gt
        if t > 0:
            qt = -Ls[t - 1] / Ld[t - 1]
            qt2 = qt * qt
            src = a_hist[t - 1] + g3[t - 1]
            bqt = ba * 3.0 * qt2 * src
            invL = 1.0 / Ld[t - 1]
            bLs[t - 1] -= bqt * invL
            bLd[t - 1] += bqt * (Ls[t - 1] * invL * invL)
            ba_prev = ba * qt2 * qt
            bg3[t - 1] += ba_prev
            ba = ba_prev

    # Reverse Takahashi (forward loop t=0..T-1)
    for t in range(T):
        bst = bS[t]
        invL = 1.0 / Ld[t]
        bLd[t] -= 2.0 * bst * invL * invL * invL
        if t < T - 1:
            qt = -Ls[t] * invL
            bS[t + 1] += bst * qt * qt
            bqt = 2.0 * bst * qt * S[t + 1]
            bLs[t] -= bqt * invL
            bLd[t] += bqt * (Ls[t] * invL * invL)

    # Reverse tridiagonal Cholesky (backward loop t=T-1..1)
    bdiag = np.zeros(T, dtype=np.float64)
    bsub = np.zeros(max(T - 1, 0), dtype=np.float64)
    for t in range(T - 1, 0, -1):
        brem = bLd[t] / (2.0 * Ld[t])
        bdiag[t] += brem
        bLs[t - 1] -= 2.0 * Ls[t - 1] * brem
        invL = 1.0 / Ld[t - 1]
        bsub[t - 1] = bLs[t - 1] * invL
        bLd[t - 1] -= bLs[t - 1] * Ls[t - 1] * invL
    bdiag[0] += bLd[0] / (2.0 * Ld[0])

    # Accumulate explicit dc2/dtheta and vz = dc2/dz
    invQ = 1.0 / Q; invQ2 = invQ * invQ
    invV0 = 1.0 / V0; invV02 = invV0 * invV0
    dc2_dV0 = -bdiag[0] * invV02
    dc2_dA = 0.0
    dc2_dQ = 0.0
    if T > 1:
        for t in range(T - 1):
            dc2_dA += bdiag[t] * (2.0 * A * invQ) - bsub[t] * invQ
            dc2_dQ += (-bdiag[t] * A * A - bdiag[t + 1] + bsub[t] * A) * invQ2

    dc2_dC = np.zeros(M, dtype=np.float64)
    dc2_db = np.zeros(M, dtype=np.float64)
    dc2_dlogr = np.zeros(M, dtype=np.float64)
    vz = np.zeros(T, dtype=np.float64)
    for t in range(T):
        zt = z[t]
        bdt = bdiag[t]; bg3t = bg3[t]; bg4t = bg4[t]
        for j in range(M):
            cj = C[j]
            _, _, d2, d3, d4, d5, _, d2_dr, d3_dr, d4_dr = _obs_derivs_5(
                y[t, j], logdt + cj * zt + b[j], is_nb, r[j], log_r[j]
            )
            c2j = cj * cj; c3j = c2j * cj; c4j = c3j * cj
            w_eta = bdt * c2j * d3 + bg3t * c3j * d4 + bg4t * c4j * d5
            vz[t] += cj * w_eta
            dc2_db[j] += w_eta
            dc2_dC[j] += zt * w_eta + bdt * (2.0 * cj * d2) + bg3t * (3.0 * c2j * d3) + bg4t * (4.0 * c3j * d4)
            if is_nb:
                dc2_dlogr[j] += bdt * c2j * d2_dr + bg3t * c3j * d3_dr + bg4t * c4j * d4_dr

    return True, c2, b4, b31, b32, dc2_dA, dc2_dQ, dc2_dV0, dc2_dC, dc2_db, dc2_dlogr, vz


@njit(cache=True)
def _traj_lap_grad_1d_combined_numba(
    z, y, y_const, A, Q, mu0, V0, C, b, logdt, is_nb, r, log_r, psi_r, psi_yr, Ld, Ls, need_lap2
):
    """Exact Laplace-1 or Laplace-2 gradient wrt (A, Q, mu0, V0, C, b, log_r) of neg_ll."""
    T = z.shape[0]
    M = C.shape[0]
    invQ = 1.0 / Q; invQ2 = invQ * invQ
    invV0 = 1.0 / V0; invV02 = invV0 * invV0
    logdet = 0.0
    for t in range(T):
        logdet += 2.0 * math.log(Ld[t])
    S, Roff = L1._tri_takahashi(Ld, Ls)

    r0 = z[0] - mu0
    g_mu0 = -r0 * invV0
    g_V0 = 0.5 * (invV0 - r0 * r0 * invV02) - 0.5 * S[0] * invV02
    g_A = 0.0; g_Q = 0.0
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
        zt = z[t]; st = S[t]; acc_ell = 0.0
        for j in range(M):
            cj = C[j]; loglam = logdt + cj * zt + b[j]
            _, d1, d2, d3, _, _, d1_dr, d2_dr, _, _ = _obs_derivs_5(y[t, j], loglam, is_nb, r[j], log_r[j])
            d1_tab[t, j] = d1; d2_tab[t, j] = d2
            g_C[j] += d1 * zt + 0.5 * st * (2.0 * cj * d2 + cj * cj * zt * d3)
            g_b[j] += d1 + 0.5 * st * cj * cj * d3
            acc_ell += cj * cj * cj * d3
            if is_nb:
                rj = r[j]; diff = loglam - log_r[j]
                p = M1._expit_s(diff); q = 1.0 - p
                log_q = -M1._log1pexp_s(diff)
                g_logr[j] += rj * (psi_r[j] - psi_yr[t, j] - log_q) + y[t, j] * q - rj * p
                d1_dr_tab[t, j] = d1_dr
                g_logr[j] += 0.5 * st * cj * cj * d2_dr
        ell_z[t] = 0.5 * st * acc_ell

    c2 = b4 = b31 = b32 = 0.0
    rhs_z = ell_z.copy()
    if need_lap2:
        ok2, c2, b4, b31, b32, dA2, dQ2, dV02, dC2, db2, dlr2, vz = _traj_lap2_grad_1d_numba(
            z, y, y_const, A, Q, mu0, V0, C, b, logdt, is_nb, r, log_r, Ld, Ls
        )
        if not ok2:
            return False, logdet, 0.0, 0.0, 0.0, 0.0, g_A, g_Q, g_mu0, g_V0, g_C, g_b, g_logr
        g_A -= dA2; g_Q -= dQ2; g_V0 -= dV02
        for j in range(M):
            g_C[j] -= dC2[j]; g_b[j] -= db2[j]; g_logr[j] -= dlr2[j]
        for t in range(T):
            rhs_z[t] -= vz[t]

    w = L1._tri_solve(Ld, Ls, rhs_z)
    g_mu0 += w[0] * invV0
    g_V0 += w[0] * r0 * invV02
    if T > 1:
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            vt = w[t + 1] - A * w[t]
            g_A += invQ * (vt * z[t] + w[t] * rt)
            g_Q += invQ2 * vt * rt
    for t in range(T):
        wt = w[t]; zt = z[t]
        for j in range(M):
            cj = C[j]
            g_C[j] -= wt * (d1_tab[t, j] + cj * zt * d2_tab[t, j])
            g_b[j] -= wt * cj * d2_tab[t, j]
            if is_nb:
                g_logr[j] -= wt * cj * d1_dr_tab[t, j]
    return True, logdet, c2, b4, b31, b32, g_A, g_Q, g_mu0, g_V0, g_C, g_b, g_logr


# ---------------------------------------------------------------------------
# 2D exact O(T) Sym^3(R^2) reverse-mode Laplace-2 gradient
# ---------------------------------------------------------------------------

@njit(cache=True)
def _sym3_apply_2d_vjp(m00, m01, m10, m11, x0, x1, x2, x3, by0, by1, by2, by3):
    m00_2 = m00 * m00; m01_2 = m01 * m01
    m10_2 = m10 * m10; m11_2 = m11 * m11
    m00_3 = m00_2 * m00; m01_3 = m01_2 * m01
    m10_3 = m10_2 * m10; m11_3 = m11_2 * m11

    bx0 = by0 * m00_3 + by1 * (m00_2 * m10) + by2 * (m00 * m10_2) + by3 * m10_3
    bx1 = (
        by0 * (3.0 * m00_2 * m01)
        + by1 * (2.0 * m00 * m01 * m10 + m00_2 * m11)
        + by2 * (m01 * m10_2 + 2.0 * m00 * m10 * m11)
        + by3 * (3.0 * m10_2 * m11)
    )
    bx2 = (
        by0 * (3.0 * m00 * m01_2)
        + by1 * (m01_2 * m10 + 2.0 * m00 * m01 * m11)
        + by2 * (2.0 * m01 * m10 * m11 + m00 * m11_2)
        + by3 * (3.0 * m10 * m11_2)
    )
    bx3 = by0 * m01_3 + by1 * (m01_2 * m11) + by2 * (m01 * m11_2) + by3 * m11_3

    bm00 = (
        by0 * (3.0 * m00_2 * x0 + 6.0 * m00 * m01 * x1 + 3.0 * m01_2 * x2)
        + by1 * (2.0 * m00 * m10 * x0 + (2.0 * m01 * m10 + 2.0 * m00 * m11) * x1 + 2.0 * m01 * m11 * x2)
        + by2 * (m10_2 * x0 + 2.0 * m10 * m11 * x1 + m11_2 * x2)
    )
    bm01 = (
        by0 * (3.0 * m00_2 * x1 + 6.0 * m00 * m01 * x2 + 3.0 * m01_2 * x3)
        + by1 * (2.0 * m00 * m10 * x1 + (2.0 * m01 * m10 + 2.0 * m00 * m11) * x2 + 2.0 * m01 * m11 * x3)
        + by2 * (m10_2 * x1 + 2.0 * m10 * m11 * x2 + m11_2 * x3)
    )
    bm10 = (
        by1 * (m00_2 * x0 + 2.0 * m00 * m01 * x1 + m01_2 * x2)
        + by2 * (2.0 * m00 * m10 * x0 + (2.0 * m01 * m10 + 2.0 * m00 * m11) * x1 + 2.0 * m01 * m11 * x2)
        + by3 * (3.0 * m10_2 * x0 + 6.0 * m10 * m11 * x1 + 3.0 * m11_2 * x2)
    )
    bm11 = (
        by1 * (m00_2 * x1 + 2.0 * m00 * m01 * x2 + m01_2 * x3)
        + by2 * (2.0 * m00 * m10 * x1 + (2.0 * m01 * m10 + 2.0 * m00 * m11) * x2 + 2.0 * m01 * m11 * x3)
        + by3 * (3.0 * m10_2 * x1 + 6.0 * m10 * m11 * x2 + 3.0 * m11_2 * x3)
    )
    return bm00, bm01, bm10, bm11, bx0, bx1, bx2, bx3


@njit(cache=True)
def _chol2_vjp(L00, L10, L11, bL00, bL10, bL11):
    bM11 = bL11 / (2.0 * L11)
    bL10_t = bL10 - 2.0 * L10 * bM11
    bM10 = bL10_t / L00
    bL00_t = bL00 - L10 * bM10
    bM00 = bL00_t / (2.0 * L00)
    out = np.empty((2, 2), dtype=np.float64)
    out[0, 0] = bM00
    out[0, 1] = 0.5 * bM10
    out[1, 0] = 0.5 * bM10
    out[1, 1] = bM11
    return out


@njit(cache=True)
def _traj_lap2_grad_2d_numba(z, y, y_const, A, invQ, invV0, C, b, logdt, is_nb, r, log_r, Ld, Ls):
    T = z.shape[0]
    M = C.shape[0]
    S, _ = M2._block2_takahashi(Ld, Ls)

    # Forward B4 + v + T3
    b4 = 0.0
    v = np.zeros((T, 2), dtype=np.float64)
    T3 = np.zeros((T, 4), dtype=np.float64)
    for t in range(T):
        z0, z1 = z[t, 0], z[t, 1]
        s00 = S[t, 0, 0]; s01 = S[t, 0, 1]; s11 = S[t, 1, 1]
        v0 = 0.0; v1 = 0.0
        t0 = 0.0; t1 = 0.0; t2 = 0.0; t3 = 0.0
        for j in range(M):
            c0, c1 = C[j, 0], C[j, 1]
            ok, _, _, d3, d4, _, _, _, _, _ = _obs_derivs_5(
                y[t, j], logdt + c0 * z0 + c1 * z1 + b[j], is_nb, r[j], log_r[j]
            )
            if not ok:
                return False, 0.0, 0.0, 0.0, 0.0, np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((M, 2)), np.zeros(M), np.zeros(M), np.zeros((T, 2))
            stj = c0 * c0 * s00 + 2.0 * c0 * c1 * s01 + c1 * c1 * s11
            b4 -= 0.125 * d4 * stj * stj
            gs = d3 * stj
            v0 += gs * c0; v1 += gs * c1
            t0 += d3 * c0 * c0 * c0
            t1 += d3 * c0 * c0 * c1
            t2 += d3 * c0 * c1 * c1
            t3 += d3 * c1 * c1 * c1
        v[t, 0] = v0; v[t, 1] = v1
        T3[t, 0] = t0; T3[t, 1] = t1; T3[t, 2] = t2; T3[t, 3] = t3

    # Forward B31
    y_fwd = np.empty((T, 2), dtype=np.float64)
    a = Ld[0, 0, 0]; bb = Ld[0, 1, 0]; cc = Ld[0, 1, 1]
    y_fwd[0, 0] = v[0, 0] / a
    y_fwd[0, 1] = (v[0, 1] - bb * y_fwd[0, 0]) / cc
    b31_sq = y_fwd[0, 0] * y_fwd[0, 0] + y_fwd[0, 1] * y_fwd[0, 1]
    for t in range(1, T):
        r0 = v[t, 0] - (Ls[t - 1, 0, 0] * y_fwd[t - 1, 0] + Ls[t - 1, 0, 1] * y_fwd[t - 1, 1])
        r1 = v[t, 1] - (Ls[t - 1, 1, 0] * y_fwd[t - 1, 0] + Ls[t - 1, 1, 1] * y_fwd[t - 1, 1])
        a = Ld[t, 0, 0]; bb = Ld[t, 1, 0]; cc = Ld[t, 1, 1]
        y0 = r0 / a
        y1 = (r1 - bb * y0) / cc
        y_fwd[t, 0] = y0; y_fwd[t, 1] = y1
        b31_sq += y0 * y0 + y1 * y1
    b31 = 0.125 * b31_sq

    # Forward B32
    A_hist = np.zeros((T, 4), dtype=np.float64)
    M_hist = np.zeros((max(T - 1, 0), 2, 2), dtype=np.float64)
    b32 = 0.0
    for t in range(T):
        if t > 0:
            da = Ld[t - 1, 0, 0]; db = Ld[t - 1, 1, 0]; dc = Ld[t - 1, 1, 1]
            ia, ib, ic, id_ = M2._inv2(da, 0.0, db, dc)
            l00 = Ls[t - 1, 0, 0]; l01 = Ls[t - 1, 0, 1]
            l10 = Ls[t - 1, 1, 0]; l11 = Ls[t - 1, 1, 1]
            m00 = -(l00 * ia + l01 * ic); m01 = -(l00 * ib + l01 * id_)
            m10 = -(l10 * ia + l11 * ic); m11 = -(l10 * ib + l11 * id_)
            M_hist[t - 1, 0, 0] = m00; M_hist[t - 1, 0, 1] = m01
            M_hist[t - 1, 1, 0] = m10; M_hist[t - 1, 1, 1] = m11
            a0, a1, a2, a3 = M2G._sym3_apply_2d(
                m00, m01, m10, m11,
                A_hist[t - 1, 0] + T3[t - 1, 0], A_hist[t - 1, 1] + T3[t - 1, 1],
                A_hist[t - 1, 2] + T3[t - 1, 2], A_hist[t - 1, 3] + T3[t - 1, 3],
            )
            A_hist[t, 0] = a0; A_hist[t, 1] = a1; A_hist[t, 2] = a2; A_hist[t, 3] = a3
        t0 = T3[t, 0]; t1 = T3[t, 1]; t2 = T3[t, 2]; t3 = T3[t, 3]
        w0, w1, w2, w3 = M2G._sym3_apply_2d(
            S[t, 0, 0], S[t, 0, 1], S[t, 1, 0], S[t, 1, 1],
            t0 + 2.0 * A_hist[t, 0], t1 + 2.0 * A_hist[t, 1],
            t2 + 2.0 * A_hist[t, 2], t3 + 2.0 * A_hist[t, 3],
        )
        b32 += w0 * t0 + 3.0 * w1 * t1 + 3.0 * w2 * t2 + w3 * t3
    b32 /= 12.0
    c2 = b4 + b31 + b32
    if not math.isfinite(c2):
        return False, 0.0, 0.0, 0.0, 0.0, np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((M, 2)), np.zeros(M), np.zeros(M), np.zeros((T, 2))

    # Reverse buffers
    bS = np.zeros((T, 2, 2), dtype=np.float64)
    bv = np.zeros((T, 2), dtype=np.float64)
    bT3 = np.zeros((T, 4), dtype=np.float64)
    bLd = np.zeros((T, 2, 2), dtype=np.float64)
    bLs = np.zeros((max(T - 1, 0), 2, 2), dtype=np.float64)

    # Reverse B31
    acc_y0 = 0.0; acc_y1 = 0.0
    for t in range(T - 1, -1, -1):
        by0 = 0.25 * y_fwd[t, 0] + acc_y0
        by1 = 0.25 * y_fwd[t, 1] + acc_y1
        a = Ld[t, 0, 0]; bb = Ld[t, 1, 0]; cc = Ld[t, 1, 1]
        br1 = by1 / cc
        bLd[t, 1, 1] -= br1 * y_fwd[t, 1]
        bLd[t, 1, 0] -= br1 * y_fwd[t, 0]
        by0 -= br1 * bb
        br0 = by0 / a
        bLd[t, 0, 0] -= br0 * y_fwd[t, 0]
        bv[t, 0] = br0; bv[t, 1] = br1
        if t > 0:
            bLs[t - 1, 0, 0] -= br0 * y_fwd[t - 1, 0]
            bLs[t - 1, 0, 1] -= br0 * y_fwd[t - 1, 1]
            bLs[t - 1, 1, 0] -= br1 * y_fwd[t - 1, 0]
            bLs[t - 1, 1, 1] -= br1 * y_fwd[t - 1, 1]
            acc_y0 = -(Ls[t - 1, 0, 0] * br0 + Ls[t - 1, 1, 0] * br1)
            acc_y1 = -(Ls[t - 1, 0, 1] * br0 + Ls[t - 1, 1, 1] * br1)

    # Reverse B32
    c12 = 1.0 / 12.0
    ba0 = 0.0; ba1 = 0.0; ba2 = 0.0; ba3 = 0.0
    for t in range(T - 1, -1, -1):
        t0 = T3[t, 0]; t1 = T3[t, 1]; t2 = T3[t, 2]; t3 = T3[t, 3]
        u0 = t0 + 2.0 * A_hist[t, 0]; u1 = t1 + 2.0 * A_hist[t, 1]
        u2 = t2 + 2.0 * A_hist[t, 2]; u3 = t3 + 2.0 * A_hist[t, 3]
        w0, w1, w2, w3 = M2G._sym3_apply_2d(
            S[t, 0, 0], S[t, 0, 1], S[t, 1, 0], S[t, 1, 1], u0, u1, u2, u3
        )
        bT3[t, 0] += c12 * w0; bT3[t, 1] += 3.0 * c12 * w1
        bT3[t, 2] += 3.0 * c12 * w2; bT3[t, 3] += c12 * w3
        bs00, bs01, bs10, bs11, bu0, bu1, bu2, bu3 = _sym3_apply_2d_vjp(
            S[t, 0, 0], S[t, 0, 1], S[t, 1, 0], S[t, 1, 1], u0, u1, u2, u3,
            c12 * t0, 3.0 * c12 * t1, 3.0 * c12 * t2, c12 * t3,
        )
        bS[t, 0, 0] += bs00; bS[t, 0, 1] += bs01
        bS[t, 1, 0] += bs10; bS[t, 1, 1] += bs11
        bT3[t, 0] += bu0; bT3[t, 1] += bu1; bT3[t, 2] += bu2; bT3[t, 3] += bu3
        ba0 += 2.0 * bu0; ba1 += 2.0 * bu1; ba2 += 2.0 * bu2; ba3 += 2.0 * bu3
        if t > 0:
            s0 = A_hist[t - 1, 0] + T3[t - 1, 0]; s1 = A_hist[t - 1, 1] + T3[t - 1, 1]
            s2 = A_hist[t - 1, 2] + T3[t - 1, 2]; s3 = A_hist[t - 1, 3] + T3[t - 1, 3]
            bm00, bm01, bm10, bm11, bsrc0, bsrc1, bsrc2, bsrc3 = _sym3_apply_2d_vjp(
                M_hist[t - 1, 0, 0], M_hist[t - 1, 0, 1], M_hist[t - 1, 1, 0], M_hist[t - 1, 1, 1],
                s0, s1, s2, s3, ba0, ba1, ba2, ba3,
            )
            bT3[t - 1, 0] += bsrc0; bT3[t - 1, 1] += bsrc1
            bT3[t - 1, 2] += bsrc2; bT3[t - 1, 3] += bsrc3
            ba0 = bsrc0; ba1 = bsrc1; ba2 = bsrc2; ba3 = bsrc3
            # M = -Ls @ invL => bLs -= bM @ invL^T, bLd += invL^T @ Ls^T @ bM @ invL^T
            da = Ld[t - 1, 0, 0]; db = Ld[t - 1, 1, 0]; dc = Ld[t - 1, 1, 1]
            ia, ib, ic, id_ = M2._inv2(da, 0.0, db, dc)
            invL = np.array([[ia, ib], [ic, id_]])
            bM = np.array([[bm00, bm01], [bm10, bm11]])
            bLs[t - 1] -= bM @ invL.T
            tmp = invL.T @ (Ls[t - 1].T @ bM) @ invL.T
            bLd[t - 1, 0, 0] += tmp[0, 0]
            bLd[t - 1, 1, 0] += tmp[1, 0]
            bLd[t - 1, 1, 1] += tmp[1, 1]

    # Reverse observations for B4, B31 (v), B32 (T3) -> accumulate bS, dc2_dC, dc2_db, dc2_dlogr, vz
    dc2_dC = np.zeros((M, 2), dtype=np.float64)
    dc2_db = np.zeros(M, dtype=np.float64)
    dc2_dlogr = np.zeros(M, dtype=np.float64)
    vz = np.zeros((T, 2), dtype=np.float64)
    for t in range(T):
        z0, z1 = z[t, 0], z[t, 1]
        s00 = S[t, 0, 0]; s01 = S[t, 0, 1]; s11 = S[t, 1, 1]
        bv0 = bv[t, 0]; bv1 = bv[t, 1]
        bt0 = bT3[t, 0]; bt1 = bT3[t, 1]; bt2 = bT3[t, 2]; bt3 = bT3[t, 3]
        for j in range(M):
            c0, c1 = C[j, 0], C[j, 1]
            _, _, d2, d3, d4, d5, _, d2_dr, d3_dr, d4_dr = _obs_derivs_5(
                y[t, j], logdt + c0 * z0 + c1 * z1 + b[j], is_nb, r[j], log_r[j]
            )
            stj = c0 * c0 * s00 + 2.0 * c0 * c1 * s01 + c1 * c1 * s11
            bvc = bv0 * c0 + bv1 * c1
            # From B4: -0.125 * d4 * stj^2; From v: bvc * d3 * stj
            bstj = -0.25 * d4 * stj + bvc * d3
            bS[t, 0, 0] += bstj * c0 * c0
            bS[t, 0, 1] += bstj * c0 * c1
            bS[t, 1, 0] += bstj * c0 * c1
            bS[t, 1, 1] += bstj * c1 * c1
            # Scalar T3 weight: (bt0*c0^3 + bt1*c0^2*c1 + bt2*c0*c1^2 + bt3*c1^3)
            c0_2 = c0 * c0; c1_2 = c1 * c1
            p3 = bt0 * c0_2 * c0 + bt1 * c0_2 * c1 + bt2 * c0 * c1_2 + bt3 * c1_2 * c1
            w_eta = -0.125 * stj * stj * d5 + bvc * stj * d4 + p3 * d4
            vz[t, 0] += c0 * w_eta
            vz[t, 1] += c1 * w_eta
            dc2_db[j] += w_eta
            # Explicit dc_j contributions
            dc2_dC[j, 0] += (
                z0 * w_eta
                + bstj * (2.0 * s00 * c0 + 2.0 * s01 * c1)
                + bv0 * d3 * stj
                + d3 * (3.0 * bt0 * c0_2 + 2.0 * bt1 * c0 * c1 + bt2 * c1_2)
            )
            dc2_dC[j, 1] += (
                z1 * w_eta
                + bstj * (2.0 * s01 * c0 + 2.0 * s11 * c1)
                + bv1 * d3 * stj
                + d3 * (bt1 * c0_2 + 2.0 * bt2 * c0 * c1 + 3.0 * bt3 * c1_2)
            )
            if is_nb:
                dc2_dlogr[j] += -0.125 * stj * stj * d4_dr + bvc * stj * d3_dr + p3 * d3_dr

    # Reverse 2x2 block Takahashi (forward loop t=0..T-1)
    for t in range(T):
        bS_sym = 0.5 * (bS[t] + bS[t].T)
        da = Ld[t, 0, 0]; db = Ld[t, 1, 0]; dc = Ld[t, 1, 1]
        ia, ib, ic, id_ = M2._inv2(da, 0.0, db, dc)
        invL = np.array([[ia, ib], [ic, id_]])
        b_invL = 2.0 * (invL @ bS_sym)
        if t < T - 1:
            K = Ls[t] @ invL
            bS[t + 1] += K @ bS_sym @ K.T
            bK = 2.0 * (S[t + 1] @ K @ bS_sym)
            bLs[t] += bK @ invL.T
            b_invL += Ls[t].T @ bK
        tmp = -(invL.T @ b_invL @ invL.T)
        bLd[t, 0, 0] += tmp[0, 0]
        bLd[t, 1, 0] += tmp[1, 0]
        bLd[t, 1, 1] += tmp[1, 1]

    # Reverse 2x2 block Cholesky (backward loop t=T-1..1, then t=0)
    bHdiag = np.zeros((T, 2, 2), dtype=np.float64)
    boff = np.zeros((max(T - 1, 0), 2, 2), dtype=np.float64)
    for t in range(T - 1, 0, -1):
        bSch = _chol2_vjp(Ld[t, 0, 0], Ld[t, 1, 0], Ld[t, 1, 1], bLd[t, 0, 0], bLd[t, 1, 0], bLd[t, 1, 1])
        bHdiag[t] += bSch
        bLs[t - 1] -= 2.0 * (bSch @ Ls[t - 1])
        da = Ld[t - 1, 0, 0]; db = Ld[t - 1, 1, 0]; dc = Ld[t - 1, 1, 1]
        ia, ib, ic, id_ = M2._inv2(da, 0.0, db, dc)
        invL = np.array([[ia, ib], [ic, id_]])
        boff[t - 1] = bLs[t - 1] @ invL
        tmp = -(invL.T @ bLs[t - 1].T @ Ls[t - 1])
        bLd[t - 1, 0, 0] += tmp[0, 0]
        bLd[t - 1, 1, 0] += tmp[1, 0]
        bLd[t - 1, 1, 1] += tmp[1, 1]
    bHdiag[0] += _chol2_vjp(Ld[0, 0, 0], Ld[0, 1, 0], Ld[0, 1, 1], bLd[0, 0, 0], bLd[0, 1, 0], bLd[0, 1, 1])

    # Accumulate bHdiag/boff into dc2_dA, dc2_dQ, dc2_dV0, dc2_dC, dc2_db, dc2_dlogr, vz
    dc2_dV0 = -(invV0 @ bHdiag[0] @ invV0)
    dc2_dA = np.zeros((2, 2), dtype=np.float64)
    b_invQ = np.zeros((2, 2), dtype=np.float64)
    if T > 1:
        for t in range(T - 1):
            dc2_dA += 2.0 * (invQ @ A @ bHdiag[t]) - invQ @ boff[t]
            b_invQ += A @ bHdiag[t] @ A.T + bHdiag[t + 1] - boff[t] @ A.T
    dc2_dQ = -(invQ @ b_invQ @ invQ)
    dc2_dQ = 0.5 * (dc2_dQ + dc2_dQ.T)

    for t in range(T):
        z0, z1 = z[t, 0], z[t, 1]
        bH = bHdiag[t]
        bH_sym = bH + bH.T
        for j in range(M):
            c0, c1 = C[j, 0], C[j, 1]
            _, _, d2, d3, _, _, _, d2_dr, _, _ = _obs_derivs_5(
                y[t, j], logdt + c0 * z0 + c1 * z1 + b[j], is_nb, r[j], log_r[j]
            )
            cH = c0 * c0 * bH[0, 0] + c0 * c1 * (bH[0, 1] + bH[1, 0]) + c1 * c1 * bH[1, 1]
            w_eta = cH * d3
            vz[t, 0] += c0 * w_eta
            vz[t, 1] += c1 * w_eta
            dc2_db[j] += w_eta
            dc2_dC[j, 0] += z0 * w_eta + d2 * (bH_sym[0, 0] * c0 + bH_sym[0, 1] * c1)
            dc2_dC[j, 1] += z1 * w_eta + d2 * (bH_sym[1, 0] * c0 + bH_sym[1, 1] * c1)
            if is_nb:
                dc2_dlogr[j] += cH * d2_dr

    return True, c2, b4, b31, b32, dc2_dA, dc2_dQ, dc2_dV0, dc2_dC, dc2_db, dc2_dlogr, vz


# ---------------------------------------------------------------------------
# Unified 1D & 2D exact-gradient model wrappers
# ---------------------------------------------------------------------------

class Model1DLap2Grad:
    def __init__(self, Y: np.ndarray, family: str, dt: float, gauge: str = "unit_pinf") -> None:
        self.Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
        self.T, self.M = self.Y.shape
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.gauge = str(gauge)
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = self._build_layout()
        self._warm_z: np.ndarray | None = None

    def _build_layout(self):
        blocks = [("alpha", 0, 1)]
        bnds = [RC.ALPHA_BOUNDS]
        pos = 1
        if self.gauge == "free_lyap":
            blocks.append(("log_sig_q", pos, pos + 1))
            bnds.append((math.log(0.05), math.log(5.0)))
            pos += 1
        blocks.append(("C_all", pos, pos + self.M)); bnds.extend([RC.C_FREE_BOUNDS] * self.M); pos += self.M
        blocks.append(("b", pos, pos + self.M)); bnds.extend([RC.B_BOUNDS] * self.M); pos += self.M
        if self.is_nb:
            blocks.append(("log_r", pos, pos + self.M)); bnds.extend([RC.LOG_R_BOUNDS] * self.M); pos += self.M
        return blocks, np.asarray(bnds, dtype=np.float64)

    def decode(self, raw: np.ndarray) -> dict[str, Any]:
        x = np.asarray(raw, dtype=np.float64)
        alpha = float(x[0]); A = RM1._A_from_alpha(alpha)
        sig_q = None
        if self.gauge == "unit_pinf":
            Q = max(1.0 - A * A, 1.0e-15); V0 = 1.0
        else:
            sig_q = math.exp(float(x[1])); Q = sig_q * sig_q
            V0 = Q / max(1.0 - A * A, 1.0e-15)
        C = b = r = None
        for name, s, e in self.blocks:
            if name == "C_all": C = x[s:e].copy()
            elif name == "b": b = x[s:e].copy()
            elif name == "log_r": r = np.exp(x[s:e])
        return {"family": self.family, "alpha": alpha, "A": A, "Q": Q, "sig_q": sig_q, "mu0": 0.0, "V0": V0, "C": C, "b": b, "r": r}

    def eval_obj_grad(self, raw: np.ndarray, order: int = 2, warm: bool = False) -> dict[str, Any]:
        p = self.decode(raw)
        A = float(p["A"]); Q = float(p["Q"]); V0 = float(p["V0"])
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        if not self.is_nb:
            rv = np.ones(self.M, dtype=np.float64); lrv = np.zeros(self.M, dtype=np.float64); yc = self.y_lf
            psi_r = np.zeros(self.M, dtype=np.float64); psi_yr = np.zeros((1, 1), dtype=np.float64)
        else:
            rv = np.ascontiguousarray(p["r"], dtype=np.float64); lrv = np.log(rv)
            yc = np.ascontiguousarray(self.y_lf + gammaln(rv)[None, :] - gammaln(self.Y + rv[None, :]))
            psi_r = digamma(rv); psi_yr = digamma(self.Y + rv[None, :])
        zi = np.ascontiguousarray(self._warm_z) if (warm and self._warm_z is not None) else np.zeros(self.T, dtype=np.float64)
        ok, rc, nit, zn, fn, g_inf, scg, sti, nde, n_bt, spd, Ld, Ls = M1._solve_mode_1d(
            zi, self.Y, yc, A, Q, 0.0, V0, C, b, self.logdt, RC.ETA_EXP_CAP, self.is_nb, rv, lrv,
            RC.MODE_MAX_ITER, RC.MODE_NEWTON_DEC_ERR_TOL, RC.MODE_STEP_INF_TOL,
            RC.MODE_SCALED_GRAD_INF_TOL, RC.MODE_ARMIJO_C1, RC.MODE_MAX_BACKTRACKS,
        )
        if not ok or not spd:
            raise RuntimeError(f"1d mode cert failed rc={rc} spd={spd} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
        if warm:
            self._warm_z = zn.copy()
        need_lap2 = (order == 2)
        ok_g, ld, c2, b4, b31, b32, gA, gQ, _, gV0, gC, gb, glogr = _traj_lap_grad_1d_combined_numba(
            zn, self.Y, yc, A, Q, 0.0, V0, C, b, self.logdt, self.is_nb, rv, lrv, psi_r, psi_yr, Ld, Ls, need_lap2
        )
        if not ok_g:
            raise RuntimeError("1d lap2 grad eval failed")
        ll_lap1 = -(float(fn) + 0.5 * float(ld) - 0.5 * float(self.T) * LOG2PI)
        ll = ll_lap1 + float(c2) if need_lap2 else ll_lap1
        # Chain rule wrt raw params
        grad_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
        if self.gauge == "unit_pinf":
            gA_tot = float(gA) + float(gQ) * (-2.0 * A)
            grad_raw[0] = gA_tot * RM1._dA_dalpha(p["alpha"])
        else:
            den = max(1.0 - A * A, 1.0e-15)
            dV0_dA = 2.0 * A * Q / (den * den)
            dV0_dQ = 1.0 / den
            grad_raw[0] = (float(gA) + float(gV0) * dV0_dA) * RM1._dA_dalpha(p["alpha"])
            grad_raw[1] = (float(gQ) + float(gV0) * dV0_dQ) * (2.0 * Q)
        for name, s, e in self.blocks:
            if name == "C_all": grad_raw[s:e] = gC
            elif name == "b": grad_raw[s:e] = gb
            elif name == "log_r": grad_raw[s:e] = glogr
        return {
            "ll": float(ll), "ll_lap1": float(ll_lap1), "c2": float(c2),
            "b4": float(b4), "b31": float(b31), "b32": float(b32),
            "neg_ll": float(-ll), "grad_raw": grad_raw, "z_mode": zn, "params": p,
            "mode_cert": {
                "cert_ok": True, "hess_spd_ok": True, "nit": int(nit), "n_backtracks": int(n_bt),
                "grad_inf": float(g_inf), "scaled_grad_inf": float(scg),
                "step_inf": float(sti), "newton_dec_err": float(nde),
            },
        }


class Model2DLap2Grad:
    def __init__(self, Y: np.ndarray, family: str, dt: float, gauge: str = "pinf_orth") -> None:
        self.Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
        self.T, self.M = self.Y.shape
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.gauge = str(gauge)
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = self._build_layout()
        self._warm_z: np.ndarray | None = None

    def _build_layout(self):
        if self.gauge == "pinf_orth":
            return RM1.build_layout_2d_pinf(self.M, self.family)
        # free_lyap gauge (all C free, A = U diag(sig) V^T, Q = Lq Lq^T, V0 = Lyapunov)
        blocks = [("theta1", 0, 1), ("s12", 1, 3), ("theta2", 3, 4), ("q_chol", 4, 7)]
        bnds = [(-math.pi, math.pi), (-3.5, 3.5), (-3.5, 3.5), (-math.pi, math.pi),
                (math.log(0.05), math.log(5.0)), (-5.0, 5.0), (math.log(0.05), math.log(5.0))]
        pos = 7
        blocks.append(("C", pos, pos + 2 * self.M)); bnds.extend([RC.C_FREE_BOUNDS] * (2 * self.M)); pos += 2 * self.M
        blocks.append(("b", pos, pos + self.M)); bnds.extend([RC.B_BOUNDS] * self.M); pos += self.M
        if self.is_nb:
            blocks.append(("log_r", pos, pos + self.M)); bnds.extend([RC.LOG_R_BOUNDS] * self.M); pos += self.M
        return blocks, np.asarray(bnds, dtype=np.float64)

    def decode(self, raw: np.ndarray) -> dict[str, Any]:
        if self.gauge == "pinf_orth":
            return RM1.decode_2d_pinf(raw, self.M, self.blocks, self.family)
        x = np.asarray(raw, dtype=np.float64)
        th1, s1r, s2r, th2 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        U = M2._rot2(th1); V = M2._rot2(th2)
        sig = np.array([RC.RHO_MAX * math.tanh(s1r), RC.RHO_MAX * math.tanh(s2r)], dtype=np.float64)
        A = U @ np.diag(sig) @ V.T
        Lq = np.array([[math.exp(float(x[4])), 0.0], [float(x[5]), math.exp(float(x[6]))]], dtype=np.float64)
        Q = 0.5 * (Lq @ Lq.T + (Lq @ Lq.T).T)
        V0 = 0.5 * (M2.solve_lyap_2x2(A, Q) + M2.solve_lyap_2x2(A, Q).T)
        C = b = r = None
        for name, s, e in self.blocks:
            if name == "C": C = x[s:e].reshape(self.M, 2).copy()
            elif name == "b": b = x[s:e].copy()
            elif name == "log_r": r = np.exp(x[s:e])
        return {"family": self.family, "A": A, "Q": Q, "V0": V0, "mu0": np.zeros(2), "C": C, "b": b, "r": r,
                "U": U, "V": V, "sig": sig, "s_raw": (s1r, s2r), "Lq": Lq}

    def eval_obj_grad(self, raw: np.ndarray, order: int = 2, warm: bool = False, reg_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        p = self.decode(raw)
        A = np.ascontiguousarray(p["A"], dtype=np.float64)
        Q = np.ascontiguousarray(p["Q"], dtype=np.float64)
        V0 = np.ascontiguousarray(p["V0"], dtype=np.float64)
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        if self.gauge == "pinf_orth":
            invQ = np.ascontiguousarray(np.diag([1.0 / Q[0, 0], 1.0 / Q[1, 1]]))
            logQ = float(math.log(Q[0, 0]) + math.log(Q[1, 1]))
            invV0 = np.eye(2, dtype=np.float64); logV0 = 0.0
        else:
            sQ, logQ = np.linalg.slogdet(Q); sV, logV0 = np.linalg.slogdet(V0)
            if sQ <= 0 or sV <= 0:
                raise RuntimeError("non-SPD Q or V0")
            invQ = np.ascontiguousarray(np.linalg.inv(Q))
            invV0 = np.ascontiguousarray(np.linalg.inv(V0))
        mu0 = np.zeros(2, dtype=np.float64)
        if not self.is_nb:
            rv = np.ones(self.M, dtype=np.float64); lrv = np.zeros(self.M, dtype=np.float64); yc = self.y_lf
            psi_r = np.zeros(self.M, dtype=np.float64)
        else:
            rv = np.ascontiguousarray(p["r"], dtype=np.float64); lrv = np.log(rv)
            yc = np.ascontiguousarray(self.y_lf + gammaln(rv)[None, :] - gammaln(self.Y + rv[None, :]))
            psi_r = digamma(rv)
        zi = np.ascontiguousarray(self._warm_z) if (warm and self._warm_z is not None) else np.zeros((self.T, 2), dtype=np.float64)
        ok, rc, nit, zn, fn, nde, sti, scg, spd, Ld, Ls = M2G._solve_mode_2d_gen(
            zi, self.Y, yc, A, invQ, float(logQ), mu0, invV0, float(logV0), C, b,
            self.logdt, RC.ETA_EXP_CAP, self.is_nb, rv, lrv,
            RC.MODE_MAX_ITER, RC.MODE_NEWTON_DEC_ERR_TOL, RC.MODE_STEP_INF_TOL,
            RC.MODE_SCALED_GRAD_INF_TOL, RC.MODE_ARMIJO_C1, RC.MODE_MAX_BACKTRACKS,
        )
        if not ok or not spd:
            raise RuntimeError(f"2d mode cert failed rc={rc} spd={spd} nit={nit} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
        if warm:
            self._warm_z = zn.copy()

        ld = 2.0 * float(np.sum(np.log(Ld[:, 0, 0]) + np.log(Ld[:, 1, 1])))
        ll_lap1 = -(float(fn) + 0.5 * ld - float(self.T) * LOG2PI)

        T = self.T
        S, Roff = M2._block2_takahashi(Ld, Ls)
        G_A = np.zeros((2, 2), dtype=np.float64)
        G_Q = np.zeros((2, 2), dtype=np.float64)
        G_V0 = np.zeros((2, 2), dtype=np.float64)
        G_C = np.zeros((self.M, 2), dtype=np.float64)
        G_b = np.zeros(self.M, dtype=np.float64)
        G_logr = np.zeros(self.M, dtype=np.float64)

        ir0 = invV0 @ zn[0]
        G_V0 += 0.5 * (invV0 - np.outer(ir0, ir0)) - 0.5 * (invV0 @ S[0] @ invV0)
        if T > 1:
            S_sum0 = np.sum(S[:T - 1], axis=0)
            S_sum1 = np.sum(S[1:], axis=0)
            R_sum = np.sum(Roff, axis=0)
            Res = zn[1:] - zn[:-1] @ A.T
            G_A -= (invQ @ Res.T) @ zn[:-1]
            G_A += invQ @ (A @ S_sum0 - R_sum)
            Sres = Res.T @ Res
            G_Q += 0.5 * ((T - 1) * invQ - invQ @ Sres @ invQ)
            G_Q += 0.5 * (-invQ @ S_sum1 @ invQ - invQ @ (A @ S_sum0 @ A.T) @ invQ
                          + invQ @ (R_sum @ A.T + A @ R_sum.T) @ invQ)

        eta = zn @ C.T + b[None, :]
        loglam = self.logdt + eta
        Adiag = np.einsum("ij,tjk,ik->ti", C, S, C)
        if not self.is_nb:
            lam = np.exp(loglam)
            d1 = lam - self.Y; d2 = lam; d3 = lam
        else:
            diff = loglam - lrv[None, :]
            p_nb = expit(diff); q_nb = 1.0 - p_nb
            log_q = -np.logaddexp(0.0, diff)
            yr = self.Y + rv[None, :]
            d1 = yr * p_nb - self.Y
            d2 = yr * (p_nb * q_nb)
            d3 = d2 * (1.0 - 2.0 * p_nb)
            psi_yr = digamma(yr)
            G_logr += np.sum(rv[None, :] * (psi_r[None, :] - psi_yr - log_q) + self.Y * q_nb - rv[None, :] * p_nb, axis=0)
            d1_dlogr = p_nb * (rv[None, :] - yr * q_nb)
            d2_dlogr = (p_nb * q_nb) * (rv[None, :] - yr * (1.0 - 2.0 * p_nb))
            G_logr += 0.5 * np.sum(Adiag * d2_dlogr, axis=0)

        G_C += d1.T @ zn
        G_b += np.sum(d1, axis=0)
        for t in range(T):
            G_C += d2[t][:, None] * (C @ S[t])
        G_C += (0.5 * Adiag * d3).T @ zn
        G_b += 0.5 * np.sum(Adiag * d3, axis=0)
        rhs_z = (0.5 * Adiag * d3) @ C

        c2 = b4 = b31 = b32 = 0.0
        if order == 2:
            ok2, c2, b4, b31, b32, dA2, dQ2, dV02, dC2, db2, dlr2, vz = _traj_lap2_grad_2d_numba(
                zn, self.Y, yc, A, invQ, invV0, C, b, self.logdt, self.is_nb, rv, lrv, Ld, Ls
            )
            if not ok2:
                raise RuntimeError("2d lap2 grad eval failed")
            G_A -= dA2; G_Q -= dQ2; G_V0 -= dV02
            G_C -= dC2; G_b -= db2; G_logr -= dlr2
            rhs_z = rhs_z - vz

        w = M2._block2_solve(Ld, Ls, np.ascontiguousarray(rhs_z))
        G_V0 += 0.5 * (np.outer(ir0, invV0 @ w[0]) + np.outer(invV0 @ w[0], ir0))
        if T > 1:
            v = w[1:] - w[:-1] @ A.T
            G_A += (invQ @ v.T) @ zn[:-1] + (invQ @ Res.T) @ w[:-1]
            gvq = (invQ @ v.T) @ (Res @ invQ)
            G_Q += 0.5 * (gvq + gvq.T)
        u_obs = w @ C.T
        G_C -= (d2 * u_obs).T @ zn + d1.T @ w
        G_b -= np.sum(d2 * u_obs, axis=0)
        if self.is_nb:
            G_logr -= np.sum(u_obs * d1_dlogr, axis=0)

        ll = ll_lap1 + float(c2) if order == 2 else ll_lap1
        grad_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
        G_Q = 0.5 * (G_Q + G_Q.T)
        if self.gauge == "pinf_orth":
            s1, s2 = float(p["s1"]), float(p["s2"])
            u1, u2 = float(p["u1"]), float(p["u2"])
            R = p["R"]
            J = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
            S_mat = np.diag([s1, s2])
            grad_raw[0] = (float(np.dot(G_A[0], R[0])) - 2.0 * s1 * float(G_Q[0, 0])) * RM1._dA_dalpha(u1)
            grad_raw[1] = (float(np.dot(G_A[1], R[1])) - 2.0 * s2 * float(G_Q[1, 1])) * RM1._dA_dalpha(u2)
            grad_raw[2] = float(np.sum(G_A * (S_mat @ J @ R)))
        else:
            G_V0_sym = 0.5 * (G_V0 + G_V0.T)
            W = 0.5 * (M2.solve_lyap_2x2(A.T, G_V0_sym) + M2.solve_lyap_2x2(A.T, G_V0_sym).T)
            G_Q = G_Q + W
            G_A = G_A + 2.0 * (W @ A @ V0)
            U, V = p["U"], p["V"]
            s1r, s2r = p["s_raw"]
            J = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
            M_svd = U.T @ G_A @ V
            Lq = p["Lq"]; G_L = 2.0 * (G_Q @ Lq)
            grad_raw[0] = float(np.sum(G_A * (J @ A)))
            grad_raw[1] = float(M_svd[0, 0]) * RC.RHO_MAX * (1.0 - math.tanh(s1r) ** 2)
            grad_raw[2] = float(M_svd[1, 1]) * RC.RHO_MAX * (1.0 - math.tanh(s2r) ** 2)
            grad_raw[3] = float(np.sum(G_A * (-(A @ J))))
            grad_raw[4] = G_L[0, 0] * Lq[0, 0]
            grad_raw[5] = G_L[1, 0]
            grad_raw[6] = G_L[1, 1] * Lq[1, 1]
        for name, s, e in self.blocks:
            if name == "C": grad_raw[s:e] = G_C.reshape(-1)
            elif name == "b": grad_raw[s:e] = G_b
            elif name == "log_r": grad_raw[s:e] = G_logr

        pen, g_pen = RC.penalty_and_grad_2d(p, self.blocks, self.bounds.shape[0], reg_cfg) if self.gauge == "pinf_orth" else (0.0, np.zeros_like(grad_raw))
        return {
            "ll": float(ll), "ll_lap1": float(ll_lap1), "c2": float(c2),
            "b4": float(b4), "b31": float(b31), "b32": float(b32),
            "penalty": float(pen), "neg_ll": float(-ll),
            "obj_unscaled": float(-ll + pen),
            "grad_raw": grad_raw + g_pen,
            "z_mode": zn, "params": p,
            "mode_cert": {
                "cert_ok": True, "hess_spd_ok": True, "nit": int(nit),
                "newton_dec_err": float(nde), "step_inf": float(sti), "scaled_grad_inf": float(scg),
            },
        }


# ---------------------------------------------------------------------------
# Scaled exact-gradient L-BFGS-B fitters (fixing nit=1 stalls!)
# ---------------------------------------------------------------------------

def fit_1d_exact_grad(Y_fit: np.ndarray, family: str, dt: float, order: int, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = Model1DLap2Grad(Y_fit, family, dt, gauge="unit_pinf")
    scale = 1.0 / float(mod.T * mod.M)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])

    def fg(x):
        try:
            ev = mod.eval_obj_grad(x, order=order, warm=True)
            fv = ev["neg_ll"] * scale
            gv = ev["grad_raw"] * scale
            if not (math.isfinite(fv) and np.isfinite(gv).all()):
                return float("nan"), np.full_like(x, float("nan"))
            return fv, gv
        except Exception:
            return float("nan"), np.full_like(x, float("nan"))

    res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                   options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
    xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
    evf = mod.eval_obj_grad(xf, order=order, warm=False)
    msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
    ll = float(evf["ll"])
    anom = bool(ll > RC.POSITIVE_COUNT_LL_TOL)
    ok = bool(evf["mode_cert"]["cert_ok"] and math.isfinite(ll) and not anom)
    return {
        "order": int(order), "ok": ok, "cert_ok": bool(evf["mode_cert"]["cert_ok"]),
        "positive_count_ll_anomaly": anom,
        "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
        "optimizer_nit": int(res.nit),
        "log_marg_lik_final": ll, "ll_lap1_at_final": float(evf["ll_lap1"]), "c2_at_final": float(evf["c2"]),
        "projected_grad_inf": L1.projected_grad_inf(evf["grad_raw"] * scale, xf, mod.bounds),
        "mode_cert": evf["mode_cert"],
        "params": RM1.serialize_params_1d(evf["params"]),
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def fit_2d_exact_grad(
    Y_fit: np.ndarray, family: str, dt: float, order: int, raw0: np.ndarray, reg_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = Model2DLap2Grad(Y_fit, family, dt, gauge="pinf_orth")
    scale = 1.0 / float(mod.T * mod.M)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    # Warm-start from x0 cleanly
    ev_init = mod.eval_obj_grad(x0, order=order, warm=True, reg_cfg=reg_cfg)
    g0_norm = float(np.linalg.norm(ev_init["grad_raw"] * scale))

    def fg(x):
        try:
            ev = mod.eval_obj_grad(x, order=order, warm=True, reg_cfg=reg_cfg)
            fv = ev["obj_unscaled"] * scale
            gv = ev["grad_raw"] * scale
            if not (math.isfinite(fv) and np.isfinite(gv).all()):
                return float("nan"), np.full_like(x, float("nan"))
            return fv, gv
        except Exception:
            return float("nan"), np.full_like(x, float("nan"))

    res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                   options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
    xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
    evf = mod.eval_obj_grad(xf, order=order, warm=False, reg_cfg=reg_cfg)
    msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
    ll = float(evf["ll"])
    anom = bool(ll > RC.POSITIVE_COUNT_LL_TOL)
    ok = bool(evf["mode_cert"]["cert_ok"] and math.isfinite(ll) and not anom)
    return {
        "order": int(order), "ok": ok, "cert_ok": bool(evf["mode_cert"]["cert_ok"]),
        "positive_count_ll_anomaly": anom,
        "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
        "optimizer_nit": int(res.nit),
        "g0_scaled_norm": g0_norm,
        "log_marg_lik_final": ll, "ll_lap1_at_final": float(evf["ll_lap1"]),
        "c2_at_final": float(evf["c2"]), "penalty_final": float(evf["penalty"]),
        "obj_unscaled_final": float(evf["obj_unscaled"]),
        "projected_grad_inf": L1.projected_grad_inf(evf["grad_raw"] * scale, xf, mod.bounds),
        "mode_cert": evf["mode_cert"],
        "params": RM1.serialize_params_2d(evf["params"]),
        "runtime_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Independent dense PyTorch float64 AD reference (zero hand-coded backwards)
# ---------------------------------------------------------------------------

def _torch_obs_d1234(y_t: torch.Tensor, loglam: torch.Tensor, is_nb: bool, r_t: torch.Tensor | None):
    if not is_nb:
        lam = torch.exp(loglam)
        nll = lam - y_t * loglam + torch.lgamma(y_t + 1.0)
        return nll, lam - y_t, lam, lam, lam
    lrv = torch.log(r_t)
    diff = loglam - lrv
    p = torch.sigmoid(diff)
    q = 1.0 - p
    log_p = -torch.nn.functional.softplus(-diff)
    log_q = -torch.nn.functional.softplus(diff)
    yr = y_t + r_t
    nll = torch.lgamma(y_t + 1.0) + torch.lgamma(r_t) - torch.lgamma(yr) - r_t * log_q - y_t * log_p
    pq = p * q
    d1 = yr * p - y_t
    d2 = yr * pq
    d3 = d2 * (1.0 - 2.0 * p)
    d4 = d2 * (1.0 - 6.0 * pq)
    return nll, d1, d2, d3, d4


def torch_dense_lap2_grad_1d(Y: np.ndarray, raw: np.ndarray, family: str, dt: float, gauge: str, z_mode: np.ndarray) -> np.ndarray:
    T, M = Y.shape
    is_nb = family == "nb"
    logdt = math.log(dt)
    Yt = torch.tensor(Y, dtype=torch.float64)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    zt = torch.tensor(z_mode, dtype=torch.float64, requires_grad=True)

    A = RC.RHO_MAX * torch.tanh(xt[0])
    if gauge == "unit_pinf":
        Q = 1.0 - A * A; V0 = torch.tensor(1.0, dtype=torch.float64); pos = 1
    else:
        sig_q = torch.exp(xt[1]); Q = sig_q * sig_q; V0 = Q / (1.0 - A * A); pos = 2
    C = xt[pos:pos + M]; b = xt[pos + M:pos + 2 * M]
    r = torch.exp(xt[pos + 2 * M:pos + 3 * M]) if is_nb else None

    f = 0.5 * (LOG2PI + torch.log(V0) + zt[0] * zt[0] / V0)
    if T > 1:
        res = zt[1:] - A * zt[:-1]
        f = f + 0.5 * (T - 1) * (LOG2PI + torch.log(Q)) + 0.5 * torch.sum(res * res) / Q
    loglam = logdt + zt[:, None] * C[None, :] + b[None, :]
    nll, _, d2, d3, d4 = _torch_obs_d1234(Yt, loglam, is_nb, r[None, :] if is_nb else None)
    f = f + torch.sum(nll)

    H = torch.zeros((T, T), dtype=torch.float64)
    H[0, 0] = H[0, 0] + 1.0 / V0
    for t in range(T - 1):
        H[t, t] = H[t, t] + A * A / Q
        H[t + 1, t + 1] = H[t + 1, t + 1] + 1.0 / Q
        H[t + 1, t] = H[t + 1, t] - A / Q
        H[t, t + 1] = H[t, t + 1] - A / Q
    obs_h = torch.sum(d2 * (C[None, :] ** 2), dim=1)
    H = H + torch.diag(obs_h)
    Sig = torch.linalg.inv(H)
    dS = torch.diag(Sig)
    g3 = torch.sum(d3 * (C[None, :] ** 3), dim=1)
    g4 = torch.sum(d4 * (C[None, :] ** 4), dim=1)
    b4 = -0.125 * torch.sum(g4 * dS * dS)
    v = g3 * dS
    b31 = 0.125 * (v @ Sig @ v)
    b32 = (g3 @ (Sig ** 3) @ g3) / 12.0
    c2 = b4 + b31 + b32
    sign, logdet = torch.linalg.slogdet(H)
    assert float(sign.item()) > 0
    F = f + 0.5 * logdet - 0.5 * T * LOG2PI - c2
    g_z = torch.autograd.grad(f, zt, create_graph=True)[0]
    g_F_x = torch.autograd.grad(F, xt, retain_graph=True)[0]
    g_F_z = torch.autograd.grad(F, zt, retain_graph=True)[0]
    w = torch.linalg.solve(H.detach(), g_F_z.detach())
    imp = torch.autograd.grad(g_z, xt, grad_outputs=w)[0]
    return (g_F_x - imp).detach().numpy()


def torch_dense_lap2_grad_2d(Y: np.ndarray, raw: np.ndarray, family: str, dt: float, gauge: str, z_mode: np.ndarray) -> np.ndarray:
    T, M = Y.shape
    is_nb = family == "nb"
    logdt = math.log(dt)
    Yt = torch.tensor(Y, dtype=torch.float64)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    zt = torch.tensor(z_mode, dtype=torch.float64, requires_grad=True)

    if gauge == "pinf_orth":
        s1 = RC.RHO_MAX * torch.tanh(xt[0]); s2 = RC.RHO_MAX * torch.tanh(xt[1]); phi = xt[2]
        cp, sp = torch.cos(phi), torch.sin(phi)
        R = torch.stack([torch.stack([cp, -sp]), torch.stack([sp, cp])])
        A = torch.diag(torch.stack([s1, s2])) @ R
        Q = torch.diag(torch.stack([1.0 - s1 * s1, 1.0 - s2 * s2]))
        V0 = torch.eye(2, dtype=torch.float64)
        pos = 3
    else:
        th1, s1r, s2r, th2 = xt[0], xt[1], xt[2], xt[3]
        U = torch.stack([torch.stack([torch.cos(th1), -torch.sin(th1)]), torch.stack([torch.sin(th1), torch.cos(th1)])])
        V = torch.stack([torch.stack([torch.cos(th2), -torch.sin(th2)]), torch.stack([torch.sin(th2), torch.cos(th2)])])
        sig = torch.stack([RC.RHO_MAX * torch.tanh(s1r), RC.RHO_MAX * torch.tanh(s2r)])
        A = U @ torch.diag(sig) @ V.T
        Lq = torch.stack([torch.stack([torch.exp(xt[4]), torch.tensor(0.0, dtype=torch.float64)]),
                          torch.stack([xt[5], torch.exp(xt[6])])])
        Q = Lq @ Lq.T
        I4 = torch.eye(4, dtype=torch.float64)
        vecQ = Q.reshape(4)
        vecV0 = torch.linalg.solve(I4 - torch.kron(A, A), vecQ)
        V0 = 0.5 * (vecV0.reshape(2, 2) + vecV0.reshape(2, 2).T)
        pos = 7
    C = xt[pos:pos + 2 * M].reshape(M, 2)
    b = xt[pos + 2 * M:pos + 3 * M]
    r = torch.exp(xt[pos + 3 * M:pos + 4 * M]) if is_nb else None

    invQ = torch.linalg.inv(Q); invV0 = torch.linalg.inv(V0)
    _, logQ = torch.linalg.slogdet(Q); _, logV0 = torch.linalg.slogdet(V0)
    f = 0.5 * (2.0 * LOG2PI + logV0 + zt[0] @ invV0 @ zt[0])
    if T > 1:
        Res = zt[1:] - zt[:-1] @ A.T
        f = f + 0.5 * (T - 1) * (2.0 * LOG2PI + logQ) + 0.5 * torch.sum((Res @ invQ) * Res)
    loglam = logdt + zt @ C.T + b[None, :]
    nll, _, d2, d3, d4 = _torch_obs_d1234(Yt, loglam, is_nb, r[None, :] if is_nb else None)
    f = f + torch.sum(nll)

    H = torch.zeros((2 * T, 2 * T), dtype=torch.float64)
    H[:2, :2] = H[:2, :2] + invV0
    ATinvQA = A.T @ invQ @ A
    neg_invQA = -(invQ @ A)
    for t in range(T - 1):
        H[2 * t:2 * t + 2, 2 * t:2 * t + 2] = H[2 * t:2 * t + 2, 2 * t:2 * t + 2] + ATinvQA
        H[2 * (t + 1):2 * (t + 1) + 2, 2 * (t + 1):2 * (t + 1) + 2] = H[2 * (t + 1):2 * (t + 1) + 2, 2 * (t + 1):2 * (t + 1) + 2] + invQ
        H[2 * (t + 1):2 * (t + 1) + 2, 2 * t:2 * t + 2] = H[2 * (t + 1):2 * (t + 1) + 2, 2 * t:2 * t + 2] + neg_invQA
        H[2 * t:2 * t + 2, 2 * (t + 1):2 * (t + 1) + 2] = H[2 * t:2 * t + 2, 2 * (t + 1):2 * (t + 1) + 2] + neg_invQA.T
    for t in range(T):
        H[2 * t:2 * t + 2, 2 * t:2 * t + 2] = H[2 * t:2 * t + 2, 2 * t:2 * t + 2] + C.T @ (d2[t][:, None] * C)

    Sig = torch.linalg.inv(H)
    b4 = torch.tensor(0.0, dtype=torch.float64)
    v_parts = []
    for t in range(T):
        St = Sig[2 * t:2 * t + 2, 2 * t:2 * t + 2]
        stj = torch.einsum("ij,jk,ik->i", C, St, C)
        b4 = b4 - 0.125 * torch.sum(d4[t] * stj * stj)
        v_parts.append((d3[t] * stj) @ C)
    v = torch.cat(v_parts)
    b31 = 0.125 * (v @ Sig @ v)
    C_blk = torch.zeros((T * M, 2 * T), dtype=torch.float64)
    for t in range(T):
        C_blk[t * M:(t + 1) * M, 2 * t:2 * t + 2] = C
    Umat = C_blk @ Sig @ C_blk.T
    d3f = d3.reshape(-1)
    b32 = (d3f @ (Umat ** 3) @ d3f) / 12.0
    c2 = b4 + b31 + b32
    sign, logdet = torch.linalg.slogdet(H)
    assert float(sign.item()) > 0
    F = f + 0.5 * logdet - T * LOG2PI - c2
    g_z = torch.autograd.grad(f, zt, create_graph=True)[0]
    g_F_x = torch.autograd.grad(F, xt, retain_graph=True)[0]
    g_F_z = torch.autograd.grad(F, zt, retain_graph=True)[0]
    w = torch.linalg.solve(H.detach(), g_F_z.detach().reshape(-1)).reshape(T, 2)
    imp = torch.autograd.grad(g_z, xt, grad_outputs=w)[0]
    return (g_F_x - imp).detach().numpy()


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


# ---------------------------------------------------------------------------
# P0 Verification & Runtime Scaling Benchmark Suite
# ---------------------------------------------------------------------------

def run_p0_grad_verify() -> dict[str, Any]:
    rng = np.random.default_rng(RC.real2_seed("p0_grad_verify"))
    Y_syn = rng.poisson(0.9, size=(20, 3)).astype(np.float64)
    checks_1d = {}
    ok_1d = True
    for gauge in ("unit_pinf", "free_lyap"):
        for dt in (RC.DT_50MS, RC.DT_250MS):
            for fam in ("poisson", "nb"):
                mod = Model1DLap2Grad(Y_syn, fam, dt, gauge=gauge)
                x = np.zeros(mod.bounds.shape[0], dtype=np.float64)
                x[0] = RM1._alpha_from_A(0.72)
                pos = 1
                if gauge == "free_lyap":
                    x[1] = math.log(0.65); pos = 2
                x[pos:pos + 3] = [0.42, -0.31, 0.27]
                x[pos + 3:pos + 6] = [0.45, -0.20, 0.15]
                if fam == "nb":
                    x[pos + 6:pos + 9] = [math.log(1.6), math.log(3.8), math.log(0.8)]
                ev = mod.eval_obj_grad(x, order=2)
                gt = torch_dense_lap2_grad_1d(Y_syn, x, fam, dt, gauge, ev["z_mode"])
                fd = RM1._central_fd_grad(lambda z: mod.eval_obj_grad(z, order=2)["neg_ll"], x, mod.bounds, 1.0e-6)
                et = _rel_err(ev["grad_raw"], gt)
                ef = _rel_err(ev["grad_raw"], fd)
                ok_c = bool(et <= RC.P0_TORCH_REL_TOL and ef <= RC.P0_FD_REL_TOL)
                ok_1d = ok_1d and ok_c
                checks_1d[f"{gauge}_{fam}_dt{dt}"] = {"ok": ok_c, "rel_err_vs_torch": et, "rel_err_vs_fd": ef}

    checks_2d = {}
    ok_2d = True
    for gauge in ("pinf_orth", "free_lyap"):
        for fam in ("poisson", "nb"):
            mod2 = Model2DLap2Grad(Y_syn, fam, RC.DT_250MS, gauge=gauge)
            x2 = np.zeros(mod2.bounds.shape[0], dtype=np.float64)
            if gauge == "pinf_orth":
                x2[0] = RM1._alpha_from_A(0.75); x2[1] = RM1._alpha_from_A(0.45); x2[2] = 0.28
                pos = 3
            else:
                x2[0] = 0.35; x2[1] = RM1._alpha_from_A(0.72); x2[2] = RM1._alpha_from_A(0.42); x2[3] = -0.22
                x2[4] = math.log(0.55); x2[5] = 0.12; x2[6] = math.log(0.48)
                pos = 7
            x2[pos:pos + 6] = [0.38, -0.17, -0.26, 0.31, 0.22, 0.25]
            x2[pos + 6:pos + 9] = [0.40, -0.15, 0.22]
            if fam == "nb":
                x2[pos + 9:pos + 12] = [math.log(1.7), math.log(3.6), math.log(0.9)]
            ev2 = mod2.eval_obj_grad(x2, order=2)
            gt2 = torch_dense_lap2_grad_2d(Y_syn, x2, fam, RC.DT_250MS, gauge, ev2["z_mode"])
            fd2 = RM1._central_fd_grad(lambda z: mod2.eval_obj_grad(z, order=2)["neg_ll"], x2, mod2.bounds, 1.0e-6)
            et2 = _rel_err(ev2["grad_raw"], gt2)
            ef2 = _rel_err(ev2["grad_raw"], fd2)
            ok_c = bool(et2 <= RC.P0_TORCH_REL_TOL and ef2 <= RC.P0_FD_REL_TOL)
            ok_2d = ok_2d and ok_c
            checks_2d[f"{gauge}_{fam}"] = {"ok": ok_c, "rel_err_vs_torch": et2, "rel_err_vs_fd": ef2}

    # Regularization gradient check (G2/G3/G4/G5)
    reg_checks = {}
    ok_reg = True
    mod_r = Model2DLap2Grad(Y_syn, "nb", RC.DT_250MS, gauge="pinf_orth")
    xr = np.array([0.8, 0.5, 0.2, 0.35, -0.2, 0.1, 0.4, -0.3, 0.25, 0.2, -0.1, 0.0, math.log(1.2), math.log(4.5), math.log(0.7)])
    for rname in ("G2", "G3", "G4", "G5_T110"):
        rcfg = RC.PRIMARY_ARMS[rname]
        pr = mod_r.decode(xr)
        _, gp = RC.penalty_and_grad_2d(pr, mod_r.blocks, xr.size, rcfg)
        fdp = RM1._central_fd_grad(lambda z: RC.penalty_and_grad_2d(mod_r.decode(z), mod_r.blocks, z.size, rcfg)[0], xr, mod_r.bounds, 1.0e-6)
        ep = _rel_err(gp, fdp)
        ok_p = bool(ep <= RC.P0_REG_FD_TOL)
        ok_reg = ok_reg and ok_p
        reg_checks[rname] = {"ok": ok_p, "rel_err_vs_fd": ep}

    return {
        "all_ok": bool(ok_1d and ok_2d and ok_reg),
        "d1": {"ok": ok_1d, "checks": checks_1d},
        "d2": {"ok": ok_2d, "checks": checks_2d},
        "regularizers": {"ok": ok_reg, "checks": reg_checks},
    }


def run_p0_runtime_bench(T_list: tuple[int, ...] = (100, 440, 1760, 3520), M_list: tuple[int, ...] = (3, 8, 16)) -> dict[str, Any]:
    rng = np.random.default_rng(RC.real2_seed("p0_bench"))
    # Warm up JIT
    Yw = rng.poisson(1.2, size=(20, 3)).astype(np.float64)
    m1w = Model1DLap2Grad(Yw, "nb", 0.25); _ = m1w.eval_obj_grad(np.zeros(m1w.bounds.shape[0]), order=2)
    m2w = Model2DLap2Grad(Yw, "nb", 0.25); _ = m2w.eval_obj_grad(np.zeros(m2w.bounds.shape[0]), order=2)

    by_T = []
    for T in T_list:
        Y = rng.poisson(1.5, size=(T, 8)).astype(np.float64)
        for d in (1, 2):
            if d == 1:
                mod = Model1DLap2Grad(Y, "nb", 0.25)
                x = np.zeros(mod.bounds.shape[0]); x[0] = 0.8; x[1:9] = 0.2; x[9:17] = 0.4; x[17:25] = math.log(2.0)
            else:
                mod = Model2DLap2Grad(Y, "nb", 0.25)
                x = np.zeros(mod.bounds.shape[0]); x[0] = 0.8; x[1] = 0.4; x[2] = 0.1
                x[3:19] = 0.15; x[19:27] = 0.4; x[27:35] = math.log(2.0)
            _ = mod.eval_obj_grad(x, order=2)
            t0 = time.perf_counter()
            ev = mod.eval_obj_grad(x, order=2)
            dt_struct_ms = (time.perf_counter() - t0) * 1000.0
            dt_torch_ms = None
            if T <= 440:
                t0 = time.perf_counter()
                if d == 1:
                    _ = torch_dense_lap2_grad_1d(Y, x, "nb", 0.25, "unit_pinf", ev["z_mode"])
                else:
                    _ = torch_dense_lap2_grad_2d(Y, x, "nb", 0.25, "pinf_orth", ev["z_mode"])
                dt_torch_ms = (time.perf_counter() - t0) * 1000.0
            # Outer central FD cost estimate (measure 2 full coords to extrapolate accurately)
            t0 = time.perf_counter()
            if d == 1:
                m_fd = RM1.Model1DReal(Y, "nb", 0.25)
                zb = m_fd.eval_laplace(x, need_grad=False, need_lap2=True)["z_mode"]
                for i in (0, 1):
                    xp = x.copy(); xp[i] += 1e-5; xm = x.copy(); xm[i] -= 1e-5
                    _ = m_fd.eval_laplace(xp, need_grad=False, need_lap2=True, z_init_override=zb)
                    _ = m_fd.eval_laplace(xm, need_grad=False, need_lap2=True, z_init_override=zb)
            else:
                m_fd = RM1.Model2DPinf(Y, "nb", 0.25)
                zb = m_fd.eval_laplace(x, need_grad=False, need_lap2=True)["z_mode"]
                for i in (0, 1):
                    xp = x.copy(); xp[i] += 1e-5; xm = x.copy(); xm[i] -= 1e-5
                    _ = m_fd.eval_laplace(xp, need_grad=False, need_lap2=True, z_init_override=zb)
                    _ = m_fd.eval_laplace(xm, need_grad=False, need_lap2=True, z_init_override=zb)
            dt_fd_est_ms = (time.perf_counter() - t0) * 1000.0 * (float(x.size) / 2.0)
            by_T.append({
                "d": int(d), "T": int(T), "M": 8, "n_params": int(x.size),
                "structured_ms": dt_struct_ms,
                "torch_dense_ms": dt_torch_ms,
                "outer_fd_est_ms": dt_fd_est_ms,
                "speedup_vs_fd": float(dt_fd_est_ms / max(dt_struct_ms, 1.0e-9)),
            })

    by_M = []
    for M in M_list:
        Y = rng.poisson(1.5, size=(440, M)).astype(np.float64)
        mod = Model2DLap2Grad(Y, "nb", 0.25)
        x = np.zeros(mod.bounds.shape[0]); x[0] = 0.8; x[1] = 0.4; x[2] = 0.1
        x[3:3 + 2 * M] = 0.15; x[3 + 2 * M:3 + 3 * M] = 0.4; x[3 + 3 * M:] = math.log(2.0)
        _ = mod.eval_obj_grad(x, order=2)
        t0 = time.perf_counter()
        _ = mod.eval_obj_grad(x, order=2)
        dt_struct_ms = (time.perf_counter() - t0) * 1000.0
        m_fd = RM1.Model2DPinf(Y, "nb", 0.25)
        zb = m_fd.eval_laplace(x, need_grad=False, need_lap2=True)["z_mode"]
        t0 = time.perf_counter()
        for i in (0, 1):
            xp = x.copy(); xp[i] += 1e-5; xm = x.copy(); xm[i] -= 1e-5
            _ = m_fd.eval_laplace(xp, need_grad=False, need_lap2=True, z_init_override=zb)
            _ = m_fd.eval_laplace(xm, need_grad=False, need_lap2=True, z_init_override=zb)
        dt_fd_est_ms = (time.perf_counter() - t0) * 1000.0 * (float(x.size) / 2.0)
        by_M.append({
            "d": 2, "T": 440, "M": int(M), "n_params": int(x.size),
            "structured_ms": dt_struct_ms,
            "outer_fd_est_ms": dt_fd_est_ms,
            "speedup_vs_fd": float(dt_fd_est_ms / max(dt_struct_ms, 1.0e-9)),
        })
    return {"by_T": by_T, "by_M": by_M}

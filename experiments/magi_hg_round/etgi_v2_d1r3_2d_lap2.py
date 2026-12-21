"""Unified strictly contractive d=2 Exp-Poisson / Exp-NB engine for D1-R Phase 3.

Provides:
  - Exact analytic Laplace-1 gradient (incl. NB log_r terms + adjoint Lyapunov gradient)
  - Exact O(T) Sym^3(R^2) block-tridiagonal Laplace-2 Edgeworth correction (B4 + B31 + B32)
  - Dense O(T^2) Laplace-2 reference (for P3-R0 verification)
  - Exact closed-form moments (Poisson & NB) and deterministic Bootstrap PF causal NLL
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
from experiments.magi_hg_round import etgi_v2_d1r2_1d as M1
from experiments.magi_hg_round import etgi_v2_d1r2_2d as M2
from experiments.magi_hg_round import etgi_v2_d1r3_common as R3

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Layout & encoding for d=2 (Poisson or NB)
# ---------------------------------------------------------------------------

def build_layout_2d_gen(M: int, family: str) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    blocks, bnds = M2.build_layout_2d(M)
    if family == "nb":
        pos = int(bnds.shape[0])
        blocks = list(blocks) + [("log_r", pos, pos + M)]
        bnds = np.vstack([bnds, np.asarray([R3.LOG_R_BOUNDS] * M, dtype=np.float64)])
    return blocks, bnds


def encode_2d_gen(p: dict[str, Any], blocks, bounds) -> np.ndarray:
    x = np.empty(bounds.shape[0], dtype=np.float64)
    base_blocks = [(n, s, e) for n, s, e in blocks if n != "log_r"]
    base_end = max(e for _, _, e in base_blocks)
    x[:base_end] = M2.encode_2d(p, base_blocks, bounds[:base_end])
    for name, s, e in blocks:
        if name == "log_r":
            x[s:e] = np.log(np.maximum(np.asarray(p["r"], dtype=np.float64), 1.0e-30))
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def decode_2d_gen(raw: np.ndarray, M: int, blocks, family: str) -> dict[str, Any]:
    base_blocks = [(n, s, e) for n, s, e in blocks if n != "log_r"]
    base_end = max(e for _, _, e in base_blocks)
    p = M2.decode_2d(raw[:base_end], M, base_blocks)
    p["family"] = family
    p["r"] = None
    for name, s, e in blocks:
        if name == "log_r":
            p["r"] = np.exp(np.asarray(raw[s:e], dtype=np.float64))
    return p


def make_local_init_2d_gen(truth: dict[str, Any], blocks, bounds, seed_key) -> np.ndarray:
    rng = np.random.default_rng(R3.d1r3_seed("init2d_local", *seed_key))
    base_blocks = [(n, s, e) for n, s, e in blocks if n != "log_r"]
    base_end = max(e for _, _, e in base_blocks)
    x0 = np.empty(bounds.shape[0], dtype=np.float64)
    eps = lambda shape=(): np.clip(rng.standard_normal(shape), -2.0, 2.0)
    xb = encode_2d_gen(truth, blocks, bounds)
    x0[:base_end] = xb[:base_end]
    x0[0] += 0.12 * float(eps())
    x0[1] += 0.15 * float(eps())
    x0[2] += 0.15 * float(eps())
    x0[3] += 0.12 * float(eps())
    x0[4] += 0.10 * float(eps())
    x0[5] += 0.05 * float(eps())
    x0[6] += 0.10 * float(eps())
    for name, s, e in blocks:
        if name == "C_free":
            x0[s:e] += 0.12 * eps((e - s,))
        elif name == "b":
            x0[s:e] += 0.10 * eps((e - s,))
        elif name == "log_r":
            x0[s:e] = xb[s:e] + 0.15 * eps((e - s,))
    return np.clip(x0, bounds[:, 0], bounds[:, 1])


# ---------------------------------------------------------------------------
# Numba generalized 2x2 block-tridiagonal mode solver & O(T) Sym^3(R^2) Lap-2
# ---------------------------------------------------------------------------

@njit(cache=True)
def _eval_fgh_2d_gen(z, y, y_const, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r):
    T = z.shape[0]
    M = C.shape[0]
    g = np.zeros((T, 2), dtype=np.float64)
    Hdiag = np.zeros((T, 2, 2), dtype=np.float64)
    off = np.zeros((max(T - 1, 0), 2, 2), dtype=np.float64)
    d0 = z[0] - mu0
    f = 0.5 * (2.0 * LOG2PI + logV0 + float(np.dot(d0, invV0 @ d0)))
    g[0] += invV0 @ d0
    Hdiag[0] += invV0
    if T > 1:
        ATinvQA = A.T @ invQ @ A
        neg_invQA = -(invQ @ A)
        f += 0.5 * (T - 1) * (2.0 * LOG2PI + logQ)
        for t in range(T - 1):
            res = z[t + 1] - A @ z[t]
            ir = invQ @ res
            f += 0.5 * float(np.dot(res, ir))
            g[t + 1] += ir
            g[t] -= A.T @ ir
            Hdiag[t] += ATinvQA
            Hdiag[t + 1] += invQ
            off[t] = neg_invQA
    for t in range(T):
        z0, z1 = z[t, 0], z[t, 1]
        for j in range(M):
            c0, c1 = C[j, 0], C[j, 1]
            eta = c0 * z0 + c1 * z1 + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0, g, Hdiag, off
            ok, nll, d1, d2, _, _ = M1._obs_nll_derivs(y[t, j], logdt + eta, is_nb, r[j], log_r[j], y_const[t, j])
            if not ok:
                return False, 0.0, g, Hdiag, off
            f += nll
            g[t, 0] += c0 * d1
            g[t, 1] += c1 * d1
            Hdiag[t, 0, 0] += c0 * c0 * d2
            Hdiag[t, 0, 1] += c0 * c1 * d2
            Hdiag[t, 1, 0] += c0 * c1 * d2
            Hdiag[t, 1, 1] += c1 * c1 * d2
    return math.isfinite(f), f, g, Hdiag, off


@njit(cache=True)
def _eval_f_2d_gen(z, y, y_const, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r):
    T = z.shape[0]
    M = C.shape[0]
    d0 = z[0] - mu0
    f = 0.5 * (2.0 * LOG2PI + logV0 + float(np.dot(d0, invV0 @ d0)))
    if T > 1:
        f += 0.5 * (T - 1) * (2.0 * LOG2PI + logQ)
        for t in range(T - 1):
            res = z[t + 1] - A @ z[t]
            f += 0.5 * float(np.dot(res, invQ @ res))
    for t in range(T):
        z0, z1 = z[t, 0], z[t, 1]
        for j in range(M):
            eta = C[j, 0] * z0 + C[j, 1] * z1 + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0
            ok, nll, _, _, _, _ = M1._obs_nll_derivs(y[t, j], logdt + eta, is_nb, r[j], log_r[j], y_const[t, j])
            if not ok:
                return False, 0.0
            f += nll
    return math.isfinite(f), f


@njit(cache=True)
def _solve_mode_2d_gen(
    z_init, y, y_const, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r,
    max_iter, nd_err_tol, step_inf_tol, scaled_grad_tol, armijo_c1, max_bt,
):
    T = z_init.shape[0]
    z = z_init.copy()
    for it in range(max_iter):
        ok, obj, g, Hdiag, off = _eval_fgh_2d_gen(
            z, y, y_const, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r
        )
        if not ok:
            return False, 1, it, z, 0.0, 0.0, 0.0, 0.0, False, np.zeros((T, 2, 2)), np.zeros((max(T - 1, 0), 2, 2))
        spd, Ld, Ls = M2._block2_chol(Hdiag, off)
        if not spd:
            return False, 2, it, z, obj, 0.0, 0.0, 0.0, False, Ld, Ls
        dz = M2._block2_solve(Ld, Ls, -g)
        g_inf = 0.0; d_max = 1.0; step_inf = 0.0; nd2 = 0.0
        for t in range(T):
            for k in range(2):
                ag = abs(g[t, k]); g_inf = ag if ag > g_inf else g_inf
                ad = abs(Hdiag[t, k, k]); d_max = ad if ad > d_max else d_max
                ast = abs(dz[t, k]); step_inf = ast if ast > step_inf else step_inf
                nd2 += -g[t, k] * dz[t, k]
        nd2 = max(nd2, 0.0)
        nd_err = 0.5 * nd2
        scg = g_inf / d_max
        if nd_err <= nd_err_tol and step_inf <= step_inf_tol and scg <= scaled_grad_tol:
            return True, 0, it, z, obj, nd_err, step_inf, scg, True, Ld, Ls
        alpha = 1.0; acc = False; z_try = np.empty((T, 2), dtype=np.float64)
        for _ in range(max_bt):
            for t in range(T):
                z_try[t, 0] = z[t, 0] + alpha * dz[t, 0]
                z_try[t, 1] = z[t, 1] + alpha * dz[t, 1]
            okt, objt = _eval_f_2d_gen(
                z_try, y, y_const, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r
            )
            if okt and objt <= obj - armijo_c1 * alpha * nd2 + 1.0e-13 * max(1.0, abs(obj)):
                z = z_try.copy(); acc = True; break
            alpha *= 0.5
        if not acc:
            return False, 3, it, z, obj, nd_err, step_inf, scg, True, Ld, Ls
    ok, obj, g, Hdiag, off = _eval_fgh_2d_gen(
        z, y, y_const, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap, is_nb, r, log_r
    )
    if not ok:
        return False, 1, max_iter, z, 0.0, 0.0, 0.0, 0.0, False, np.zeros((T, 2, 2)), np.zeros((max(T - 1, 0), 2, 2))
    spd, Ld, Ls = M2._block2_chol(Hdiag, off)
    if not spd:
        return False, 2, max_iter, z, obj, 0.0, 0.0, 0.0, False, Ld, Ls
    dz = M2._block2_solve(Ld, Ls, -g)
    g_inf = 0.0; d_max = 1.0; step_inf = 0.0; nd2 = 0.0
    for t in range(T):
        for k in range(2):
            ag = abs(g[t, k]); g_inf = ag if ag > g_inf else g_inf
            ad = abs(Hdiag[t, k, k]); d_max = ad if ad > d_max else d_max
            ast = abs(dz[t, k]); step_inf = ast if ast > step_inf else step_inf
            nd2 += -g[t, k] * dz[t, k]
    nd_err = 0.5 * max(nd2, 0.0); scg = g_inf / d_max
    okc = nd_err <= nd_err_tol and step_inf <= step_inf_tol and scg <= scaled_grad_tol
    return okc, (0 if okc else 4), max_iter, z, obj, nd_err, step_inf, scg, True, Ld, Ls


@njit(cache=True)
def _sym3_apply_2d(m00, m01, m10, m11, x0, x1, x2, x3):
    """Apply M^{otimes 3} to Sym^3(R^2) vector (x000, x001, x011, x111)."""
    m00_2 = m00 * m00; m01_2 = m01 * m01
    m10_2 = m10 * m10; m11_2 = m11 * m11
    y0 = (m00_2 * m00) * x0 + 3.0 * (m00_2 * m01) * x1 + 3.0 * (m00 * m01_2) * x2 + (m01_2 * m01) * x3
    y1 = (m00_2 * m10) * x0 + (2.0 * m00 * m01 * m10 + m00_2 * m11) * x1 + (m01_2 * m10 + 2.0 * m00 * m01 * m11) * x2 + (m01_2 * m11) * x3
    y2 = (m00 * m10_2) * x0 + (m01 * m10_2 + 2.0 * m00 * m10 * m11) * x1 + (2.0 * m01 * m10 * m11 + m00 * m11_2) * x2 + (m01 * m11_2) * x3
    y3 = (m10_2 * m10) * x0 + 3.0 * (m10_2 * m11) * x1 + 3.0 * (m10 * m11_2) * x2 + (m11_2 * m11) * x3
    return y0, y1, y2, y3


@njit(cache=True)
def _traj_lap2_2d_numba(z, y, y_const, C, b, logdt, is_nb, r, log_r, Ld, Ls):
    """Exact O(T) Sym^3(R^2) Laplace-2 Edgeworth correction c2 = B4 + B31 + B32."""
    T = z.shape[0]
    M = C.shape[0]
    S, _ = M2._block2_takahashi(Ld, Ls)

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
            eta = c0 * z0 + c1 * z1 + b[j]
            ok, _, _, _, d3, d4 = M1._obs_nll_derivs(y[t, j], logdt + eta, is_nb, r[j], log_r[j], y_const[t, j])
            if not ok:
                return False, 0.0, 0.0, 0.0, 0.0
            stj = c0 * c0 * s00 + 2.0 * c0 * c1 * s01 + c1 * c1 * s11
            b4 -= 0.125 * d4 * stj * stj
            gs = d3 * stj
            v0 += gs * c0
            v1 += gs * c1
            t0 += d3 * c0 * c0 * c0
            t1 += d3 * c0 * c0 * c1
            t2 += d3 * c0 * c1 * c1
            t3 += d3 * c1 * c1 * c1
        v[t, 0] = v0; v[t, 1] = v1
        T3[t, 0] = t0; T3[t, 1] = t1; T3[t, 2] = t2; T3[t, 3] = t3

    # B31 = 1/8 * ||L^-1 v||^2 via block forward substitution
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

    # B32 = 1/12 * sum_t <S_t^{otimes 3}(T3_t + 2 A_t), T3_t> with A_t = (-K_{t-1})^{otimes 3}(A_{t-1} + T3_{t-1})
    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0
    b32 = 0.0
    for t in range(T):
        if t > 0:
            da = Ld[t - 1, 0, 0]; db = Ld[t - 1, 1, 0]; dc = Ld[t - 1, 1, 1]
            ia, ib, ic, id_ = M2._inv2(da, 0.0, db, dc)
            l00 = Ls[t - 1, 0, 0]; l01 = Ls[t - 1, 0, 1]
            l10 = Ls[t - 1, 1, 0]; l11 = Ls[t - 1, 1, 1]
            # M = -K_{t-1} = -(Ls[t-1] @ inv(Ld[t-1]))
            m00 = -(l00 * ia + l01 * ic)
            m01 = -(l00 * ib + l01 * id_)
            m10 = -(l10 * ia + l11 * ic)
            m11 = -(l10 * ib + l11 * id_)
            a0, a1, a2, a3 = _sym3_apply_2d(
                m00, m01, m10, m11,
                a0 + T3[t - 1, 0], a1 + T3[t - 1, 1], a2 + T3[t - 1, 2], a3 + T3[t - 1, 3],
            )
        t0 = T3[t, 0]; t1 = T3[t, 1]; t2 = T3[t, 2]; t3 = T3[t, 3]
        w0, w1, w2, w3 = _sym3_apply_2d(
            S[t, 0, 0], S[t, 0, 1], S[t, 1, 0], S[t, 1, 1],
            t0 + 2.0 * a0, t1 + 2.0 * a1, t2 + 2.0 * a2, t3 + 2.0 * a3,
        )
        b32 += w0 * t0 + 3.0 * w1 * t1 + 3.0 * w2 * t2 + w3 * t3
    b32 /= 12.0
    c2 = b4 + b31 + b32
    return math.isfinite(c2), c2, b4, b31, b32


def laplace2_2d_dense_ref(
    z: np.ndarray, y: np.ndarray, A: np.ndarray, Q: np.ndarray, mu0: np.ndarray, V0: np.ndarray,
    C: np.ndarray, b: np.ndarray, family: str, r: np.ndarray | None,
) -> dict[str, float]:
    """Exact O(T^2) dense np.linalg.inv(H) reference for P3-R0 verification."""
    T, M = y.shape
    is_nb = family == "nb"
    rv = np.ones(M, dtype=np.float64) if not is_nb else np.asarray(r, dtype=np.float64)
    lrv = np.log(rv)
    yc = M1._y_const_arr(y[None, :, :], is_nb, rv)[0]
    invQ = np.ascontiguousarray(np.linalg.inv(Q))
    invV0 = np.ascontiguousarray(np.linalg.inv(V0))
    _, logQ = np.linalg.slogdet(Q)
    _, logV0 = np.linalg.slogdet(V0)
    ok, _, _, Hdiag, off = _eval_fgh_2d_gen(
        np.ascontiguousarray(z), np.ascontiguousarray(y), yc,
        np.ascontiguousarray(A), invQ, float(logQ), np.ascontiguousarray(mu0), invV0, float(logV0),
        np.ascontiguousarray(C), np.ascontiguousarray(b), R3.LOGDT, R3.ETA_EXP_CAP, is_nb, rv, lrv,
    )
    if not ok:
        raise RuntimeError("dense 2d ref eval failed")
    H = np.zeros((2 * T, 2 * T), dtype=np.float64)
    for t in range(T):
        H[2 * t:2 * t + 2, 2 * t:2 * t + 2] = Hdiag[t]
        if t < T - 1:
            H[2 * (t + 1):2 * (t + 1) + 2, 2 * t:2 * t + 2] = off[t]
            H[2 * t:2 * t + 2, 2 * (t + 1):2 * (t + 1) + 2] = off[t].T
    Sig = np.linalg.inv(H)
    g3 = np.zeros((T, M), dtype=np.float64)
    g4 = np.zeros((T, M), dtype=np.float64)
    for t in range(T):
        for j in range(M):
            eta = float(C[j] @ z[t] + b[j])
            _, _, _, _, d3, d4 = M1._obs_nll_derivs(y[t, j], R3.LOGDT + eta, is_nb, rv[j], lrv[j], yc[t, j])
            g3[t, j] = d3
            g4[t, j] = d4
    b4 = 0.0
    v = np.zeros(2 * T, dtype=np.float64)
    for t in range(T):
        St = Sig[2 * t:2 * t + 2, 2 * t:2 * t + 2]
        for j in range(M):
            stj = float(C[j] @ St @ C[j])
            b4 -= 0.125 * g4[t, j] * stj * stj
            v[2 * t:2 * t + 2] += g3[t, j] * stj * C[j]
    b31 = 0.125 * float(v @ Sig @ v)
    # Build full (T*M) pairwise bilinear matrix U[(t,j), (s,k)] = c_j^T Sig_{t,s} c_k
    C_blk = np.zeros((T * M, 2 * T), dtype=np.float64)
    for t in range(T):
        C_blk[t * M:(t + 1) * M, 2 * t:2 * t + 2] = C
    U = C_blk @ Sig @ C_blk.T
    g3f = g3.reshape(-1)
    b32 = float((g3f @ (U ** 3) @ g3f) / 12.0)
    return {"c2": b4 + b31 + b32, "b4": b4, "b31": b31, "b32": b32}


# ---------------------------------------------------------------------------
# Unified Model2DPhase3 class
# ---------------------------------------------------------------------------

class Model2DPhase3:
    def __init__(self, Y: np.ndarray, family: str) -> None:
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim == 2:
            Ya = Ya[None, :, :]
        self.Y = np.ascontiguousarray(Ya)
        self.N, self.T, self.M = self.Y.shape
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = build_layout_2d_gen(self.M, self.family)
        self._warm_z: np.ndarray | None = None

    def _unpack_r(self, p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_nb:
            rv = np.ones(self.M, dtype=np.float64)
            return rv, np.zeros(self.M, dtype=np.float64), self.y_lf
        rv = np.ascontiguousarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        yc = np.ascontiguousarray(self.y_lf + gammaln(rv)[None, None, :] - gammaln(self.Y + rv[None, None, :]))
        return rv, lrv, yc

    def eval_laplace(
        self,
        raw: np.ndarray,
        need_grad: bool = True,
        need_lap2: bool = False,
        warm: bool = False,
        z_init_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        p = decode_2d_gen(raw, self.M, self.blocks, self.family)
        A, Q, mu0, V0, C, b = p["A"], p["Q"], p["mu0"], p["V0"], p["C"], p["b"]
        sQ, logQ = np.linalg.slogdet(Q)
        sV, logV0 = np.linalg.slogdet(V0)
        if sQ <= 0 or sV <= 0:
            raise RuntimeError("non-SPD Q or V0 in d=2")
        invQ = np.ascontiguousarray(np.linalg.inv(Q))
        invV0 = np.ascontiguousarray(np.linalg.inv(V0))
        A_c = np.ascontiguousarray(A); mu0_c = np.ascontiguousarray(mu0)
        C_c = np.ascontiguousarray(C); b_c = np.ascontiguousarray(b)
        rv, lrv, yc = self._unpack_r(p)
        psi_r = digamma(rv) if self.is_nb else np.zeros(self.M)

        tot_f = tot_ld = tot_c2 = tot_b4 = tot_b31 = tot_b32 = 0.0
        G_A = np.zeros((2, 2)); G_Q = np.zeros((2, 2)); G_V0 = np.zeros((2, 2))
        G_C = np.zeros((self.M, 2)); G_b = np.zeros(self.M); G_logr = np.zeros(self.M)
        z_modes = np.empty((self.N, self.T, 2), dtype=np.float64)
        L_factors = []
        max_nd = max_st = max_sg = 0.0
        T = self.T

        for n in range(self.N):
            if z_init_override is not None:
                zi = np.ascontiguousarray(z_init_override[n], dtype=np.float64)
            elif warm and self._warm_z is not None:
                zi = np.ascontiguousarray(self._warm_z[n], dtype=np.float64)
            else:
                zi = np.zeros((T, 2), dtype=np.float64)
            ok, rc, nit, zn, fn, nde, sti, scg, spd, Ld, Ls = _solve_mode_2d_gen(
                zi, self.Y[n], yc[n], A_c, invQ, float(logQ), mu0_c, invV0, float(logV0),
                C_c, b_c, R3.LOGDT, R3.ETA_EXP_CAP, self.is_nb, rv, lrv,
                R3.MODE_MAX_ITER, R3.MODE_NEWTON_DEC_ERR_TOL, R3.MODE_STEP_INF_TOL,
                R3.MODE_SCALED_GRAD_INF_TOL, R3.MODE_ARMIJO_C1, R3.MODE_MAX_BACKTRACKS,
            )
            if not ok or not spd:
                raise RuntimeError(f"d=2 mode cert failed n={n} rc={rc} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
            z_modes[n] = zn
            L_factors.append((Ld, Ls))
            max_nd = max(max_nd, float(nde)); max_st = max(max_st, float(sti)); max_sg = max(max_sg, float(scg))
            tot_f += float(fn)
            tot_ld += 2.0 * float(np.sum(np.log(Ld[:, 0, 0]) + np.log(Ld[:, 1, 1])))

            if need_grad:
                S, Roff = M2._block2_takahashi(Ld, Ls)
                S_sum0 = np.sum(S[:T - 1], axis=0) if T > 1 else np.zeros((2, 2))
                S_sum1 = np.sum(S[1:], axis=0) if T > 1 else np.zeros((2, 2))
                R_sum = np.sum(Roff, axis=0) if T > 1 else np.zeros((2, 2))

                r0 = zn[0] - mu0
                ir0 = invV0 @ r0
                G_V0 += 0.5 * (invV0 - np.outer(ir0, ir0)) - 0.5 * (invV0 @ S[0] @ invV0)
                if T > 1:
                    Res = zn[1:] - zn[:-1] @ A.T
                    G_A -= (invQ @ Res.T) @ zn[:-1]
                    G_A += invQ @ (A @ S_sum0 - R_sum)
                    Sres = Res.T @ Res
                    G_Q += 0.5 * ((T - 1) * invQ - invQ @ Sres @ invQ)
                    G_Q += 0.5 * (-invQ @ S_sum1 @ invQ - invQ @ (A @ S_sum0 @ A.T) @ invQ
                                  + invQ @ (R_sum @ A.T + A @ R_sum.T) @ invQ)

                eta = zn @ C.T + b[None, :]
                loglam = R3.LOGDT + eta
                Adiag = np.einsum("ij,tjk,ik->ti", C, S, C)  # (T, M)
                if not self.is_nb:
                    d1 = np.exp(loglam) - self.Y[n]
                    d2 = np.exp(loglam)
                    d3 = d2
                else:
                    diff = loglam - lrv[None, :]
                    from scipy.special import expit
                    p_nb = expit(diff)
                    q_nb = 1.0 - p_nb
                    log_q = -np.logaddexp(0.0, diff)
                    yr = self.Y[n] + rv[None, :]
                    d1 = yr * p_nb - self.Y[n]
                    d2 = yr * (p_nb * q_nb)
                    d3 = d2 * (1.0 - 2.0 * p_nb)
                    psi_yr = digamma(yr)
                    G_logr += np.sum(
                        rv[None, :] * (psi_r[None, :] - psi_yr - log_q) + self.Y[n] * q_nb - rv[None, :] * p_nb,
                        axis=0,
                    )
                    d1_dlogr = p_nb * (rv[None, :] - yr * q_nb)
                    d2_dlogr = (p_nb * q_nb) * (rv[None, :] - yr * (1.0 - 2.0 * p_nb))
                    G_logr += 0.5 * np.sum(Adiag * d2_dlogr, axis=0)

                G_C += d1.T @ zn
                G_b += np.sum(d1, axis=0)
                for t in range(T):
                    G_C += d2[t][:, None] * (C @ S[t])
                G_C += (0.5 * Adiag * d3).T @ zn
                G_b += 0.5 * np.sum(Adiag * d3, axis=0)
                ell_z = (0.5 * Adiag * d3) @ C

                w = M2._block2_solve(Ld, Ls, np.ascontiguousarray(ell_z))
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

            if need_lap2:
                ok2, c2n, b4n, b31n, b32n = _traj_lap2_2d_numba(
                    zn, self.Y[n], yc[n], C_c, b_c, R3.LOGDT, self.is_nb, rv, lrv, Ld, Ls
                )
                if not ok2 or abs(c2n) > R3.LAP2_ABS_CORR_CAP:
                    raise RuntimeError(f"d=2 laplace2 out of range: ok={ok2} c2={c2n}")
                tot_c2 += float(c2n); tot_b4 += float(b4n); tot_b31 += float(b31n); tot_b32 += float(b32n)

        if warm and z_init_override is None:
            self._warm_z = z_modes.copy()

        ll_lap1 = -(tot_f + 0.5 * tot_ld - float(self.N * T) * LOG2PI)
        ll_lap2 = ll_lap1 + tot_c2 if need_lap2 else None

        grad_raw = None
        if need_grad:
            G_V0_sym = 0.5 * (G_V0 + G_V0.T)
            W = M2.solve_lyap_2x2(A.T, G_V0_sym)
            W = 0.5 * (W + W.T)
            G_Q = 0.5 * (G_Q + G_Q.T) + W
            G_A = G_A + 2.0 * (W @ A @ V0)
            U, V, _ = p["U"], p["V"], p["sig"]
            s1, s2 = p["s_raw"]
            J = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
            M_svd = U.T @ G_A @ V
            Lq = p["Lq"]
            G_L = 2.0 * (G_Q @ Lq)
            grad_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
            grad_raw[0] = float(np.sum(G_A * (J @ A)))
            grad_raw[1] = float(M_svd[0, 0]) * R3.RHO_MAX * (1.0 - math.tanh(s1) ** 2)
            grad_raw[2] = float(M_svd[1, 1]) * R3.RHO_MAX * (1.0 - math.tanh(s2) ** 2)
            grad_raw[3] = float(np.sum(G_A * (-(A @ J))))
            grad_raw[4] = G_L[0, 0] * Lq[0, 0]
            grad_raw[5] = G_L[1, 0]
            grad_raw[6] = G_L[1, 1] * Lq[1, 1]
            for name, s, e in self.blocks:
                if name == "C_free":
                    grad_raw[s:e] = G_C[2:].reshape(-1)
                elif name == "b":
                    grad_raw[s:e] = G_b
                elif name == "log_r":
                    grad_raw[s:e] = G_logr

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


def fit_2d_engine(Y: np.ndarray, family: str, engine: str, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = Model2DPhase3(Y, family)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])

    if engine in ("lap1_2d", "lap1_2d_nb"):
        def fg(x):
            try:
                ev = mod.eval_laplace(x, need_grad=True, need_lap2=False, warm=True)
                return -ev["ll_lap1"], ev["grad_raw"]
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                       options={"maxiter": R3.OPT_MAXITER, "ftol": R3.OPT_FTOL, "gtol": R3.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=True, need_lap2=True, warm=False)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        return {
            "engine": engine, "ok": bool(evf["mode_cert"]["cert_ok"]),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit), "raw_final": xf,
            "log_marg_lik_final": float(evf["ll_lap1"]), "c2_at_final": float(evf["c2"]),
            "b4": float(evf["b4"]), "b31": float(evf["b31"]), "b32": float(evf["b32"]),
            "projected_grad_inf": L1.projected_grad_inf(evf["grad_raw"], xf, mod.bounds),
            "mode_cert": evf["mode_cert"], "params": evf["params"],
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    if engine in ("lap2_2d", "lap2_2d_nb"):
        eps = 1.0e-5
        bounds = mod.bounds
        def fg2(x):
            try:
                ev0 = mod.eval_laplace(x, need_grad=False, need_lap2=True, warm=True)
                fv = -ev0["ll_lap2"]
                if not math.isfinite(fv):
                    return 1.0e300, np.zeros_like(x)
                z_base = ev0["z_modes"]
                gv = np.empty_like(x)
                for i in range(x.size):
                    lo, hi = bounds[i, 0], bounds[i, 1]
                    if x[i] + eps <= hi and x[i] - eps >= lo:
                        xp = x.copy(); xp[i] += eps
                        xm = x.copy(); xm[i] -= eps
                        fp = -mod.eval_laplace(xp, need_grad=False, need_lap2=True, warm=False, z_init_override=z_base)["ll_lap2"]
                        fm = -mod.eval_laplace(xm, need_grad=False, need_lap2=True, warm=False, z_init_override=z_base)["ll_lap2"]
                        gv[i] = (fp - fm) / (2.0 * eps)
                    elif x[i] + eps <= hi:
                        xp = x.copy(); xp[i] += eps
                        fp = -mod.eval_laplace(xp, need_grad=False, need_lap2=True, warm=False, z_init_override=z_base)["ll_lap2"]
                        gv[i] = (fp - fv) / eps
                    else:
                        xm = x.copy(); xm[i] -= eps
                        fm = -mod.eval_laplace(xm, need_grad=False, need_lap2=True, warm=False, z_init_override=z_base)["ll_lap2"]
                        gv[i] = (fv - fm) / eps
                if not np.isfinite(gv).all():
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)

        res = minimize(fg2, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": 150, "ftol": 1.0e-12, "gtol": 1.0e-5, "maxcor": 25})
        xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=False, need_lap2=True, warm=False)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        return {
            "engine": engine, "ok": bool(evf["mode_cert"]["cert_ok"] and math.isfinite(evf["ll_lap2"])),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit), "raw_final": xf,
            "log_marg_lik_final": float(evf["ll_lap2"]), "ll_lap1_at_final": float(evf["ll_lap1"]),
            "c2_at_final": float(evf["c2"]), "b4": float(evf["b4"]), "b31": float(evf["b31"]), "b32": float(evf["b32"]),
            "mode_cert": evf["mode_cert"], "params": evf["params"],
            "runtime_seconds": float(time.perf_counter() - t0),
        }
    raise ValueError(f"unknown 2d engine: {engine}")


# ---------------------------------------------------------------------------
# Closed-form moments & deterministic Bootstrap PF causal NLL (Poisson / NB)
# ---------------------------------------------------------------------------

def exact_moments_2d_gen(p: dict[str, Any], family: str, dt: float = R3.DT, lags: tuple[int, ...] = R3.LAGS) -> dict[str, Any]:
    mom = M2.exact_moments_2d(p, dt=dt, lags=lags)
    if family == "nb":
        P = np.asarray(p["V0"], dtype=np.float64)
        C = np.asarray(p["C"], dtype=np.float64)
        r = np.asarray(p["r"], dtype=np.float64)
        mu = mom["stat_mean"]
        diag_cp = np.diag(C @ P @ C.T)
        cov0 = mom["stat_cov"] + np.diag((mu * mu) * np.exp(diag_cp) / r)
        mom["stat_cov"] = cov0
        mom["stat_var"] = np.diag(cov0).copy()
    return mom


def eval_smc_causal_nll_2d_gen(
    Y_test: np.ndarray, p: dict[str, Any], family: str, seed_key: tuple[Any, ...], n_particles: int = R3.SMC_PARTICLES
) -> float:
    if family == "poisson":
        return M2.eval_smc_causal_nll_2d(Y_test, p, seed_key, n_particles=n_particles)
    Y = np.asarray(Y_test, dtype=np.float64)
    if Y.ndim == 3:
        Y = Y[0]
    T, M = Y.shape
    rng = np.random.default_rng(R3.d1r3_seed("smc2d_nb", *seed_key))
    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    V0 = np.asarray(p["V0"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    r = np.asarray(p["r"], dtype=np.float64)
    lrv = np.log(r)
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    Lv0 = np.linalg.cholesky(0.5 * (V0 + V0.T))
    y_c = np.sum(gammaln(Y + 1.0) + gammaln(r)[None, :] - gammaln(Y + r[None, :]), axis=1)
    Z = rng.standard_normal((n_particles, 2)) @ Lv0.T
    ll = 0.0
    for t in range(T):
        if t > 0:
            Z = Z @ A.T + rng.standard_normal((n_particles, 2)) @ Lq.T
        eta = np.minimum(Z @ C.T + b[None, :], R3.ETA_EXP_CAP)
        diff = R3.LOGDT + eta - lrv[None, :]
        log_p = -np.logaddexp(0.0, -diff)
        log_q = -np.logaddexp(0.0, diff)
        lw = np.sum(Y[t][None, :] * log_p + r[None, :] * log_q, axis=1) - y_c[t]
        mx = float(np.max(lw))
        w = np.exp(lw - mx)
        s = float(np.sum(w))
        ll += mx + math.log(max(s, 1.0e-300) / float(n_particles))
        w /= max(s, 1.0e-300)
        u0 = rng.random() / float(n_particles)
        cdf = np.cumsum(w)
        pts = u0 + np.arange(n_particles, dtype=np.float64) / float(n_particles)
        idx = np.clip(np.searchsorted(cdf, pts), 0, n_particles - 1)
        Z = Z[idx]
    return float(-ll / float(T * M))

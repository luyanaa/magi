"""Strictly contractive d=2 Exp-Poisson Laplace-1, Laplace-IS, and SMC engine."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from experiments.magi_hg_round import etgi_v2_d1r2_common as R2

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# 2x2 Lyapunov & strictly contractive SVD parameterization of A
# ---------------------------------------------------------------------------

def solve_lyap_2x2(A: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Exact 3x3 linear solve for symmetric P satisfying P - A P A^T = Q."""
    a, b = float(A[0, 0]), float(A[0, 1])
    c, d = float(A[1, 0]), float(A[1, 1])
    M = np.array([
        [1.0 - a * a, -2.0 * a * b, -b * b],
        [-a * c, 1.0 - (a * d + b * c), -b * d],
        [-c * c, -2.0 * c * d, 1.0 - d * d],
    ], dtype=np.float64)
    rhs = np.array([float(Q[0, 0]), float(Q[0, 1]), float(Q[1, 1])], dtype=np.float64)
    p00, p01, p11 = np.linalg.solve(M, rhs)
    return np.array([[p00, p01], [p01, p11]], dtype=np.float64)


def _rot2(th: float) -> np.ndarray:
    ct, st = math.cos(th), math.sin(th)
    return np.array([[ct, -st], [st, ct]], dtype=np.float64)


def build_layout_2d(M: int) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    blocks = [
        ("theta1", 0, 1),
        ("s1", 1, 2),
        ("s2", 2, 3),
        ("theta2", 3, 4),
        ("q_chol", 4, 7),  # log_l00, l10_raw, log_l11
    ]
    bnds = [
        (-math.pi, math.pi),
        (-3.5, 3.5),
        (-3.5, 3.5),
        (-math.pi, math.pi),
        (math.log(0.01), math.log(5.0)),
        (-5.0, 5.0),
        (math.log(0.01), math.log(5.0)),
    ]
    pos = 7
    if M > 2:
        k = 2 * (M - 2)
        blocks.append(("C_free", pos, pos + k))
        bnds.extend([R2.C_FREE_BOUNDS] * k)
        pos += k
    blocks.append(("b", pos, pos + M))
    bnds.extend([R2.B_BOUNDS] * M)
    return blocks, np.asarray(bnds, dtype=np.float64)


def encode_2d(p: dict[str, Any], blocks, bounds) -> np.ndarray:
    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    U, sv, Vt = np.linalg.svd(A)
    # Ensure det(U) == det(V) == +1 (proper rotations)
    if np.linalg.det(U) < 0:
        U[:, 1] = -U[:, 1]
        sv[1] = -sv[1]
    if np.linalg.det(Vt) < 0:
        Vt[1, :] = -Vt[1, :]
        sv[1] = -sv[1]
    V = Vt.T
    th1 = math.atan2(U[1, 0], U[0, 0])
    th2 = math.atan2(V[1, 0], V[0, 0])
    s1 = math.atanh(max(min(sv[0] / R2.RHO_MAX, 1.0 - 1e-10), -1.0 + 1e-10))
    s2 = math.atanh(max(min(sv[1] / R2.RHO_MAX, 1.0 - 1e-10), -1.0 + 1e-10))
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    x = np.empty(bounds.shape[0], dtype=np.float64)
    x[0] = th1; x[1] = s1; x[2] = s2; x[3] = th2
    x[4] = math.log(Lq[0, 0]); x[5] = Lq[1, 0]; x[6] = math.log(Lq[1, 1])
    for name, s, e in blocks:
        if name == "C_free":
            x[s:e] = np.asarray(p["C"], dtype=np.float64)[2:].reshape(-1)
        elif name == "b":
            x[s:e] = np.asarray(p["b"], dtype=np.float64)
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def decode_2d(raw: np.ndarray, M: int, blocks) -> dict[str, Any]:
    x = np.asarray(raw, dtype=np.float64)
    th1, s1, s2, th2 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    U = _rot2(th1)
    V = _rot2(th2)
    sig = np.array([R2.RHO_MAX * math.tanh(s1), R2.RHO_MAX * math.tanh(s2)], dtype=np.float64)
    A = U @ np.diag(sig) @ V.T
    l00 = math.exp(float(x[4])); l10 = float(x[5]); l11 = math.exp(float(x[6]))
    Lq = np.array([[l00, 0.0], [l10, l11]], dtype=np.float64)
    Q = Lq @ Lq.T
    Q = 0.5 * (Q + Q.T)
    V0 = solve_lyap_2x2(A, Q)
    V0 = 0.5 * (V0 + V0.T)
    C = np.zeros((M, 2), dtype=np.float64)
    C[0, 0] = 1.0; C[1, 1] = 1.0
    b = np.zeros(M, dtype=np.float64)
    for name, s, e in blocks:
        if name == "C_free":
            C[2:] = x[s:e].reshape(M - 2, 2)
        elif name == "b":
            b[:] = x[s:e]
    return {
        "A": A, "Q": Q, "mu0": np.zeros(2, dtype=np.float64), "V0": V0,
        "C": C, "b": b, "U": U, "V": V, "sig": sig, "s_raw": (s1, s2), "Lq": Lq,
    }


def make_local_init_2d(truth: dict[str, Any], blocks, bounds, seed_key) -> np.ndarray:
    rng = np.random.default_rng(R2.d1r2_seed("init2d_local", *seed_key))
    eps = lambda shape=(): np.clip(rng.standard_normal(shape), -2.0, 2.0)
    x0 = encode_2d(truth, blocks, bounds)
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
    return np.clip(x0, bounds[:, 0], bounds[:, 1])


# ---------------------------------------------------------------------------
# Numba 2x2 block-tridiagonal SPD Cholesky, solve, Takahashi inverse
# ---------------------------------------------------------------------------

@njit(cache=True)
def _chol2(M):
    """2x2 SPD Cholesky: returns (ok, l00, l10, l11)."""
    a = M[0, 0]
    if a <= 0.0 or not math.isfinite(a):
        return False, 0.0, 0.0, 0.0
    l00 = math.sqrt(a)
    l10 = M[1, 0] / l00
    rem = M[1, 1] - l10 * l10
    if rem <= 0.0 or not math.isfinite(rem):
        return False, 0.0, 0.0, 0.0
    return True, l00, l10, math.sqrt(rem)


@njit(cache=True)
def _inv2(a, b, c, d):
    det = a * d - b * c
    invd = 1.0 / det
    return d * invd, -b * invd, -c * invd, a * invd


@njit(cache=True)
def _block2_chol(Hdiag, off):
    """Exact 2x2 block tridiagonal Cholesky: Hdiag (T,2,2), off (T-1,2,2) where off[t]=H_{t+1,t}."""
    T = Hdiag.shape[0]
    Ld = np.zeros((T, 2, 2), dtype=np.float64)
    Ls = np.zeros((max(T - 1, 0), 2, 2), dtype=np.float64)
    ok, l00, l10, l11 = _chol2(Hdiag[0])
    if not ok:
        return False, Ld, Ls
    Ld[0, 0, 0] = l00; Ld[0, 1, 0] = l10; Ld[0, 1, 1] = l11
    for t in range(T - 1):
        # Ls[t] = off[t] @ Ld[t]^{-T}
        a = Ld[t, 0, 0]; b = Ld[t, 1, 0]; c = Ld[t, 1, 1]
        # Solve row-wise: r @ [[a, b], [0, c]] = off[t, i, :]
        for i in range(2):
            v0 = off[t, i, 0] / a
            v1 = (off[t, i, 1] - b * v0) / c
            Ls[t, i, 0] = v0; Ls[t, i, 1] = v1
        # Schur complement Hdiag[t+1] - Ls[t] @ Ls[t]^T
        S = np.empty((2, 2), dtype=np.float64)
        S[0, 0] = Hdiag[t + 1, 0, 0] - (Ls[t, 0, 0] * Ls[t, 0, 0] + Ls[t, 0, 1] * Ls[t, 0, 1])
        S[1, 0] = Hdiag[t + 1, 1, 0] - (Ls[t, 1, 0] * Ls[t, 0, 0] + Ls[t, 1, 1] * Ls[t, 0, 1])
        S[0, 1] = S[1, 0]
        S[1, 1] = Hdiag[t + 1, 1, 1] - (Ls[t, 1, 0] * Ls[t, 1, 0] + Ls[t, 1, 1] * Ls[t, 1, 1])
        ok, l00, l10, l11 = _chol2(S)
        if not ok:
            return False, Ld, Ls
        Ld[t + 1, 0, 0] = l00; Ld[t + 1, 1, 0] = l10; Ld[t + 1, 1, 1] = l11
    return True, Ld, Ls


@njit(cache=True)
def _block2_solve(Ld, Ls, rhs):
    T = Ld.shape[0]
    y = np.empty((T, 2), dtype=np.float64)
    # Forward L y = rhs
    a = Ld[0, 0, 0]; b = Ld[0, 1, 0]; c = Ld[0, 1, 1]
    y[0, 0] = rhs[0, 0] / a
    y[0, 1] = (rhs[0, 1] - b * y[0, 0]) / c
    for t in range(1, T):
        r0 = rhs[t, 0] - (Ls[t - 1, 0, 0] * y[t - 1, 0] + Ls[t - 1, 0, 1] * y[t - 1, 1])
        r1 = rhs[t, 1] - (Ls[t - 1, 1, 0] * y[t - 1, 0] + Ls[t - 1, 1, 1] * y[t - 1, 1])
        a = Ld[t, 0, 0]; b = Ld[t, 1, 0]; c = Ld[t, 1, 1]
        y[t, 0] = r0 / a
        y[t, 1] = (r1 - b * y[t, 0]) / c
    # Backward L^T x = y
    x = np.empty((T, 2), dtype=np.float64)
    a = Ld[T - 1, 0, 0]; b = Ld[T - 1, 1, 0]; c = Ld[T - 1, 1, 1]
    x[T - 1, 1] = y[T - 1, 1] / c
    x[T - 1, 0] = (y[T - 1, 0] - b * x[T - 1, 1]) / a
    for t in range(T - 2, -1, -1):
        r0 = y[t, 0] - (Ls[t, 0, 0] * x[t + 1, 0] + Ls[t, 1, 0] * x[t + 1, 1])
        r1 = y[t, 1] - (Ls[t, 0, 1] * x[t + 1, 0] + Ls[t, 1, 1] * x[t + 1, 1])
        a = Ld[t, 0, 0]; b = Ld[t, 1, 0]; c = Ld[t, 1, 1]
        x[t, 1] = r1 / c
        x[t, 0] = (r0 - b * x[t, 1]) / a
    return x


@njit(cache=True)
def _block2_backsolve_lt(Ld, Ls, eps):
    T = Ld.shape[0]
    x = np.empty((T, 2), dtype=np.float64)
    a = Ld[T - 1, 0, 0]; b = Ld[T - 1, 1, 0]; c = Ld[T - 1, 1, 1]
    x[T - 1, 1] = eps[T - 1, 1] / c
    x[T - 1, 0] = (eps[T - 1, 0] - b * x[T - 1, 1]) / a
    for t in range(T - 2, -1, -1):
        r0 = eps[t, 0] - (Ls[t, 0, 0] * x[t + 1, 0] + Ls[t, 1, 0] * x[t + 1, 1])
        r1 = eps[t, 1] - (Ls[t, 0, 1] * x[t + 1, 0] + Ls[t, 1, 1] * x[t + 1, 1])
        a = Ld[t, 0, 0]; b = Ld[t, 1, 0]; c = Ld[t, 1, 1]
        x[t, 1] = r1 / c
        x[t, 0] = (r0 - b * x[t, 1]) / a
    return x


@njit(cache=True)
def _block2_takahashi(Ld, Ls):
    T = Ld.shape[0]
    S = np.empty((T, 2, 2), dtype=np.float64)
    Roff = np.empty((max(T - 1, 0), 2, 2), dtype=np.float64)
    # inv(L_{T-1})
    a = Ld[T - 1, 0, 0]; b = Ld[T - 1, 1, 0]; c = Ld[T - 1, 1, 1]
    ia, ib, ic, id_ = _inv2(a, 0.0, b, c)
    # invD = inv(L)^T @ inv(L)
    S[T - 1, 0, 0] = ia * ia + ic * ic
    S[T - 1, 0, 1] = ia * ib + ic * id_
    S[T - 1, 1, 0] = S[T - 1, 0, 1]
    S[T - 1, 1, 1] = ib * ib + id_ * id_
    for t in range(T - 2, -1, -1):
        a = Ld[t, 0, 0]; b = Ld[t, 1, 0]; c = Ld[t, 1, 1]
        # K = Ls[t] @ inv(Ld[t])
        ia, ib, ic, id_ = _inv2(a, 0.0, b, c)
        invL = np.array([[ia, ib], [ic, id_]])
        K = Ls[t] @ invL
        # Roff[t] = S_{t+1, t} = -S[t+1] @ K
        Rt = -(S[t + 1] @ K)
        Roff[t] = Rt
        # invD[t] = invL^T @ invL
        invD = invL.T @ invL
        St = invD - K.T @ Rt
        S[t, 0, 0] = St[0, 0]
        S[t, 0, 1] = 0.5 * (St[0, 1] + St[1, 0])
        S[t, 1, 0] = S[t, 0, 1]
        S[t, 1, 1] = St[1, 1]
    return S, Roff


@njit(cache=True)
def _eval_fgh_2d(z, y, y_lf, A, Q, invQ, logQ, mu0, V0, invV0, logV0, C, b, logdt, eta_cap):
    T = z.shape[0]; M = C.shape[0]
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
            r = z[t + 1] - A @ z[t]
            ir = invQ @ r
            f += 0.5 * float(np.dot(r, ir))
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
            lam = math.exp(logdt + eta)
            if not math.isfinite(lam):
                return False, 0.0, g, Hdiag, off
            yv = y[t, j]
            f += lam - yv * (logdt + eta) + y_lf[t, j]
            res = lam - yv
            g[t, 0] += c0 * res
            g[t, 1] += c1 * res
            Hdiag[t, 0, 0] += c0 * c0 * lam
            Hdiag[t, 0, 1] += c0 * c1 * lam
            Hdiag[t, 1, 0] += c0 * c1 * lam
            Hdiag[t, 1, 1] += c1 * c1 * lam
    return math.isfinite(f), f, g, Hdiag, off


@njit(cache=True)
def _eval_f_2d(z, y, y_lf, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap):
    T = z.shape[0]; M = C.shape[0]
    d0 = z[0] - mu0
    f = 0.5 * (2.0 * LOG2PI + logV0 + float(np.dot(d0, invV0 @ d0)))
    if T > 1:
        f += 0.5 * (T - 1) * (2.0 * LOG2PI + logQ)
        for t in range(T - 1):
            r = z[t + 1] - A @ z[t]
            f += 0.5 * float(np.dot(r, invQ @ r))
    for t in range(T):
        z0, z1 = z[t, 0], z[t, 1]
        for j in range(M):
            eta = C[j, 0] * z0 + C[j, 1] * z1 + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0
            lam = math.exp(logdt + eta)
            if not math.isfinite(lam):
                return False, 0.0
            f += lam - y[t, j] * (logdt + eta) + y_lf[t, j]
    return math.isfinite(f), f


@njit(cache=True)
def _solve_mode_2d(z_init, y, y_lf, A, Q, invQ, logQ, mu0, V0, invV0, logV0, C, b, logdt, eta_cap,
                   max_iter, nd_err_tol, step_inf_tol, scaled_grad_tol, armijo_c1, max_bt):
    T = z_init.shape[0]
    z = z_init.copy()
    for it in range(max_iter):
        ok, obj, g, Hdiag, off = _eval_fgh_2d(z, y, y_lf, A, Q, invQ, logQ, mu0, V0, invV0, logV0, C, b, logdt, eta_cap)
        if not ok:
            return False, 1, it, z, 0.0, 0.0, 0.0, 0.0, False, np.zeros((T, 2, 2)), np.zeros((max(T - 1, 0), 2, 2))
        spd, Ld, Ls = _block2_chol(Hdiag, off)
        if not spd:
            return False, 2, it, z, obj, 0.0, 0.0, 0.0, False, Ld, Ls
        dz = _block2_solve(Ld, Ls, -g)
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
            okt, objt = _eval_f_2d(z_try, y, y_lf, A, invQ, logQ, mu0, invV0, logV0, C, b, logdt, eta_cap)
            if okt and objt <= obj - armijo_c1 * alpha * nd2 + 1.0e-13 * max(1.0, abs(obj)):
                z = z_try.copy(); acc = True; break
            alpha *= 0.5
        if not acc:
            return False, 3, it, z, obj, nd_err, step_inf, scg, True, Ld, Ls
    ok, obj, g, Hdiag, off = _eval_fgh_2d(z, y, y_lf, A, Q, invQ, logQ, mu0, V0, invV0, logV0, C, b, logdt, eta_cap)
    if not ok:
        return False, 1, max_iter, z, 0.0, 0.0, 0.0, 0.0, False, np.zeros((T, 2, 2)), np.zeros((max(T - 1, 0), 2, 2))
    spd, Ld, Ls = _block2_chol(Hdiag, off)
    if not spd:
        return False, 2, max_iter, z, obj, 0.0, 0.0, 0.0, False, Ld, Ls
    dz = _block2_solve(Ld, Ls, -g)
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


# ---------------------------------------------------------------------------
# Problem class & exact analytic gradient (incl. adjoint Lyapunov)
# ---------------------------------------------------------------------------

class ExpPoisson2DProblem:
    def __init__(self, Y: np.ndarray) -> None:
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim == 2:
            Ya = Ya[None, :, :]
        self.Y = np.ascontiguousarray(Ya)
        self.N, self.T, self.M = self.Y.shape
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = build_layout_2d(self.M)
        self._warm_z: np.ndarray | None = None

    def eval_obj_grad(self, raw: np.ndarray, warm: bool = False) -> tuple[float, np.ndarray, dict[str, Any]]:
        p = decode_2d(raw, self.M, self.blocks)
        A, Q, mu0, V0, C, b = p["A"], p["Q"], p["mu0"], p["V0"], p["C"], p["b"]
        sQ, logQ = np.linalg.slogdet(Q)
        sV, logV0 = np.linalg.slogdet(V0)
        if sQ <= 0 or sV <= 0:
            raise RuntimeError("non-SPD Q or V0 in d=2")
        invQ = np.linalg.inv(Q)
        invV0 = np.linalg.inv(V0)
        A_c = np.ascontiguousarray(A); Q_c = np.ascontiguousarray(Q); invQ_c = np.ascontiguousarray(invQ)
        V0_c = np.ascontiguousarray(V0); invV0_c = np.ascontiguousarray(invV0); mu0_c = np.ascontiguousarray(mu0)
        C_c = np.ascontiguousarray(C); b_c = np.ascontiguousarray(b)

        tot_f = 0.0; tot_ld = 0.0
        G_A = np.zeros((2, 2)); G_Q = np.zeros((2, 2)); G_V0 = np.zeros((2, 2))
        G_C = np.zeros((self.M, 2)); G_b = np.zeros(self.M)
        z_modes = np.empty((self.N, self.T, 2))
        L_factors = []
        max_nd = max_st = max_sg = 0.0
        T = self.T

        for n in range(self.N):
            zi = np.ascontiguousarray(self._warm_z[n]) if (warm and self._warm_z is not None) else np.zeros((T, 2))
            ok, rc, nit, zn, fn, nde, sti, scg, spd, Ld, Ls = _solve_mode_2d(
                zi, self.Y[n], self.y_lf[n], A_c, Q_c, invQ_c, float(logQ),
                mu0_c, V0_c, invV0_c, float(logV0), C_c, b_c, R2.LOGDT, R2.ETA_EXP_CAP,
                R2.MODE_MAX_ITER, R2.MODE_NEWTON_DEC_ERR_TOL, R2.MODE_STEP_INF_TOL,
                R2.MODE_SCALED_GRAD_INF_TOL, R2.MODE_ARMIJO_C1, R2.MODE_MAX_BACKTRACKS,
            )
            if not ok or not spd:
                raise RuntimeError(f"d=2 mode cert failed n={n} rc={rc} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
            z_modes[n] = zn
            L_factors.append((Ld, Ls))
            max_nd = max(max_nd, float(nde)); max_st = max(max_st, float(sti)); max_sg = max(max_sg, float(scg))
            tot_f += float(fn)
            ld_n = 2.0 * float(np.sum(np.log(Ld[:, 0, 0]) + np.log(Ld[:, 1, 1])))
            tot_ld += ld_n
            S, Roff = _block2_takahashi(Ld, Ls)
            S_sum0 = np.sum(S[:T - 1], axis=0) if T > 1 else np.zeros((2, 2))
            S_sum1 = np.sum(S[1:], axis=0) if T > 1 else np.zeros((2, 2))
            R_sum = np.sum(Roff, axis=0) if T > 1 else np.zeros((2, 2))

            # Partial + explicit logdet wrt V0, A, Q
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

            # Obs partial + explicit logdet + ell_z
            eta = zn @ C.T + b[None, :]
            lam = np.exp(R2.LOGDT + eta)
            res_y = lam - self.Y[n]
            G_C += res_y.T @ zn
            G_b += np.sum(res_y, axis=0)
            Adiag = np.einsum("ij,tjk,ik->ti", C, S, C)  # (T, M)
            for t in range(T):
                G_C += (lam[t][:, None] * (C @ S[t]))
            G_C += (0.5 * Adiag * lam).T @ zn
            G_b += 0.5 * np.sum(Adiag * lam, axis=0)
            ell_z = (0.5 * Adiag * lam) @ C  # (T, 2)

            w = _block2_solve(Ld, Ls, np.ascontiguousarray(ell_z))
            G_V0 += 0.5 * (np.outer(ir0, invV0 @ w[0]) + np.outer(invV0 @ w[0], ir0))
            if T > 1:
                v = w[1:] - w[:-1] @ A.T
                G_A += (invQ @ v.T) @ zn[:-1] + (invQ @ Res.T) @ w[:-1]
                gvq = (invQ @ v.T) @ (Res @ invQ)
                G_Q += 0.5 * (gvq + gvq.T)
            u_obs = w @ C.T
            G_C -= (lam * u_obs).T @ zn + res_y.T @ w
            G_b -= np.sum(lam * u_obs, axis=0)

        if warm:
            self._warm_z = z_modes.copy()

        # Adjoint Lyapunov chain rule for stationary V0 = P_inf(A, Q)
        G_V0_sym = 0.5 * (G_V0 + G_V0.T)
        W = solve_lyap_2x2(A.T, G_V0_sym)
        W = 0.5 * (W + W.T)
        G_Q = 0.5 * (G_Q + G_Q.T) + W
        G_A = G_A + 2.0 * (W @ A @ V0)

        # Backprop through SVD A = U diag(sig) V^T and Cholesky Q = Lq Lq^T
        U, V, sig = p["U"], p["V"], p["sig"]
        s1, s2 = p["s_raw"]
        J = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
        M_svd = U.T @ G_A @ V
        g_th1 = float(np.sum(G_A * (J @ A)))
        g_th2 = float(np.sum(G_A * (-(A @ J))))
        g_s1 = float(M_svd[0, 0]) * R2.RHO_MAX * (1.0 - math.tanh(s1) ** 2)
        g_s2 = float(M_svd[1, 1]) * R2.RHO_MAX * (1.0 - math.tanh(s2) ** 2)

        Lq = p["Lq"]
        G_L = 2.0 * (G_Q @ Lq)
        g_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
        g_raw[0] = g_th1; g_raw[1] = g_s1; g_raw[2] = g_s2; g_raw[3] = g_th2
        g_raw[4] = G_L[0, 0] * Lq[0, 0]
        g_raw[5] = G_L[1, 0]
        g_raw[6] = G_L[1, 1] * Lq[1, 1]
        for name, s, e in self.blocks:
            if name == "C_free":
                g_raw[s:e] = G_C[2:].reshape(-1)
            elif name == "b":
                g_raw[s:e] = G_b

        obj = tot_f + 0.5 * tot_ld - float(self.N * T) * LOG2PI
        return float(obj), g_raw, {
            "log_marg_lik": float(-obj), "params": p, "z_modes": z_modes, "L_factors": L_factors,
            "mode_cert": {"cert_ok": True, "hess_spd_ok": True, "max_newton_dec_err": max_nd, "max_step_inf": max_st, "max_scaled_grad_inf": max_sg},
        }

    def eval_laplace_is(self, raw: np.ndarray, seed_key: tuple[Any, ...], K_is: int = R2.K_IS) -> dict[str, Any]:
        _, _, meta = self.eval_obj_grad(raw, warm=False)
        p = meta["params"]
        A, Q, mu0, V0, C, b = p["A"], p["Q"], p["mu0"], p["V0"], p["C"], p["b"]
        invQ = np.ascontiguousarray(np.linalg.inv(Q)); invV0 = np.ascontiguousarray(np.linalg.inv(V0))
        _, logQ = np.linalg.slogdet(Q); _, logV0 = np.linalg.slogdet(V0)
        rng = np.random.default_rng(R2.d1r2_seed("is2d", *seed_key))
        Kh = K_is // 2
        eps_half = rng.standard_normal((Kh, self.N, self.T, 2))
        log_w = np.zeros(2 * Kh, dtype=np.float64)
        for n in range(self.N):
            zn = meta["z_modes"][n]; Ld, Ls = meta["L_factors"][n]
            ok0, f0 = _eval_f_2d(zn, self.Y[n], self.y_lf[n], np.ascontiguousarray(A), invQ, float(logQ),
                                 np.ascontiguousarray(mu0), invV0, float(logV0), np.ascontiguousarray(C), np.ascontiguousarray(b), R2.LOGDT, R2.ETA_EXP_CAP)
            if not ok0:
                raise RuntimeError("2d IS base failed")
            for k in range(Kh):
                ek = eps_half[k, n]
                en = 0.5 * float(np.sum(ek * ek))
                for sgn, idx in ((1.0, 2 * k), (-1.0, 2 * k + 1)):
                    dlt = _block2_backsolve_lt(Ld, Ls, np.ascontiguousarray(sgn * ek))
                    okk, fk = _eval_f_2d(zn + dlt, self.Y[n], self.y_lf[n], np.ascontiguousarray(A), invQ, float(logQ),
                                         np.ascontiguousarray(mu0), invV0, float(logV0), np.ascontiguousarray(C), np.ascontiguousarray(b), R2.LOGDT, R2.ETA_EXP_CAP)
                    log_w[idx] += (-fk + f0 + en) if okk else -1.0e50
        delta_is = float(logsumexp(log_w) - math.log(float(2 * Kh)))
        w = np.exp(log_w - float(logsumexp(log_w)))
        ess = float(1.0 / max(float(np.sum(w * w)), 1.0e-300))
        return {
            "ll_lap1": float(meta["log_marg_lik"]), "ll_is": float(meta["log_marg_lik"] + delta_is),
            "delta_is": delta_is, "ess": ess, "ess_frac": float(ess / float(2 * Kh)),
        }


def fit_2d_laplace(Y: np.ndarray, raw0: np.ndarray, seed_key: tuple[Any, ...]) -> dict[str, Any]:
    t0 = time.perf_counter()
    prob = ExpPoisson2DProblem(Y)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), prob.bounds[:, 0], prob.bounds[:, 1])
    def fg(x):
        try:
            f, g, _ = prob.eval_obj_grad(x, warm=True)
            return f, g
        except Exception:
            return 1.0e300, np.zeros_like(x)
    res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=prob.bounds,
                   options={"maxiter": R2.OPT_MAXITER, "ftol": R2.OPT_FTOL, "gtol": R2.OPT_GTOL, "maxcor": 30})
    xf = np.clip(res.x, prob.bounds[:, 0], prob.bounds[:, 1])
    ff, gf, mf = prob.eval_obj_grad(xf, warm=False)
    is_res = prob.eval_laplace_is(xf, seed_key)
    msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
    from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
    return {
        "engine": "lap1_2d", "ok": bool(mf["mode_cert"]["cert_ok"]),
        "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
        "optimizer_nit": int(res.nit), "raw_final": xf,
        "log_marg_lik_final": float(-ff),
        "projected_grad_inf": L1.projected_grad_inf(gf, xf, prob.bounds),
        "mode_cert": mf["mode_cert"], "laplace_is": is_res, "params": mf["params"],
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def eval_smc_causal_nll_2d(Y_test: np.ndarray, p: dict[str, Any], seed_key: tuple[Any, ...], n_particles: int = R2.SMC_PARTICLES) -> float:
    """Deterministic Bootstrap Particle Filter causal joint NLL per (t, j) for d=2."""
    Y = np.asarray(Y_test, dtype=np.float64)
    if Y.ndim == 3:
        Y = Y[0]
    T, M = Y.shape
    rng = np.random.default_rng(R2.d1r2_seed("smc2d", *seed_key))
    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    V0 = np.asarray(p["V0"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    Lv0 = np.linalg.cholesky(0.5 * (V0 + V0.T))
    y_lf = np.sum(gammaln(Y + 1.0), axis=1)
    Z = rng.standard_normal((n_particles, 2)) @ Lv0.T
    ll = 0.0
    for t in range(T):
        if t > 0:
            Z = Z @ A.T + rng.standard_normal((n_particles, 2)) @ Lq.T
        eta = np.minimum(Z @ C.T + b[None, :], R2.ETA_EXP_CAP)
        loglam = R2.LOGDT + eta
        lam = np.exp(loglam)
        lw = np.sum(Y[t][None, :] * loglam - lam, axis=1) - y_lf[t]
        mx = float(np.max(lw))
        w = np.exp(lw - mx)
        s = float(np.sum(w))
        ll += mx + math.log(max(s, 1.0e-300) / float(n_particles))
        w /= max(s, 1.0e-300)
        # Systematic resampling
        u0 = rng.random() / float(n_particles)
        cdf = np.cumsum(w)
        pts = u0 + np.arange(n_particles, dtype=np.float64) / float(n_particles)
        idx = np.clip(np.searchsorted(cdf, pts), 0, n_particles - 1)
        Z = Z[idx]
    return float(-ll / float(T * M))


def exact_moments_2d(p: dict[str, Any], dt: float = R2.DT, lags: tuple[int, ...] = R2.LAGS) -> dict[str, Any]:
    A = np.asarray(p["A"], dtype=np.float64)
    P = np.asarray(p["V0"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    cp = C @ P @ C.T
    mu = np.exp(math.log(dt) + b + 0.5 * np.diag(cp))
    mu_mu = np.outer(mu, mu)
    cov0 = mu_mu * np.expm1(cp) + np.diag(mu)
    Ak = np.eye(2)
    lag_covs = {}
    for k in lags:
        Ak = np.linalg.matrix_power(A, int(k))
        lag_covs[str(k)] = mu_mu * np.expm1(C @ (Ak @ P) @ C.T)
    return {"stat_mean": mu, "stat_var": np.diag(cov0).copy(), "stat_cov": cov0, "lag_covs": lag_covs}

"""Self-contained d=1 Exp-Poisson Laplace solver with pre-registered Mode certificate.

Supports N i.i.d. trajectories of shape (N, T, M), two gauges
('canonical_c0' and 'unit_pinf'), stationary or free initial distribution,
strict stability A = rho_max * tanh(alpha), exact tridiagonal Cholesky +
Takahashi inverse, exact implicit differentiation, and a unified Mode error
certificate across inner L-BFGS-B, FD, and final evaluations.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln

from experiments.magi_hg_round import etgi_v2_d1r_common as R

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Numba-accelerated tridiagonal SPD Cholesky, solve, Takahashi inverse
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tri_chol(diag, sub):
    """Exact Cholesky L of symmetric tridiagonal matrix (diag, sub).

    Returns (ok, Ld, Ls) where Ld has length T, Ls has length max(T-1, 0).
    Zero jitter is ever added.
    """
    T = diag.shape[0]
    Ld = np.empty(T, dtype=np.float64)
    Ls = np.empty(max(T - 1, 0), dtype=np.float64)
    if T == 0:
        return True, Ld, Ls
    if diag[0] <= 0.0 or not math.isfinite(diag[0]):
        return False, Ld, Ls
    Ld[0] = math.sqrt(diag[0])
    for t in range(T - 1):
        ls = sub[t] / Ld[t]
        Ls[t] = ls
        rem = diag[t + 1] - ls * ls
        if rem <= 0.0 or not math.isfinite(rem):
            return False, Ld, Ls
        Ld[t + 1] = math.sqrt(rem)
    return True, Ld, Ls


@njit(cache=True)
def _tri_solve(Ld, Ls, rhs):
    """Solve (L L^T) x = rhs."""
    T = Ld.shape[0]
    y = np.empty(T, dtype=np.float64)
    y[0] = rhs[0] / Ld[0]
    for t in range(1, T):
        y[t] = (rhs[t] - Ls[t - 1] * y[t - 1]) / Ld[t]
    x = np.empty(T, dtype=np.float64)
    x[T - 1] = y[T - 1] / Ld[T - 1]
    for t in range(T - 2, -1, -1):
        x[t] = (y[t] - Ls[t] * x[t + 1]) / Ld[t]
    return x


@njit(cache=True)
def _tri_takahashi(Ld, Ls):
    """Exact diagonal S[t] = (H^-1)_{t,t} and subdiag Roff[t] = (H^-1)_{t+1,t}."""
    T = Ld.shape[0]
    S = np.empty(T, dtype=np.float64)
    Roff = np.empty(max(T - 1, 0), dtype=np.float64)
    if T == 0:
        return S, Roff
    S[T - 1] = 1.0 / (Ld[T - 1] * Ld[T - 1])
    for t in range(T - 2, -1, -1):
        ratio = Ls[t] / Ld[t]
        rt = -ratio * S[t + 1]
        Roff[t] = rt
        S[t] = 1.0 / (Ld[t] * Ld[t]) - ratio * rt
    return S, Roff


@njit(cache=True)
def _traj_eval_grad_hess(z, y, y_logfact, A, Q, mu0, V0, C, b, logdt, eta_cap):
    """Evaluate exact f_n, gradient g_z, and tridiagonal Hessian (diag, sub)."""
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
        logQ = math.log(Q)
        A2Q = A * A * invQ
        negAQ = -A * invQ
        f += 0.5 * (T - 1) * (LOG2PI + logQ)
        for t in range(T - 1):
            r = z[t + 1] - A * z[t]
            f += 0.5 * r * r * invQ
            g[t + 1] += r * invQ
            g[t] -= A * r * invQ
            diag[t] += A2Q
            diag[t + 1] += invQ
            sub[t] = negAQ
    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = C[j] * zt + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0, g, diag, sub
            lam = math.exp(logdt + eta)
            if not math.isfinite(lam):
                return False, 0.0, g, diag, sub
            yv = y[t, j]
            f += lam - yv * (logdt + eta) + y_logfact[t, j]
            cj = C[j]
            g[t] += cj * (lam - yv)
            diag[t] += cj * cj * lam
    return math.isfinite(f), f, g, diag, sub


@njit(cache=True)
def _traj_obj_only(z, y, y_logfact, A, Q, mu0, V0, C, b, logdt, eta_cap):
    T = z.shape[0]
    M = C.shape[0]
    invQ = 1.0 / Q
    invV0 = 1.0 / V0
    f = 0.5 * (LOG2PI + math.log(V0) + (z[0] - mu0) * (z[0] - mu0) * invV0)
    if T > 1:
        f += 0.5 * (T - 1) * (LOG2PI + math.log(Q))
        for t in range(T - 1):
            r = z[t + 1] - A * z[t]
            f += 0.5 * r * r * invQ
    for t in range(T):
        zt = z[t]
        for j in range(M):
            eta = C[j] * zt + b[j]
            if eta > eta_cap or not math.isfinite(eta):
                return False, 0.0
            lam = math.exp(logdt + eta)
            if not math.isfinite(lam):
                return False, 0.0
            f += lam - y[t, j] * (logdt + eta) + y_logfact[t, j]
    return math.isfinite(f), f


@njit(cache=True)
def _solve_mode_traj_numba(
    z_init, y, y_logfact, A, Q, mu0, V0, C, b, logdt, eta_cap,
    max_iter, nd_err_tol, step_inf_tol, scaled_grad_tol, armijo_c1, max_bt,
):
    """Damped Newton with exact tridiagonal Cholesky & pre-registered certificate."""
    T = z_init.shape[0]
    z = z_init.copy()
    n_bt = 0
    for it in range(max_iter):
        ok, obj, g, diag, sub = _traj_eval_grad_hess(
            z, y, y_logfact, A, Q, mu0, V0, C, b, logdt, eta_cap
        )
        if not ok:
            return (
                False, 1, it, z, 0.0, 0.0, 0.0, 0.0, 0.0, n_bt,
                False, np.zeros(T), np.zeros(max(T - 1, 0)),
            )
        spd_ok, Ld, Ls = _tri_chol(diag, sub)
        if not spd_ok:
            return (
                False, 2, it, z, obj, 0.0, 0.0, 0.0, 0.0, n_bt,
                False, Ld, Ls,
            )
        dz = _tri_solve(Ld, Ls, -g)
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
            return (
                True, 0, it, z, obj, g_inf, scaled_g, step_inf, nd_err, n_bt,
                True, Ld, Ls,
            )
        # Armijo backtracking along exact Newton direction
        gT = -nd2
        alpha = 1.0
        accepted = False
        z_try = np.empty(T, dtype=np.float64)
        for _ in range(max_bt):
            for t in range(T):
                z_try[t] = z[t] + alpha * dz[t]
            ok_t, obj_t = _traj_obj_only(
                z_try, y, y_logfact, A, Q, mu0, V0, C, b, logdt, eta_cap
            )
            if ok_t and obj_t <= obj + armijo_c1 * alpha * gT + 1.0e-13 * max(1.0, abs(obj)):
                z = z_try.copy()
                accepted = True
                break
            alpha *= 0.5
            n_bt += 1
        if not accepted:
            return (
                False, 3, it, z, obj, g_inf, scaled_g, step_inf, nd_err, n_bt,
                True, Ld, Ls,
            )
    # Final evaluation after max_iter
    ok, obj, g, diag, sub = _traj_eval_grad_hess(
        z, y, y_logfact, A, Q, mu0, V0, C, b, logdt, eta_cap
    )
    if not ok:
        return (
            False, 1, max_iter, z, 0.0, 0.0, 0.0, 0.0, 0.0, n_bt,
            False, np.zeros(T), np.zeros(max(T - 1, 0)),
        )
    spd_ok, Ld, Ls = _tri_chol(diag, sub)
    if not spd_ok:
        return (
            False, 2, max_iter, z, obj, 0.0, 0.0, 0.0, 0.0, n_bt,
            False, Ld, Ls,
        )
    dz = _tri_solve(Ld, Ls, -g)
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
    cert_ok = (nd_err <= nd_err_tol) and (step_inf <= step_inf_tol) and (scaled_g <= scaled_grad_tol)
    return (
        cert_ok, (0 if cert_ok else 4), max_iter, z, obj, g_inf, scaled_g,
        step_inf, nd_err, n_bt, True, Ld, Ls,
    )


@njit(cache=True)
def _traj_laplace_grad_numba(z, y, A, Q, mu0, V0, C, b, logdt, Ld, Ls):
    """Exact logdet + partial + implicit gradient contributions for 1 trajectory."""
    T = z.shape[0]
    M = C.shape[0]
    invQ = 1.0 / Q
    invV0 = 1.0 / V0
    invQ2 = invQ * invQ
    invV02 = invV0 * invV0

    logdet = 0.0
    for t in range(T):
        logdet += 2.0 * math.log(Ld[t])

    S, Roff = _tri_takahashi(Ld, Ls)

    # Partial + explicit logdet derivatives
    r0 = z[0] - mu0
    g_mu0 = -r0 * invV0
    g_V0 = 0.5 * (invV0 - r0 * r0 * invV02) - 0.5 * S[0] * invV02
    g_A = 0.0
    g_Q = 0.0
    if T > 1:
        g_Q += 0.5 * (T - 1) * invQ
        for t in range(T - 1):
            r = z[t + 1] - A * z[t]
            g_A -= r * invQ * z[t]
            g_Q -= 0.5 * r * r * invQ2
            # explicit logdet
            g_A += invQ * (A * S[t] - Roff[t])
            g_Q += 0.5 * invQ2 * (-S[t + 1] - A * A * S[t] + 2.0 * A * Roff[t])

    g_C = np.zeros(M, dtype=np.float64)
    g_b = np.zeros(M, dtype=np.float64)
    ell_z = np.zeros(T, dtype=np.float64)
    lam_tab = np.empty((T, M), dtype=np.float64)

    for t in range(T):
        zt = z[t]
        st = S[t]
        acc_ell = 0.0
        for j in range(M):
            cj = C[j]
            lam = math.exp(logdt + cj * zt + b[j])
            lam_tab[t, j] = lam
            res = lam - y[t, j]
            g_C[j] += res * zt + st * lam * cj * (1.0 + 0.5 * cj * zt)
            g_b[j] += res + 0.5 * st * cj * cj * lam
            acc_ell += cj * cj * cj * lam
        ell_z[t] = 0.5 * st * acc_ell

    # Adjoint solve H w = ell_z; implicit grad is -w^T d_theta g_z
    w = _tri_solve(Ld, Ls, ell_z)
    g_mu0 += w[0] * invV0
    g_V0 += w[0] * r0 * invV02
    if T > 1:
        for t in range(T - 1):
            r = z[t + 1] - A * z[t]
            vt = w[t + 1] - A * w[t]
            g_A += invQ * (vt * z[t] + w[t] * r)
            g_Q += invQ2 * vt * r
    for t in range(T):
        wt = w[t]
        zt = z[t]
        for j in range(M):
            lam = lam_tab[t, j]
            cj = C[j]
            g_C[j] -= wt * ((lam - y[t, j]) + cj * zt * lam)
            g_b[j] -= wt * cj * lam

    return logdet, g_A, g_Q, g_mu0, g_V0, g_C, g_b


_REASON_CODES = {
    0: "certificate_ok",
    1: "obs_overflow_or_nonfinite",
    2: "hessian_not_spd",
    3: "line_search_failed",
    4: "max_iter",
}


# ---------------------------------------------------------------------------
# Unified d=1 parameter packing/unpacking and chain rule (shared with grid)
# ---------------------------------------------------------------------------

def build_param_layout(
    M: int,
    gauge: str,
    fit_flags: dict[str, bool],
) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    """Return ordered parameter blocks and box bounds for scipy L-BFGS-B."""
    if gauge not in R.GAUGES:
        raise ValueError(f"unknown gauge: {gauge}")
    blocks: list[tuple[str, int, int]] = []
    bounds: list[tuple[float, float]] = []
    pos = 0

    def add(name: str, bnds: list[tuple[float, float]]) -> None:
        nonlocal pos
        k = len(bnds)
        blocks.append((name, pos, pos + k))
        bounds.extend(bnds)
        pos += k

    if fit_flags.get("A"):
        add("alpha", [R.ALPHA_BOUNDS])
    if gauge == "canonical_c0" and fit_flags.get("Q"):
        add("log_sigma_Q", [R.LOG_SIGMA_Q_BOUNDS])
    if fit_flags.get("mu0"):
        add("mu0", [R.MU0_BOUNDS])
    if fit_flags.get("V0"):
        add("log_sigma_V0", [R.LOG_SIGMA_V0_BOUNDS])
    if fit_flags.get("C"):
        if gauge == "canonical_c0":
            if M > 1:
                add("C_free", [R.C_FREE_BOUNDS] * (M - 1))
        else:
            add("C_all", [R.C0_UNIT_BOUNDS] + [R.C_FREE_BOUNDS] * (M - 1))
    if fit_flags.get("b"):
        add("b", [R.B_BOUNDS] * M)
    return blocks, np.asarray(bounds, dtype=np.float64)


def encode_params(
    params: dict[str, Any],
    blocks: list[tuple[str, int, int]],
    bounds: np.ndarray,
    gauge: str,
) -> np.ndarray:
    n = int(bounds.shape[0])
    raw = np.empty(n, dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha":
            raw[s] = R.alpha_from_A(float(params["A"]))
        elif name == "log_sigma_Q":
            raw[s] = 0.5 * math.log(max(float(params["Q"]), 1.0e-30))
        elif name == "mu0":
            raw[s] = float(params["mu0"])
        elif name == "log_sigma_V0":
            raw[s] = 0.5 * math.log(max(float(params["V0"]), 1.0e-30))
        elif name == "C_free":
            raw[s:e] = C[1:]
        elif name == "C_all":
            raw[s:e] = C
        elif name == "b":
            raw[s:e] = b
    if n > 0:
        raw = np.clip(raw, bounds[:, 0], bounds[:, 1])
    return raw


def decode_params(
    raw: np.ndarray,
    base: dict[str, Any],
    blocks: list[tuple[str, int, int]],
    gauge: str,
    stationary_init: bool,
) -> dict[str, Any]:
    raw = np.asarray(raw, dtype=np.float64)
    A = float(base["A"])
    Q = float(base["Q"])
    mu0 = float(base["mu0"])
    V0 = float(base["V0"])
    C = np.asarray(base["C"], dtype=np.float64).copy()
    b = np.asarray(base["b"], dtype=np.float64).copy()
    alpha = R.alpha_from_A(A)
    for name, s, e in blocks:
        if name == "alpha":
            alpha = float(raw[s])
            A = R.A_from_alpha(alpha)
        elif name == "log_sigma_Q":
            Q = math.exp(2.0 * float(raw[s]))
        elif name == "mu0":
            mu0 = float(raw[s])
        elif name == "log_sigma_V0":
            V0 = math.exp(2.0 * float(raw[s]))
        elif name == "C_free":
            C[0] = 1.0
            C[1:] = raw[s:e]
        elif name == "C_all":
            C[:] = raw[s:e]
        elif name == "b":
            b[:] = raw[s:e]
    if gauge == "unit_pinf":
        Q = max(1.0 - A * A, 1.0e-15)
        if stationary_init:
            mu0 = 0.0
            V0 = 1.0
    else:
        C[0] = 1.0
        if stationary_init:
            mu0 = 0.0
            V0 = Q / max(1.0 - A * A, 1.0e-15)
    return {
        "A": A,
        "Q": Q,
        "mu0": mu0,
        "V0": V0,
        "C": C,
        "b": b,
        "alpha": alpha,
        "gauge": gauge,
        "stationary_init": bool(stationary_init),
    }


def chain_struct_grad_to_raw(
    g_A: float,
    g_Q: float,
    g_mu0: float,
    g_V0: float,
    g_C: np.ndarray,
    g_b: np.ndarray,
    p: dict[str, Any],
    blocks: list[tuple[str, int, int]],
    gauge: str,
    stationary_init: bool,
) -> np.ndarray:
    """Apply exact stationary V0=P_inf(A,Q), unit_pinf Q=1-A^2, and tanh/exp chain rules."""
    A = float(p["A"])
    Q = float(p["Q"])
    V0 = float(p["V0"])
    alpha = float(p["alpha"])
    gA = float(g_A)
    gQ = float(g_Q)
    gmu0 = float(g_mu0)
    gV0 = float(g_V0)
    if gauge == "unit_pinf":
        # Q = 1 - A^2; stationary V0 = 1 fixed
        gA += gQ * (-2.0 * A)
    elif stationary_init:
        # V0 = Q / (1 - A^2)
        om = max(1.0 - A * A, 1.0e-15)
        gA += gV0 * (2.0 * A * Q / (om * om))
        gQ += gV0 * (1.0 / om)

    n = blocks[-1][2] if blocks else 0
    out = np.empty(n, dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha":
            out[s] = gA * R.dA_dalpha(alpha)
        elif name == "log_sigma_Q":
            out[s] = gQ * (2.0 * Q)
        elif name == "mu0":
            out[s] = gmu0
        elif name == "log_sigma_V0":
            out[s] = gV0 * (2.0 * V0)
        elif name == "C_free":
            out[s:e] = g_C[1:]
        elif name == "C_all":
            out[s:e] = g_C
        elif name == "b":
            out[s:e] = g_b
    return out


def projected_grad_inf(g: np.ndarray, x: np.ndarray, bounds: np.ndarray) -> float:
    if g.size == 0:
        return 0.0
    gp = g.copy()
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    gp[(x <= lo + 1.0e-10) & (g > 0.0)] = 0.0
    gp[(x >= hi - 1.0e-10) & (g < 0.0)] = 0.0
    return float(np.max(np.abs(gp)))


def count_boundary_hits(raw: np.ndarray, bounds: np.ndarray, blocks: list[tuple[str, int, int]]) -> dict[str, Any]:
    eps = R.BOUND_EPS
    hits: list[str] = []
    block_hits: dict[str, int] = {}
    for name, s, e in blocks:
        c = 0
        for idx in range(s, e):
            if raw[idx] <= bounds[idx, 0] + eps:
                hits.append(f"{name}[{idx-s}]:lo")
                c += 1
            elif raw[idx] >= bounds[idx, 1] - eps:
                hits.append(f"{name}[{idx-s}]:hi")
                c += 1
        block_hits[name] = c
    return {
        "n_hits": len(hits),
        "any_hit": len(hits) > 0,
        "hits": hits,
        "block_hits": block_hits,
    }


# ---------------------------------------------------------------------------
# Problem class & L-BFGS-B optimizer wrapper
# ---------------------------------------------------------------------------

class ExpPoisson1DProblem:
    """Multi-trajectory d=1 Exp-Poisson Laplace problem with unified Mode cert."""

    def __init__(
        self,
        Y: np.ndarray,
        base_params: dict[str, Any],
        gauge: str,
        stationary_init: bool,
        fit_flags: dict[str, bool],
        dt: float = R.DT,
    ) -> None:
        Y_arr = np.asarray(Y, dtype=np.float64)
        if Y_arr.ndim == 2:
            Y_arr = Y_arr[None, :, :]
        if Y_arr.ndim != 3:
            raise ValueError(f"Y must be (N, T, M), got {Y_arr.shape}")
        self.Y = np.ascontiguousarray(Y_arr)
        self.Y_logfact = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.N, self.T, self.M = self.Y.shape
        self.gauge = str(gauge)
        self.stationary_init = bool(stationary_init)
        self.fit_flags = dict(fit_flags)
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.base = {
            "A": float(base_params["A"]),
            "Q": float(base_params["Q"]),
            "mu0": float(base_params["mu0"]),
            "V0": float(base_params["V0"]),
            "C": np.asarray(base_params["C"], dtype=np.float64).copy(),
            "b": np.asarray(base_params["b"], dtype=np.float64).copy(),
        }
        self.blocks, self.bounds = build_param_layout(self.M, self.gauge, self.fit_flags)
        self.n_raw = int(self.bounds.shape[0])
        self._warm_z: np.ndarray | None = None

    def encode(self, params: dict[str, Any]) -> np.ndarray:
        return encode_params(params, self.blocks, self.bounds, self.gauge)

    def decode(self, raw: np.ndarray) -> dict[str, Any]:
        return decode_params(raw, self.base, self.blocks, self.gauge, self.stationary_init)

    def _default_z_init(self, p: dict[str, Any], n: int) -> np.ndarray:
        z = np.empty(self.T, dtype=np.float64)
        z[0] = float(p["mu0"])
        A = float(p["A"])
        for t in range(1, self.T):
            z[t] = A * z[t - 1]
        return z

    def eval_obj_grad(
        self,
        raw: np.ndarray,
        warm: bool = False,
        z_inits: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Return (neg_log_marginal_laplace, grad_raw, cert_meta)."""
        p = self.decode(raw)
        A, Q, mu0, V0 = p["A"], p["Q"], p["mu0"], p["V0"]
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        if Q <= 0.0 or V0 <= 0.0 or not (math.isfinite(A) and math.isfinite(Q) and math.isfinite(V0)):
            raise RuntimeError("invalid Gaussian parameters")

        total_f = 0.0
        total_ld = 0.0
        tot_A = 0.0
        tot_Q = 0.0
        tot_mu0 = 0.0
        tot_V0 = 0.0
        tot_C = np.zeros(self.M, dtype=np.float64)
        tot_b = np.zeros(self.M, dtype=np.float64)
        z_modes = np.empty((self.N, self.T), dtype=np.float64)

        all_cert_ok = True
        all_spd_ok = True
        max_g_inf = 0.0
        max_scaled_g = 0.0
        max_step_inf = 0.0
        max_nd_err = 0.0
        max_iters = 0
        total_bt = 0
        fail_reason = None

        for n in range(self.N):
            if z_inits is not None:
                zi = np.ascontiguousarray(z_inits[n], dtype=np.float64)
            elif warm and self._warm_z is not None:
                zi = np.ascontiguousarray(self._warm_z[n], dtype=np.float64)
            else:
                zi = self._default_z_init(p, n)
            (
                cert_ok, rcode, nit, zn, fn, g_inf, sc_g, st_inf, nd_err, n_bt,
                spd_ok, Ld, Ls,
            ) = _solve_mode_traj_numba(
                zi, self.Y[n], self.Y_logfact[n], A, Q, mu0, V0, C, b,
                self.logdt, R.ETA_EXP_CAP,
                R.MODE_MAX_ITER, R.MODE_NEWTON_DEC_ERR_TOL, R.MODE_STEP_INF_TOL,
                R.MODE_SCALED_GRAD_INF_TOL, R.MODE_ARMIJO_C1, R.MODE_MAX_BACKTRACKS,
            )
            total_bt += int(n_bt)
            max_iters = max(max_iters, int(nit))
            all_spd_ok = all_spd_ok and bool(spd_ok)
            if not cert_ok:
                all_cert_ok = False
                fail_reason = _REASON_CODES.get(int(rcode), f"code_{rcode}")
                max_g_inf = max(max_g_inf, float(g_inf))
                max_scaled_g = max(max_scaled_g, float(sc_g))
                max_step_inf = max(max_step_inf, float(st_inf))
                max_nd_err = max(max_nd_err, float(nd_err))
                raise RuntimeError(
                    f"mode certificate failed traj={n} reason={fail_reason} "
                    f"nd_err={nd_err:.3e} step={st_inf:.3e} scaled_g={sc_g:.3e}"
                )
            z_modes[n] = zn
            max_g_inf = max(max_g_inf, float(g_inf))
            max_scaled_g = max(max_scaled_g, float(sc_g))
            max_step_inf = max(max_step_inf, float(st_inf))
            max_nd_err = max(max_nd_err, float(nd_err))
            ld_n, gAn, gQn, gmn, gvn, gCn, gbn = _traj_laplace_grad_numba(
                zn, self.Y[n], A, Q, mu0, V0, C, b, self.logdt, Ld, Ls
            )
            total_f += float(fn)
            total_ld += float(ld_n)
            tot_A += float(gAn)
            tot_Q += float(gQn)
            tot_mu0 += float(gmn)
            tot_V0 += float(gvn)
            tot_C += gCn
            tot_b += gbn

        if warm:
            self._warm_z = z_modes.copy()

        obj = total_f + 0.5 * total_ld - 0.5 * (self.N * self.T) * LOG2PI
        g_raw = chain_struct_grad_to_raw(
            tot_A, tot_Q, tot_mu0, tot_V0, tot_C, tot_b, p,
            self.blocks, self.gauge, self.stationary_init,
        )
        if not (math.isfinite(obj) and np.isfinite(g_raw).all()):
            raise RuntimeError("non-finite Laplace objective or gradient")
        meta = {
            "cert_ok": bool(all_cert_ok),
            "hess_spd_ok": bool(all_spd_ok),
            "max_grad_inf": float(max_g_inf),
            "max_scaled_grad_inf": float(max_scaled_g),
            "max_step_inf": float(max_step_inf),
            "max_newton_dec_err": float(max_nd_err),
            "max_mode_iters": int(max_iters),
            "total_backtracks": int(total_bt),
            "f_joint": float(total_f),
            "logdet_H": float(total_ld),
            "log_marg_lik": float(-obj),
            "params": p,
            "z_modes": z_modes,
        }
        return float(obj), g_raw, meta

    def eval_loglik_only(self, raw: np.ndarray) -> float:
        obj, _, _ = self.eval_obj_grad(raw, warm=False)
        return -float(obj)


def fit_laplace_1d(
    problem: ExpPoisson1DProblem,
    raw0: np.ndarray,
    maxiter: int = R.OPT_MAXITER,
    ftol: float = R.OPT_FTOL,
    gtol: float = R.OPT_GTOL,
) -> dict[str, Any]:
    """Fit d=1 Exp-Poisson Laplace objective using scipy L-BFGS-B."""
    t0 = time.perf_counter()
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), problem.bounds[:, 0], problem.bounds[:, 1])
    problem._warm_z = None
    last_eval: dict[str, Any] = {"x": None, "f": None, "g": None, "meta": None}
    n_eval_fail = [0]
    fail_msgs: list[str] = []
    # Track best feasible point seen in case L-BFGS-B tries an extreme step
    best: dict[str, Any] = {"f": float("inf"), "x": x0.copy(), "g": None, "meta": None}

    def fun_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        xc = np.asarray(x, dtype=np.float64)
        if last_eval["x"] is not None and np.array_equal(xc, last_eval["x"]):
            return last_eval["f"], last_eval["g"]
        try:
            f, g, meta = problem.eval_obj_grad(xc, warm=True)
        except Exception as exc:
            n_eval_fail[0] += 1
            if len(fail_msgs) < 10:
                fail_msgs.append(str(exc)[:200])
            # Return non-finite value? scipy L-BFGS-B rejects +inf reliably via backtracking.
            return 1.0e300, np.zeros_like(xc)
        last_eval.update({"x": xc.copy(), "f": f, "g": g.copy(), "meta": meta})
        if f < best["f"]:
            best.update({"f": f, "x": xc.copy(), "g": g.copy(), "meta": meta})
        return f, g

    res = minimize(
        fun_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=problem.bounds,
        options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxcor": 30},
    )
    x_fin = np.clip(np.asarray(res.x, dtype=np.float64), problem.bounds[:, 0], problem.bounds[:, 1])
    # Always verify independently with cold-start Mode certificate at x_fin
    try:
        f_fin, g_fin, meta_fin = problem.eval_obj_grad(x_fin, warm=False)
        kkt = projected_grad_inf(g_fin, x_fin, problem.bounds)
        b_hits = count_boundary_hits(x_fin, problem.bounds, problem.blocks)
        final_ok = True
        final_err = None
    except Exception as exc:
        f_fin, g_fin, meta_fin, kkt, b_hits = None, None, None, None, None
        final_ok = False
        final_err = str(exc)[:300]

    # Also evaluate initial objective cleanly
    try:
        f_init, _, _ = problem.eval_obj_grad(x0, warm=False)
        ll_init = -float(f_init)
    except Exception:
        ll_init = None

    msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
    dt_s = time.perf_counter() - t0
    return {
        "engine": "laplace",
        "ok": bool(final_ok and meta_fin is not None and meta_fin["cert_ok"]),
        "optimizer_success": bool(res.success),
        "optimizer_status": int(res.status),
        "optimizer_message": msg[:200],
        "optimizer_nit": int(res.nit),
        "optimizer_nfev": int(res.nfev),
        "n_eval_failures": int(n_eval_fail[0]),
        "failure_messages": fail_msgs,
        "raw0": x0,
        "raw_final": x_fin,
        "log_marg_lik_init": ll_init,
        "log_marg_lik_final": (-float(f_fin) if f_fin is not None else None),
        "obj_final": (float(f_fin) if f_fin is not None else None),
        "projected_grad_inf": kkt,
        "grad_inf": (float(np.max(np.abs(g_fin))) if g_fin is not None and g_fin.size else None),
        "mode_cert": (
            {k: v for k, v in meta_fin.items() if k not in ("params", "z_modes")}
            if meta_fin is not None else None
        ),
        "params": (meta_fin["params"] if meta_fin is not None else None),
        "boundary_hits": b_hits,
        "final_error": final_err,
        "runtime_seconds": float(dt_s),
    }


# ---------------------------------------------------------------------------
# R1: Observed-latent exact Poisson GLM oracle
# ---------------------------------------------------------------------------

def fit_observed_latent_glm(
    Z_true: np.ndarray,
    Y: np.ndarray,
    truth_params: dict[str, Any],
    dt: float = R.DT,
) -> dict[str, Any]:
    """Exact convex Poisson GLM fit for (C, b) given observed true latent Z."""
    t0 = time.perf_counter()
    z = np.asarray(Z_true, dtype=np.float64).reshape(-1)
    y = np.asarray(Y, dtype=np.float64).reshape(-1, Y.shape[-1])
    y_lf = gammaln(y + 1.0)
    logdt = math.log(float(dt))
    M = y.shape[1]
    C_hat = np.empty(M, dtype=np.float64)
    b_hat = np.empty(M, dtype=np.float64)
    max_kkt = 0.0
    all_ok = True
    ll_total = 0.0
    for j in range(M):
        yj = y[:, j]
        y_lf_j = y_lf[:, j]
        b0 = math.log(max(float(np.mean(yj)), 1.0e-3) / float(dt))
        x0 = np.array([0.0, max(min(b0, R.B_BOUNDS[1]), R.B_BOUNDS[0])], dtype=np.float64)
        bnds = [R.C_FREE_BOUNDS, R.B_BOUNDS]

        def nll_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            eta = th[0] * z + th[1]
            if np.any(eta > R.ETA_EXP_CAP):
                return 1.0e300, np.zeros(2)
            lam = np.exp(logdt + eta)
            val = float(np.sum(lam - yj * (logdt + eta) + y_lf_j))
            res_v = lam - yj
            g = np.array([float(np.sum(res_v * z)), float(np.sum(res_v))], dtype=np.float64)
            return val, g

        res = minimize(
            nll_grad, x0, method="L-BFGS-B", jac=True, bounds=bnds,
            options={"maxiter": 200, "ftol": 1.0e-15, "gtol": 1.0e-10},
        )
        val_f, g_f = nll_grad(res.x)
        kkt_j = projected_grad_inf(g_f, res.x, np.asarray(bnds, dtype=np.float64))
        max_kkt = max(max_kkt, kkt_j)
        all_ok = all_ok and bool(res.success and math.isfinite(val_f))
        C_hat[j] = float(res.x[0])
        b_hat[j] = float(res.x[1])
        ll_total -= val_f

    params_hat = {
        "A": float(truth_params["A"]),
        "Q": float(truth_params["Q"]),
        "mu0": float(truth_params["mu0"]),
        "V0": float(truth_params["V0"]),
        "C": C_hat,
        "b": b_hat,
    }
    return {
        "engine": "glm_oracle",
        "ok": bool(all_ok),
        "max_kkt": float(max_kkt),
        "log_lik_final": float(ll_total),
        "params": params_hat,
        "runtime_seconds": float(time.perf_counter() - t0),
    }

"""D1-R Phase 2 R5 module: d=1 non-log-concave NB feasibility & Hessian audit.

Compares three explicit regimes without jitter:
  1. exact_hess_laplace  - exact tridiagonal Hessian Newton + logdet(H_exact)
  2. fisher_mode_laplace - SPD Fisher curvature mode search + exact-Hessian SPD check
                           at the mode (falls back explicitly to logdet(H_fisher) and
                           tags indefinite_at_mode=True, used_fisher_logdet=True)
  3. exact_grid          - exact 1D HMM grid MLE (no log-concavity required)
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, gammaln

from experiments.magi_hg_round import etgi_v1_common as C1
from experiments.magi_hg_round import etgi_v2_d1r_common as P1
from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
from experiments.magi_hg_round import etgi_v2_d1r2_common as R2

LOG2PI = math.log(2.0 * math.pi)
LINK_CODE = {"softplus_nb": 0, "gain_softplus_nb": 1, "exp_linear_nb": 2}


@njit(cache=True)
def _expit_s(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 500.0)))
    e = math.exp(max(x, -500.0))
    return e / (1.0 + e)


@njit(cache=True)
def _log1pexp_s(x):
    if x > 0.0:
        return x + math.log1p(math.exp(-min(x, 500.0)))
    return math.log1p(math.exp(max(x, -500.0)))


@njit(cache=True)
def _link_r5_scalar(x, lcode, gain, tau, width):
    if lcode == 0 or lcode == 1:
        g0 = _log1pexp_s(x)
        s = _expit_s(x)
        if x > 30.0:
            logg0 = math.log(max(x, 1.0e-300))
        elif x < -30.0:
            logg0 = x
        else:
            logg0 = math.log(max(g0, 1.0e-300))
        gs = max(g0, 1.0e-300)
        l1 = s / gs
        l2 = (s * (1.0 - s)) / gs - l1 * l1
        if lcode == 0:
            return g0, logg0, l1, l2
        return gain * g0, math.log(gain) + logg0, l1, l2
    # smooth C^2 exp_linear
    u = (x - tau) / width
    s = _expit_s(u)
    ds = (s * (1.0 - s)) / width
    sp = width * _log1pexp_s(u)
    den = 1.0 + sp
    inv_den = 1.0 / den
    logg = tau + (x - tau) - sp + math.log(den)
    g = math.exp(min(logg, 500.0))
    l1 = 1.0 - s + s * inv_den
    l2 = -ds + ds * inv_den - (s * inv_den) * (s * inv_den)
    return g, logg, l1, l2


@njit(cache=True)
def _eval_r5_fgh(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt, use_fisher):
    T = z.shape[0]; M = C.shape[0]
    invQ = 1.0 / Q
    g = np.zeros(T, dtype=np.float64)
    diag = np.zeros(T, dtype=np.float64)
    sub = np.empty(max(T - 1, 0), dtype=np.float64)
    # stationary V0 = 1, mu0 = 0
    f = 0.5 * (LOG2PI + z[0] * z[0])
    g[0] += z[0]; diag[0] += 1.0
    if T > 1:
        A2Q = A * A * invQ; negAQ = -A * invQ
        f += 0.5 * (T - 1) * (LOG2PI + math.log(Q))
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            f += 0.5 * rt * rt * invQ
            g[t + 1] += rt * invQ; g[t] -= A * rt * invQ
            diag[t] += A2Q; diag[t + 1] += invQ
            sub[t] = negAQ
    for t in range(T):
        zt = z[t]
        for j in range(M):
            cj = C[j]
            eta = cj * zt + b[j]
            gg, logg, l1, l2 = _link_r5_scalar(eta, lcode, gain, tau, width)
            loglam = logdt + logg
            if loglam > 500.0 or not math.isfinite(loglam):
                return False, 0.0, g, diag, sub
            diff = loglam - log_r[j]
            p = _expit_s(diff); q = 1.0 - p
            log_p = -_log1pexp_s(-diff); log_q = -_log1pexp_s(diff)
            yv = y[t, j]; rj = r[j]
            f += y_c[t, j] - rj * log_q - yv * log_p
            d1_loglam = (yv + rj) * p - yv
            g[t] += cj * d1_loglam * l1
            if use_fisher:
                w = rj * p * l1 * l1
            else:
                # exact second deriv wrt eta: (y+r)*p*q*l1^2 + ((y+r)*p - y)*l2
                w = (yv + rj) * p * q * l1 * l1 + d1_loglam * l2
            diag[t] += cj * cj * w
    return math.isfinite(f), f, g, diag, sub


@njit(cache=True)
def _eval_r5_f(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt):
    T = z.shape[0]; M = C.shape[0]
    invQ = 1.0 / Q
    f = 0.5 * (LOG2PI + z[0] * z[0])
    if T > 1:
        f += 0.5 * (T - 1) * (LOG2PI + math.log(Q))
        for t in range(T - 1):
            rt = z[t + 1] - A * z[t]
            f += 0.5 * rt * rt * invQ
    for t in range(T):
        zt = z[t]
        for j in range(M):
            _, logg, _, _ = _link_r5_scalar(C[j] * zt + b[j], lcode, gain, tau, width)
            loglam = logdt + logg
            if loglam > 500.0 or not math.isfinite(loglam):
                return False, 0.0
            diff = loglam - log_r[j]
            log_p = -_log1pexp_s(-diff); log_q = -_log1pexp_s(diff)
            f += y_c[t, j] - r[j] * log_q - y[t, j] * log_p
    return math.isfinite(f), f


@njit(cache=True)
def _tri_chol_first_indef(diag, sub):
    T = diag.shape[0]
    Ld = np.empty(T, dtype=np.float64)
    Ls = np.empty(max(T - 1, 0), dtype=np.float64)
    if diag[0] <= 0.0 or not math.isfinite(diag[0]):
        return False, 0, Ld, Ls
    Ld[0] = math.sqrt(diag[0])
    for t in range(T - 1):
        ls = sub[t] / Ld[t]
        Ls[t] = ls
        rem = diag[t + 1] - ls * ls
        if rem <= 0.0 or not math.isfinite(rem):
            return False, t + 1, Ld, Ls
        Ld[t + 1] = math.sqrt(rem)
    return True, -1, Ld, Ls


@njit(cache=True)
def _solve_r5_mode(z_init, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt, use_fisher, max_iter):
    T = z_init.shape[0]
    z = z_init.copy()
    for it in range(max_iter):
        ok, obj, g, diag, sub = _eval_r5_fgh(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt, use_fisher)
        if not ok:
            return False, 1, -1, z, 0.0, 0.0, 0.0, np.zeros(T)
        spd, bad_t, Ld, Ls = _tri_chol_first_indef(diag, sub)
        if not spd:
            return False, 2, bad_t, z, obj, 0.0, 0.0, Ld
        dz = L1._tri_solve(Ld, Ls, -g)
        g_inf = 0.0; d_max = 1.0; step_inf = 0.0; nd2 = 0.0
        for t in range(T):
            ag = abs(g[t]); g_inf = ag if ag > g_inf else g_inf
            ad = abs(diag[t]); d_max = ad if ad > d_max else d_max
            ast = abs(dz[t]); step_inf = ast if ast > step_inf else step_inf
            nd2 += -g[t] * dz[t]
        nd_err = 0.5 * max(nd2, 0.0); scg = g_inf / d_max
        if nd_err <= R2.MODE_NEWTON_DEC_ERR_TOL and step_inf <= R2.MODE_STEP_INF_TOL and scg <= R2.MODE_SCALED_GRAD_INF_TOL:
            return True, 0, -1, z, obj, nd_err, scg, Ld
        gT = float(np.dot(g, dz))
        if gT >= 0.0:
            return False, 2, -1, z, obj, nd_err, scg, Ld
        alpha = 1.0; acc = False; z_try = np.empty(T)
        for _ in range(40):
            for t in range(T):
                z_try[t] = z[t] + alpha * dz[t]
            okt, objt = _eval_r5_f(z_try, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt)
            if okt and objt <= obj + 1.0e-4 * alpha * gT + 1.0e-12 * max(1.0, abs(obj)):
                z = z_try.copy(); acc = True; break
            alpha *= 0.5
        if not acc:
            return False, 3, -1, z, obj, nd_err, scg, Ld
    return False, 4, -1, z, 0.0, 0.0, 0.0, np.zeros(T)


def build_layout_r5(M: int, link_name: str):
    blocks = [("alpha", 0, 1), ("C_all", 1, 1 + M), ("b", 1 + M, 1 + 2 * M), ("log_r", 1 + 2 * M, 1 + 3 * M)]
    bnds = [R2.ALPHA_BOUNDS] + [R2.C0_UNIT_BOUNDS] + [R2.C_FREE_BOUNDS] * (M - 1) + [R2.B_BOUNDS] * M + [R2.LOG_R_BOUNDS] * M
    pos = 1 + 3 * M
    if link_name == "gain_softplus_nb":
        blocks.append(("log_gain", pos, pos + 1)); bnds.append(R2.LOG_GAIN_BOUNDS)
    elif link_name == "exp_linear_nb":
        blocks.append(("tau", pos, pos + 1)); bnds.append(R2.TAU_BOUNDS)
    return blocks, np.asarray(bnds, dtype=np.float64)


def encode_r5(p: dict[str, Any], blocks, bounds) -> np.ndarray:
    x = np.empty(bounds.shape[0], dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha": x[s] = P1.alpha_from_A(float(p["A"]))
        elif name == "C_all": x[s:e] = p["C"]
        elif name == "b": x[s:e] = p["b"]
        elif name == "log_r": x[s:e] = np.log(np.maximum(p["r"], 1.0e-30))
        elif name == "log_gain": x[s] = math.log(max(float(p["gain"]), 1.0e-30))
        elif name == "tau": x[s] = float(p["tau"])
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def decode_r5(x: np.ndarray, blocks, link_name: str) -> dict[str, Any]:
    A = 0.0; C = b = r = None; gain = 1.0; tau = 0.0
    for name, s, e in blocks:
        if name == "alpha": A = P1.A_from_alpha(float(x[s]))
        elif name == "C_all": C = np.asarray(x[s:e], dtype=np.float64).copy()
        elif name == "b": b = np.asarray(x[s:e], dtype=np.float64).copy()
        elif name == "log_r": r = np.exp(np.asarray(x[s:e], dtype=np.float64))
        elif name == "log_gain": gain = math.exp(float(x[s]))
        elif name == "tau": tau = float(x[s])
    return {"A": A, "Q": max(1.0 - A * A, 1.0e-15), "mu0": 0.0, "V0": 1.0, "C": C, "b": b, "r": r, "gain": gain, "tau": tau, "link_name": link_name}


def make_init_r5(truth: dict[str, Any], blocks, bounds, tier: str, seed_key) -> np.ndarray:
    rng = np.random.default_rng(R2.d1r2_seed("init_r5", tier, *seed_key))
    if tier == "local":
        eps = lambda: float(np.clip(rng.standard_normal(), -2.0, 2.0))
        p0 = {
            "A": float(np.clip(truth["A"] + 0.08 * eps(), -0.95, 0.95)),
            "C": np.array([v * (1.0 + 0.10 * eps()) for v in truth["C"]]),
            "b": np.array([v + 0.10 * eps() for v in truth["b"]]),
            "r": np.array([v * math.exp(0.15 * eps()) for v in truth["r"]]),
            "gain": truth["gain"] * math.exp(0.10 * eps()),
            "tau": truth["tau"] + 0.15 * eps(),
        }
    else:
        uni = lambda: float(rng.uniform(-1.0, 1.0))
        c0 = max(0.05, float(truth["C"][0]) * math.exp(0.50 * uni()))
        p0 = {
            "A": float(np.clip(truth["A"] + 0.35 * uni(), -0.95, 0.95)),
            "C": np.array([c0] + [float(v) + 0.90 * uni() for v in truth["C"][1:]]),
            "b": np.array([float(v) + 1.0 * uni() for v in truth["b"]]),
            "r": np.array([float(v) * math.exp(0.80 * uni()) for v in truth["r"]]),
            "gain": truth["gain"] * math.exp(0.50 * uni()),
            "tau": truth["tau"] + 1.0 * uni(),
        }
    return encode_r5(p0, blocks, bounds)


def eval_grid_r5_ll(Y: np.ndarray, p: dict[str, Any], z_grid: np.ndarray) -> tuple[float, float]:
    T, M = Y.shape
    eta = z_grid[:, None] * p["C"][None, :] + p["b"][None, :]
    _, logg, _, _ = R2.link_eval_r5(eta, p["link_name"], gain=p["gain"], tau=p["tau"])
    loglam = R2.LOGDT + logg
    rv = p["r"]
    diff = loglam - np.log(rv)[None, :]
    log_p = -np.logaddexp(0.0, -diff); log_q = -np.logaddexp(0.0, diff)
    ll_tab = np.ascontiguousarray((Y @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
    y_c = float(np.sum(gammaln(Y + 1.0)) + T * np.sum(gammaln(rv)) - np.sum(gammaln(Y + rv[None, :])))
    T_mat, pi0, _, _ = G1.build_transition_and_prior(z_grid, p["A"], p["Q"], 0.0, 1.0)
    ll_nc, _, bm = G1._hmm_fwd_only_numba(ll_tab, np.ascontiguousarray(T_mat), np.ascontiguousarray(pi0))
    return float(ll_nc - y_c), float(bm)


def fit_r5_engine(Y: np.ndarray, link_name: str, engine: str, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    y = np.asarray(Y, dtype=np.float64)
    if y.ndim == 3:
        y = y[0]
    T, M = y.shape
    y_lf = gammaln(y + 1.0)
    blocks, bounds = build_layout_r5(M, link_name)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), bounds[:, 0], bounds[:, 1])
    lcode = LINK_CODE[link_name]
    z_grid = G1.make_grid(R2.GRID_ZMAX_UNIT, R2.GRID_M_DEFAULT)

    def _fd(fun, x, eps=1.0e-5):
        g = np.empty_like(x)
        for i in range(x.size):
            lo, hi = bounds[i, 0], bounds[i, 1]
            xp = x.copy(); xm = x.copy()
            if x[i] + eps <= hi and x[i] - eps >= lo:
                xp[i] += eps; xm[i] -= eps; g[i] = (fun(xp) - fun(xm)) / (2.0 * eps)
            elif x[i] + eps <= hi:
                xp[i] += eps; g[i] = (fun(xp) - fun(x)) / eps
            else:
                xm[i] -= eps; g[i] = (fun(x) - fun(xm)) / eps
        return g

    if engine == "exact_grid":
        def f_g(x):
            p = decode_r5(x, blocks, link_name)
            ll, _ = eval_grid_r5_ll(y, p, z_grid)
            return -ll
        def fg_g(x):
            try:
                fv = f_g(x); gv = _fd(f_g, x, 1.0e-5)
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg_g, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": 150, "ftol": 1.0e-12, "gtol": 1.0e-5, "maxcor": 20})
        xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        pf = decode_r5(xf, blocks, link_name)
        llf, bm = eval_grid_r5_ll(y, pf, z_grid)
        return {
            "engine": "exact_grid", "ok": bool(bm <= R2.GRID_BOUNDARY_MASS_TOL and math.isfinite(llf)),
            "optimizer_success": bool(res.success), "optimizer_nit": int(res.nit),
            "log_marg_lik_final": float(llf), "max_boundary_mass": float(bm),
            "indefinite_at_mode": False, "used_fisher_logdet": False, "n_hess_indef_during_opt": 0,
            "first_indef_t": None, "params": pf, "runtime_seconds": float(time.perf_counter() - t0),
        }

    use_fisher = (engine == "fisher_mode_laplace")
    n_indef = [0]
    first_bad = [None]
    warm_z = [None]

    def _eval_obj(x, track=True):
        p = decode_r5(x, blocks, link_name)
        rv = np.ascontiguousarray(p["r"], dtype=np.float64); lrv = np.log(rv)
        yc = np.ascontiguousarray(y_lf + gammaln(rv)[None, :] - gammaln(y + rv[None, :]))
        zi = np.ascontiguousarray(warm_z[0]) if warm_z[0] is not None else np.zeros(T, dtype=np.float64)
        ok, rc, bad_t, zn, fn, nde, scg, Ld = _solve_r5_mode(
            zi, y, yc, p["A"], p["Q"], np.ascontiguousarray(p["C"]), np.ascontiguousarray(p["b"]),
            rv, lrv, lcode, float(p["gain"]), float(p["tau"]), R2.EXP_LINEAR_SMOOTH_WIDTH, R2.LOGDT,
            use_fisher, R2.MODE_MAX_ITER,
        )
        if not ok:
            if rc == 2 and track:
                n_indef[0] += 1
                if first_bad[0] is None and bad_t >= 0:
                    first_bad[0] = int(bad_t)
            raise RuntimeError(f"r5_mode_fail rc={rc} bad_t={bad_t}")
        warm_z[0] = zn
        if use_fisher:
            # Check exact Hessian SPD at converged Fisher mode
            ok_e, _, _, d_e, s_e = _eval_r5_fgh(
                zn, y, yc, p["A"], p["Q"], np.ascontiguousarray(p["C"]), np.ascontiguousarray(p["b"]),
                rv, lrv, lcode, float(p["gain"]), float(p["tau"]), R2.EXP_LINEAR_SMOOTH_WIDTH, R2.LOGDT, False
            )
            spd_e, bad_e, Ld_e, _ = _tri_chol_first_indef(d_e, s_e) if ok_e else (False, -1, Ld, np.zeros(0))
            if spd_e:
                ld = 2.0 * float(np.sum(np.log(Ld_e)))
                return float(fn + 0.5 * ld - 0.5 * T * LOG2PI), False, False, -1, p
            if track:
                n_indef[0] += 1
                if first_bad[0] is None and bad_e >= 0:
                    first_bad[0] = int(bad_e)
            ld_f = 2.0 * float(np.sum(np.log(Ld)))
            return float(fn + 0.5 * ld_f - 0.5 * T * LOG2PI), True, True, int(bad_e), p
        ld = 2.0 * float(np.sum(np.log(Ld)))
        return float(fn + 0.5 * ld - 0.5 * T * LOG2PI), False, False, -1, p

    def fg_l(x):
        try:
            fv = _eval_obj(x, track=True)[0]
            gv = _fd(lambda z: _eval_obj(z, track=False)[0], x, 1.0e-5)
            if not (math.isfinite(fv) and np.isfinite(gv).all()):
                return 1.0e300, np.zeros_like(x)
            return fv, gv
        except Exception:
            return 1.0e300, np.zeros_like(x)

    # Verify x0 first
    init_ok = True
    try:
        _eval_obj(x0, track=True)
    except Exception:
        init_ok = False

    if not init_ok:
        return {
            "engine": engine, "ok": False, "optimizer_success": False, "optimizer_nit": 0,
            "failure_reason": "init_mode_hessian_not_spd",
            "log_marg_lik_final": None, "indefinite_at_mode": True, "used_fisher_logdet": False,
            "n_hess_indef_during_opt": int(n_indef[0]), "first_indef_t": first_bad[0],
            "params": None, "runtime_seconds": float(time.perf_counter() - t0),
        }

    res = minimize(fg_l, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": 120, "ftol": 1.0e-11, "gtol": 1.0e-4, "maxcor": 20})
    xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
    warm_z[0] = None
    try:
        ff, indef_m, used_f, bad_m, pf = _eval_obj(xf, track=False)
        return {
            "engine": engine, "ok": True, "optimizer_success": bool(res.success),
            "optimizer_nit": int(res.nit), "log_marg_lik_final": float(-ff),
            "indefinite_at_mode": bool(indef_m), "used_fisher_logdet": bool(used_f),
            "n_hess_indef_during_opt": int(n_indef[0]),
            "first_indef_t": (int(bad_m) if bad_m >= 0 else first_bad[0]),
            "params": pf, "runtime_seconds": float(time.perf_counter() - t0),
        }
    except Exception as exc:
        return {
            "engine": engine, "ok": False, "optimizer_success": False, "optimizer_nit": int(res.nit),
            "failure_reason": str(exc)[:120], "log_marg_lik_final": None,
            "indefinite_at_mode": True, "used_fisher_logdet": False,
            "n_hess_indef_during_opt": int(n_indef[0]), "first_indef_t": first_bad[0],
            "params": None, "runtime_seconds": float(time.perf_counter() - t0),
        }


def eval_r5_truth_nll(Y_test: np.ndarray, p: dict[str, Any]) -> float | None:
    y = Y_test[0] if Y_test.ndim == 3 else Y_test
    ll, _ = eval_grid_r5_ll(y, p, G1.make_grid(R2.GRID_ZMAX_UNIT, R2.GRID_M_DEFAULT))
    return float(-ll / float(y.shape[0] * y.shape[1])) if math.isfinite(ll) else None

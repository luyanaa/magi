"""D1-R Phase 3 R5 module: LM-damped exact Newton + split failure codes + exact grid grad.

Three explicit regimes (zero silent jitter, zero silent Fisher fallback):
  1. lm_exact_hess_laplace       - LM-damped exact Newton mode search; accepts ONLY
                                   undamped exact H > 0 meeting the unified Mode cert.
  2. lm_explicit_fisher_fallback - Same LM-damped exact Newton mode search; falls back
                                   explicitly to logdet(H_fisher) ONLY when the converged
                                   stationary mode truly has indefinite undamped H_exact.
  3. exact_grid                  - Exact 1D HMM grid MLE with exact Fisher-identity
                                   analytic gradients for all parameters incl. log_gain/tau.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

from experiments.magi_hg_round import etgi_v2_d1r_common as P1
from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
from experiments.magi_hg_round import etgi_v2_d1r2_r5 as R5
from experiments.magi_hg_round import etgi_v2_d1r3_common as R3

LOG2PI = math.log(2.0 * math.pi)
RC_TO_CODE = {
    0: "ok",
    1: "eval_overflow",
    2: "mode_hessian_not_spd",
    3: "mode_backtrack",
    4: "mode_maxiter",
}


@njit(cache=True)
def _solve_r5_mode_lm(
    z_init, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt,
    max_iter, nd_err_tol, step_inf_tol, scaled_grad_tol, stat_scg_tol,
):
    """LM-damped exact Newton mode solver with mandatory undamped exact-Hessian verification."""
    T = z_init.shape[0]
    z = z_init.copy()
    mu = 0.0
    n_damped = 0
    n_indef_hit = 0
    first_bad = -1

    for it in range(max_iter):
        ok, obj, g, diag, sub = R5._eval_r5_fgh(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt, False)
        if not ok:
            return False, 1, first_bad, z, 0.0, 0.0, 0.0, n_damped, n_indef_hit, np.zeros(T)

        g_inf = 0.0
        d_max = 1.0
        for t in range(T):
            ag = abs(g[t])
            if ag > g_inf:
                g_inf = ag
            ad = abs(diag[t])
            if ad > d_max:
                d_max = ad
        scg = g_inf / d_max

        spd_exact, bad_t, Ld, Ls = R5._tri_chol_first_indef(diag, sub)
        if not spd_exact:
            n_indef_hit += 1
            if first_bad < 0 and bad_t >= 0:
                first_bad = bad_t
            # Stationary point with genuinely indefinite undamped exact Hessian
            if scg <= stat_scg_tol:
                return False, 2, bad_t, z, obj, 0.0, scg, n_damped, n_indef_hit, Ld

        # Try undamped exact Newton step whenever SPD and mu == 0 (or stationary polish)
        step_done = False
        if spd_exact and (mu == 0.0 or scg <= stat_scg_tol):
            dz = L1._tri_solve(Ld, Ls, -g)
            step_inf = 0.0
            nd2 = 0.0
            for t in range(T):
                ast = abs(dz[t])
                if ast > step_inf:
                    step_inf = ast
                nd2 += -g[t] * dz[t]
            nd_err = 0.5 * max(nd2, 0.0)
            if nd_err <= nd_err_tol and step_inf <= step_inf_tol and scg <= scaled_grad_tol:
                return True, 0, -1, z, obj, nd_err, scg, n_damped, n_indef_hit, Ld
            gT = float(np.dot(g, dz))
            if gT < 0.0:
                alpha = 1.0
                z_try = np.empty(T, dtype=np.float64)
                for _ in range(30):
                    for t in range(T):
                        z_try[t] = z[t] + alpha * dz[t]
                    okt, objt = R5._eval_r5_f(z_try, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt)
                    if okt and objt <= obj + 1.0e-4 * alpha * gT + 1.0e-12 * max(1.0, abs(obj)):
                        z = z_try.copy()
                        mu = 0.0
                        step_done = True
                        break
                    alpha *= 0.5

        if step_done:
            continue

        # LM adaptive diagonal damping on exact Hessian
        mu_try = mu if mu >= 1.0e-4 else 1.0e-4
        accepted = False
        z_try = np.empty(T, dtype=np.float64)
        diag_d = np.empty(T, dtype=np.float64)
        while mu_try <= 1.0e10:
            shift = mu_try * d_max
            for t in range(T):
                diag_d[t] = diag[t] + shift
            spd_d, _, Ld_d, Ls_d = R5._tri_chol_first_indef(diag_d, sub)
            if spd_d:
                dz = L1._tri_solve(Ld_d, Ls_d, -g)
                gT = float(np.dot(g, dz))
                if gT < 0.0:
                    alpha = 1.0
                    for _ in range(25):
                        for t in range(T):
                            z_try[t] = z[t] + alpha * dz[t]
                        okt, objt = R5._eval_r5_f(z_try, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt)
                        if okt and objt <= obj + 1.0e-4 * alpha * gT + 1.0e-12 * max(1.0, abs(obj)):
                            z = z_try.copy()
                            n_damped += 1
                            mu = mu_try * 0.2
                            if mu < 1.0e-7:
                                mu = 0.0
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
            mu_try *= 10.0

        if not accepted:
            if not spd_exact:
                return False, 2, bad_t, z, obj, 0.0, scg, n_damped, n_indef_hit, Ld
            return False, 3, first_bad, z, obj, 0.0, scg, n_damped, n_indef_hit, Ld

    # Post-loop check: undamped exact Hessian & Mode certificate
    ok, obj, g, diag, sub = R5._eval_r5_fgh(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, width, logdt, False)
    if not ok:
        return False, 1, first_bad, z, 0.0, 0.0, 0.0, n_damped, n_indef_hit, np.zeros(T)
    g_inf = 0.0
    d_max = 1.0
    for t in range(T):
        ag = abs(g[t]); g_inf = ag if ag > g_inf else g_inf
        ad = abs(diag[t]); d_max = ad if ad > d_max else d_max
    scg = g_inf / d_max
    spd_exact, bad_t, Ld, Ls = R5._tri_chol_first_indef(diag, sub)
    if not spd_exact:
        if scg <= stat_scg_tol:
            return False, 2, bad_t, z, obj, 0.0, scg, n_damped, n_indef_hit, Ld
        return False, 4, bad_t, z, obj, 0.0, scg, n_damped, n_indef_hit, Ld
    dz = L1._tri_solve(Ld, Ls, -g)
    step_inf = 0.0
    nd2 = 0.0
    for t in range(T):
        ast = abs(dz[t]); step_inf = ast if ast > step_inf else step_inf
        nd2 += -g[t] * dz[t]
    nd_err = 0.5 * max(nd2, 0.0)
    okc = nd_err <= nd_err_tol and step_inf <= step_inf_tol and scg <= scaled_grad_tol
    return okc, (0 if okc else 4), -1, z, obj, nd_err, scg, n_damped, n_indef_hit, Ld


def _fisher_logdet_at_mode(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau) -> tuple[bool, float]:
    ok, _, _, d_f, s_f = R5._eval_r5_fgh(z, y, y_c, A, Q, C, b, r, log_r, lcode, gain, tau, R3.EXP_LINEAR_SMOOTH_WIDTH, R3.LOGDT, True)
    if not ok:
        return False, 0.0
    spd_f, _, Ld_f, _ = R5._tri_chol_first_indef(d_f, s_f)
    if not spd_f:
        return False, 0.0
    return True, 2.0 * float(np.sum(np.log(Ld_f)))


def eval_grid_r5_obj_grad(y: np.ndarray, raw: np.ndarray, blocks, link_name: str, z_grid: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Exact 1D HMM marginal NLL & Fisher-identity analytic gradient for R5 NB links."""
    T, M = y.shape
    p = R5.decode_r5(raw, blocks, link_name)
    A, Q = p["A"], p["Q"]
    C = p["C"]; b = p["b"]; rv = p["r"]
    gain = float(p["gain"]); tau = float(p["tau"])
    eta = z_grid[:, None] * C[None, :] + b[None, :]
    _, logg, l1, _ = R3.link_eval_r5(eta, link_name, gain=gain, tau=tau)
    loglam = R3.LOGDT + logg
    lrv = np.log(rv)
    diff = loglam - lrv[None, :]
    p_nb = expit(diff)
    q_nb = 1.0 - p_nb
    log_p = -np.logaddexp(0.0, -diff)
    log_q = -np.logaddexp(0.0, diff)
    ll_tab = np.ascontiguousarray((y @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
    y_c = float(np.sum(gammaln(y + 1.0)) + T * np.sum(gammaln(rv)) - np.sum(gammaln(y + rv[None, :])))
    T_mat, pi0, diff_T, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, 1.0)
    T_c = np.ascontiguousarray(T_mat)
    pi0_c = np.ascontiguousarray(pi0)
    ll_nc, gam, bm, u_fb, ap = G1._hmm_fb_traj_numba(ll_tab, T_c, pi0_c)
    G_sum = np.sum(gam, axis=0)
    GY = gam.T @ y
    xi_sum = (ap.T @ u_fb) * T_c if T > 1 else np.zeros_like(T_c)
    log_marg = float(ll_nc - y_c)

    # score wrt loglam: y*q_nb - r*p_nb
    score_loglam = GY * q_nb - G_sum[:, None] * (rv[None, :] * p_nb)
    score_eta = score_loglam * l1
    dl_db = np.sum(score_eta, axis=0)
    dl_dC = np.sum(score_eta * z_grid[:, None], axis=0)
    psi_part = np.sum(digamma(y + rv[None, :]), axis=0) - float(T) * digamma(rv)
    dl_dlogr = rv * (psi_part + np.sum(G_sum[:, None] * (log_q + p_nb), axis=0)) - np.sum(GY * q_nb, axis=0)
    dl_dloggain = float(np.sum(score_loglam)) if link_name == "gain_softplus_nb" else 0.0
    dl_dtau = float(np.sum(score_loglam * (1.0 - l1))) if link_name == "exp_linear_nb" else 0.0

    dl_dA = dl_dQ = 0.0
    if T > 1:
        row_xi = np.sum(xi_sum, axis=1)
        dlogT_A = (diff_T * z_grid[:, None]) / Q
        dl_dA = float(np.sum(xi_sum * dlogT_A) - np.sum(row_xi * np.sum(T_c * dlogT_A, axis=1)))
        dlogT_Q = 0.5 * (diff_T * diff_T) / (Q * Q)
        dl_dQ = float(np.sum(xi_sum * dlogT_Q) - np.sum(row_xi * np.sum(T_c * dlogT_Q, axis=1)))

    gA_tot = (-dl_dA) + (-dl_dQ) * (-2.0 * A)
    alpha = P1.alpha_from_A(A)
    g_raw = np.empty(raw.shape[0], dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha": g_raw[s] = gA_tot * P1.dA_dalpha(alpha)
        elif name == "C_all": g_raw[s:e] = -dl_dC
        elif name == "b": g_raw[s:e] = -dl_db
        elif name == "log_r": g_raw[s:e] = -dl_dlogr
        elif name == "log_gain": g_raw[s] = -dl_dloggain
        elif name == "tau": g_raw[s] = -dl_dtau
    return -log_marg, g_raw, float(bm)


def fit_r5_lm_engine(Y: np.ndarray, link_name: str, engine: str, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    y = np.asarray(Y, dtype=np.float64)
    if y.ndim == 3:
        y = y[0]
    T, M = y.shape
    y_lf = gammaln(y + 1.0)
    blocks, bounds = R5.build_layout_r5(M, link_name)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), bounds[:, 0], bounds[:, 1])
    lcode = R5.LINK_CODE[link_name]
    z_grid = G1.make_grid(R3.GRID_ZMAX_UNIT, R3.GRID_M_DEFAULT)

    if engine == "exact_grid":
        def fg_g(x):
            try:
                fv, gv, _ = eval_grid_r5_obj_grad(y, x, blocks, link_name, z_grid)
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg_g, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": R3.OPT_MAXITER, "ftol": R3.OPT_FTOL, "gtol": R3.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        ff, _, bm = eval_grid_r5_obj_grad(y, xf, blocks, link_name, z_grid)
        pf = R5.decode_r5(xf, blocks, link_name)
        ok = bool(bm <= R3.GRID_BOUNDARY_MASS_TOL and math.isfinite(ff))
        return {
            "engine": "exact_grid", "ok": ok, "optimizer_success": bool(res.success),
            "failure_code": ("ok" if ok else "eval_overflow"),
            "indefinite_at_mode": False, "used_fisher_logdet": False,
            "n_lm_damped_steps": 0, "n_mode_indef_during_opt": 0, "first_indef_t": None,
            "log_marg_lik_final": float(-ff), "max_boundary_mass": float(bm),
            "params": pf, "runtime_seconds": float(time.perf_counter() - t0),
        }

    allow_fisher = (engine == "lm_explicit_fisher_fallback")
    tot_damped = [0]
    tot_indef_opt = [0]
    first_bad = [None]
    warm_z = [None]

    def _eval_obj(x, track=True):
        p = R5.decode_r5(x, blocks, link_name)
        rv = np.ascontiguousarray(p["r"], dtype=np.float64); lrv = np.log(rv)
        yc = np.ascontiguousarray(y_lf + gammaln(rv)[None, :] - gammaln(y + rv[None, :]))
        zi = np.ascontiguousarray(warm_z[0]) if warm_z[0] is not None else np.zeros(T, dtype=np.float64)
        ok, rc, bad_t, zn, fn, nde, scg, n_dmp, n_ind, Ld = _solve_r5_mode_lm(
            zi, y, yc, p["A"], p["Q"], np.ascontiguousarray(p["C"]), np.ascontiguousarray(p["b"]),
            rv, lrv, lcode, float(p["gain"]), float(p["tau"]), R3.EXP_LINEAR_SMOOTH_WIDTH, R3.LOGDT,
            R3.R5_LM_MAX_ITER, R3.MODE_NEWTON_DEC_ERR_TOL, R3.MODE_STEP_INF_TOL,
            R3.MODE_SCALED_GRAD_INF_TOL, R3.R5_LM_STATIONARY_SCG_TOL,
        )
        if track:
            tot_damped[0] += int(n_dmp)
            tot_indef_opt[0] += int(n_ind)
            if first_bad[0] is None and bad_t >= 0:
                first_bad[0] = int(bad_t)
        if ok:
            warm_z[0] = zn
            ld = 2.0 * float(np.sum(np.log(Ld)))
            return float(fn + 0.5 * ld - 0.5 * T * LOG2PI), 0, False, False, -1, p
        if rc == 2 and allow_fisher:
            ok_f, ld_f = _fisher_logdet_at_mode(zn, y, yc, p["A"], p["Q"], np.ascontiguousarray(p["C"]), np.ascontiguousarray(p["b"]), rv, lrv, lcode, float(p["gain"]), float(p["tau"]))
            if ok_f:
                warm_z[0] = zn
                return float(fn + 0.5 * ld_f - 0.5 * T * LOG2PI), 0, True, True, int(bad_t), p
        return 1.0e300, int(rc), (rc == 2), False, int(bad_t), None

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

    def fg_l(x):
        fv, rc, _, _, _, _ = _eval_obj(x, track=True)
        if rc != 0 or not math.isfinite(fv):
            return 1.0e300, np.zeros_like(x)
        zb = warm_z[0]
        def f_sub(z_x):
            val, rcs, _, _, _, _ = _eval_obj(z_x, track=False)
            warm_z[0] = zb
            if rcs != 0 or not math.isfinite(val):
                raise RuntimeError("fd_fail")
            return val
        try:
            gv = _fd(f_sub, x, 1.0e-5)
        except Exception:
            return 1.0e300, np.zeros_like(x)
        if not np.isfinite(gv).all():
            return 1.0e300, np.zeros_like(x)
        return fv, gv

    fv0, rc0, indef0, used_f0, bad0, _ = _eval_obj(x0, track=True)
    if rc0 != 0 or not math.isfinite(fv0):
        return {
            "engine": engine, "ok": False, "optimizer_success": False,
            "failure_code": RC_TO_CODE.get(rc0, "mode_maxiter"),
            "indefinite_at_mode": bool(indef0), "used_fisher_logdet": False,
            "n_lm_damped_steps": int(tot_damped[0]), "n_mode_indef_during_opt": int(tot_indef_opt[0]),
            "first_indef_t": (int(bad0) if bad0 >= 0 else first_bad[0]),
            "log_marg_lik_final": None, "params": None,
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    res = minimize(fg_l, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": 120, "ftol": 1.0e-11, "gtol": 1.0e-4, "maxcor": 20})
    xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
    warm_z[0] = None
    ff, rcf, indeff, used_ff, badf, pf = _eval_obj(xf, track=False)
    if rcf == 0 and math.isfinite(ff):
        return {
            "engine": engine, "ok": True, "optimizer_success": bool(res.success),
            "failure_code": "ok",
            "indefinite_at_mode": bool(indeff), "used_fisher_logdet": bool(used_ff),
            "n_lm_damped_steps": int(tot_damped[0]), "n_mode_indef_during_opt": int(tot_indef_opt[0]),
            "first_indef_t": (int(badf) if badf >= 0 else first_bad[0]),
            "log_marg_lik_final": float(-ff), "params": pf,
            "runtime_seconds": float(time.perf_counter() - t0),
        }
    return {
        "engine": engine, "ok": False, "optimizer_success": False,
        "failure_code": RC_TO_CODE.get(rcf, "mode_maxiter"),
        "indefinite_at_mode": bool(indeff), "used_fisher_logdet": False,
        "n_lm_damped_steps": int(tot_damped[0]), "n_mode_indef_during_opt": int(tot_indef_opt[0]),
        "first_indef_t": (int(badf) if badf >= 0 else first_bad[0]),
        "log_marg_lik_final": None, "params": None,
        "runtime_seconds": float(time.perf_counter() - t0),
    }

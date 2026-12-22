#!/usr/bin/env python3
"""ETGI v2 D1 synthetic recovery audit under the single smooth exp_linear law.

This is the v2 recode of v1 D, using new D1 seed namespaces and the smooth
exp_linear law (width 0.05) everywhere in v2 likelihood, gradient, moments,
predictive NLL, and synthetic count generation.  It does not run P1/P2 or any
real-panel joint fit and never promotes.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.special import logsumexp

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_d1_common as D1
from experiments.magi_hg_round import etgi_v2_laplace as L2


def _native(obj):
    if isinstance(obj, dict):
        return {str(k): _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_native(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _finite_scalar(x) -> bool:
    return bool(x is not None and isinstance(x, (int, float, np.integer, np.floating))
                and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x)))


def _array_finite(x) -> bool:
    if x is None:
        return False
    try:
        a = np.asarray(x, dtype=np.float64)
    except Exception:
        return False
    return bool(np.isfinite(a).all())


def _mat_native(a):
    return [[(_native(float(x)) if math.isfinite(float(x)) else None)
             for x in row] for row in np.asarray(a, dtype=np.float64)]


def _vec_native(a):
    return [(_native(float(x)) if math.isfinite(float(x)) else None)
            for x in np.asarray(a, dtype=np.float64).reshape(-1)]


def _params_native(params):
    if params is None:
        return None
    out = {}
    for k, v in params.items():
        if k in ("A", "Q", "V0", "C"):
            out[k] = _mat_native(v)
        elif k in ("mu0", "b", "r"):
            out[k] = _vec_native(v)
        elif k in ("gain", "tau", "pivot_rows"):
            out[k] = _native(v)
    return out


# ---------------------------------------------------------------------------
# Synthetic truth and counts (v2 smooth exp_linear generator)
# ---------------------------------------------------------------------------
def _lower_factor(rng, dim, diag_lo, diag_hi, off_lo, off_hi):
    """Row-wise lower-triangular Cholesky factor with fixed draw order."""
    dim = int(dim)
    Lm = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        Lm[i, i] = float(rng.uniform(diag_lo, diag_hi))
        for j in range(i):
            Lm[i, j] = float(rng.uniform(off_lo, off_hi))
    return Lm


def draw_truth_params(truth_name, link, family, d, seed):
    d = int(d)
    m = int(D1.D1_M)
    rng = np.random.default_rng(D1.d1_seed_init(truth_name, d, seed))
    A = np.asarray(rng.standard_normal((d, d)), dtype=np.float64)
    rad = float(np.max(np.abs(np.linalg.eigvals(A)))) if d > 0 else 0.0
    if not math.isfinite(rad):
        raise RuntimeError("non-finite spectral radius while drawing truth A")
    if rad > 0.0:
        A = A * (0.5 / rad)
    maxabs = float(np.max(np.abs(A))) if A.size else 0.0
    if maxabs > 2.0:
        A = A * (2.0 / maxabs)
    if d == m + 1:
        Lq = _lower_factor(rng, m, 0.25, 0.75, -0.2, 0.2)
        Q_low = C.sym(Lq @ Lq.T)
        Q = np.zeros((d, d), dtype=np.float64)
        Q[:m, :m] = Q_low
        Q[m, m] = float(C.PARAM_Q_HIDDEN_VAR)
    else:
        Lq = _lower_factor(rng, d, 0.25, 0.75, -0.2, 0.2)
        Q = C.sym(Lq @ Lq.T)
    Lv = _lower_factor(rng, d, 0.30, 0.80, -0.15, 0.15)
    V0 = C.sym(Lv @ Lv.T)
    mu0 = np.asarray(rng.uniform(-0.5, 0.5, size=d), dtype=np.float64)
    Cm = np.zeros((m, d), dtype=np.float64)
    if d <= m:
        Cm[:d, :d] = np.eye(d)
        if m > d:
            Cm[d:, :] = np.asarray(
                rng.uniform(-0.7, 0.7, size=((m - d) * d)),
                dtype=np.float64).reshape(m - d, d)
    else:
        if d != m + 1:
            raise ValueError("truth generator supports d <= m or d == m+1")
        Cm[:, :m] = np.eye(m)
    b = np.asarray(rng.uniform(-2.0, 2.0, size=m), dtype=np.float64)
    r = None
    if family == "nb":
        r = np.exp(np.asarray(
            rng.uniform(math.log(0.5), math.log(20.0), size=m),
            dtype=np.float64))
    gain = 1.0
    if link == "gain_softplus":
        gain = float(rng.uniform(0.5, 2.0))
    tau = 0.0
    if link == "exp_linear":
        tau = float(rng.uniform(-1.0, 1.0))
    params = {
        "A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": Cm, "b": b,
        "gain": gain, "tau": tau,
    }
    if r is not None:
        params["r"] = r
    return params


def _draw_counts_v2(rng, z, A, Q_chol, Cm, b, link, family, gain, tau,
                    n_steps, r=None):
    """Fixed order: evaluate eta_t, draw Y_t, then draw z_{t+1}."""
    d = z.shape[0]
    m = b.shape[0]
    Y = np.empty((int(n_steps), m), dtype=np.float64)
    for t in range(int(n_steps)):
        eta = Cm @ z + b
        if link == "exp_linear":
            g, _, _, _, _ = L2.smooth_exp_linear_eval(
                eta, tau, width=D1.EXP_LINEAR_SMOOTH_WIDTH)
        else:
            g, _, _, _ = C.link_eval(eta, link, gain, tau)
        lam = C.DT * g
        if not (np.isfinite(lam).all() and np.max(lam) > 0.0):
            raise RuntimeError("non-finite/non-positive lambda while drawing counts")
        if float(np.max(lam)) > 1.0e90:
            raise RuntimeError("lambda exceeds numerical domain while drawing counts")
        if family == "poisson":
            Y[t] = rng.poisson(lam).astype(np.float64)
        elif family == "nb":
            p = (np.asarray(r, dtype=np.float64) /
                 (np.asarray(r, dtype=np.float64) + np.maximum(lam, 1e-300)))
            if not (np.isfinite(p).all() and np.all(p > 0.0) and np.all(p <= 1.0)):
                raise RuntimeError("invalid NB probability while drawing counts")
            Y[t] = rng.negative_binomial(r, p).astype(np.float64)
        else:
            raise ValueError(f"unknown family {family}")
        noise = Q_chol @ rng.standard_normal(d)
        z = A @ z + noise
    return Y


def simulate_counts_for_truth_v2(truth_name, params, link, family, d, seed,
                                 n_steps):
    d = int(d)
    rng = np.random.default_rng(D1.d1_seed_synth(truth_name, d, seed))
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Lv = np.linalg.cholesky(C.sym(V0))
    Lq = np.linalg.cholesky(C.sym(Q))
    z0 = mu0 + Lv @ rng.standard_normal(d)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    return _draw_counts_v2(
        rng, z0, A, Lq, Cm, b, link, family,
        float(params.get("gain", 1.0)), float(params.get("tau", 0.0)),
        int(n_steps), r=r,
    )


def simulate_test_stationary_v2(truth_name, params, link, family, d, seed):
    d = int(d)
    rng = np.random.default_rng(D1.d1_seed_test(truth_name, d, seed))
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = C.solve_discrete_lyapunov(A, Q)
    Lp = np.linalg.cholesky(C.sym(Pinf))
    Lq = np.linalg.cholesky(C.sym(Q))
    z0 = Lp @ rng.standard_normal(d)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    return _draw_counts_v2(
        rng, z0, A, Lq, Cm, b, link, family,
        float(params.get("gain", 1.0)), float(params.get("tau", 0.0)),
        int(D1.D1_TEST_T), r=r,
    )


# ---------------------------------------------------------------------------
# Moments, predictive NLL, and identifiability metrics
# ---------------------------------------------------------------------------
def _latent_sets_v2(params):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = C.solve_discrete_lyapunov(A, Q)
    out = {}
    loc_init = Cm @ mu0 + b
    Sig_init = C.sym(Cm @ V0 @ Cm.T)
    loc_stat = b.copy()
    Sig_stat = C.sym(Cm @ Pinf @ Cm.T)
    for label, loc, Sig in (("init", loc_init, Sig_init),
                            ("stationary", loc_stat, Sig_stat)):
        diag = np.diag(Sig)
        if not np.all(np.isfinite(diag)) or np.any(diag < -1e-10):
            raise ValueError(f"invalid latent marginal variance in {label}")
        if not (np.isfinite(loc).all() and np.isfinite(Sig).all()):
            raise ValueError(f"non-finite latent moments in {label}")
        out[label] = {"loc": loc, "Sigma": Sig, "diag": np.maximum(diag, 0.0)}
    return out


def observed_moments_v2(params, link, family, order=D1.D1_GH_MATCH_ORDER):
    """Observed-domain mean/var/cov under the v2 smooth exp_linear law."""
    sets = _latent_sets_v2(params)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    gain = float(params.get("gain", 1.0))
    tau = float(params.get("tau", 0.0))
    out = {}
    for label, item in sets.items():
        loc = np.asarray(item["loc"], dtype=np.float64)
        Sig = np.asarray(item["Sigma"], dtype=np.float64)
        m = loc.shape[0]
        vv = np.asarray(item["diag"], dtype=np.float64)
        if link == "exp_linear":
            sm = L2.smooth_link_nodes(
                loc.reshape(1, m), vv.reshape(1, m), tau,
                order=int(order), dt=C.DT, width=D1.EXP_LINEAR_SMOOTH_WIDTH)
            mean = np.asarray(sm["mean"], dtype=np.float64).reshape(m)
            second = np.asarray(sm["second"], dtype=np.float64).reshape(m)
            latent_var = second - mean * mean
            if family == "nb":
                if r is None or r.shape != (m,):
                    raise ValueError("NB observed moments require r shape (m,)")
                lam_nodes = np.asarray(sm["lam_nodes"], dtype=np.float64)
                weights = np.asarray(sm["gh_weights"], dtype=np.float64)
                disp = np.sum(
                    (lam_nodes * lam_nodes / r.reshape((1, m, 1)))
                    * weights.reshape((1, 1, -1)), axis=-1).reshape(m)
                var = mean + disp + latent_var
            elif family == "poisson":
                var = mean + latent_var
            else:
                raise ValueError(f"unknown family {family}")
        else:
            pred = C.predictive_mixture(
                link, family, loc.reshape(1, m), vv.reshape(1, m),
                np.zeros((1, m), dtype=np.float64), r=r, gain=gain,
                tau=tau, order=int(order), need_tails=False)
            mean = np.asarray(pred["mean"], dtype=np.float64).reshape(m)
            var = np.asarray(pred["var"], dtype=np.float64).reshape(m)
        cov = np.diag(var).astype(np.float64)
        clip_count = 0
        max_excess = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                if link == "exp_linear":
                    pe = L2.smooth_pair_expectation_tau(
                        loc[i], vv[i], loc[j], vv[j], Sig[i, j], tau,
                        order=int(order), dt=C.DT,
                        width=D1.EXP_LINEAR_SMOOTH_WIDTH)
                    eprod = float(pe["expectation"])
                    clip_count += int(pe["rho_clip_count"])
                    max_excess = max(max_excess,
                                     float(pe["max_abs_rho_excess"]))
                else:
                    eprod_raw, _ = C.pair_softplus_expectation(
                        loc[i], vv[i], loc[j], vv[j], Sig[i, j], link,
                        order=int(order), dt=C.DT, gain=gain, tau=tau)
                    eprod = float(eprod_raw)
                cov[i, j] = eprod - float(mean[i]) * float(mean[j])
                cov[j, i] = cov[i, j]
        finite = bool(
            np.isfinite(mean).all() and np.isfinite(var).all()
            and np.isfinite(cov).all() and math.isfinite(max_excess))
        out[label] = {
            "mean": mean, "var": var, "cov": cov,
            "all_finite": finite,
            "rho_clip_count": int(clip_count),
            "max_abs_rho_excess": C.safe_float(max_excess),
            "gh_order": int(order),
            "smooth_width": (float(D1.EXP_LINEAR_SMOOTH_WIDTH)
                             if link == "exp_linear" else None),
        }
    return out


def _rel_vec(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(1e-12, np.abs(b))
    return float(np.max(np.abs(a - b) / denom))


def _rel_frob(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(1e-12, float(np.linalg.norm(b, ord="fro")))
    return float(np.linalg.norm(a - b, ord="fro") / denom)


def predictive_nll_stationary_v2(params, link, family, Y,
                                 order=D1.D1_GH_MATCH_ORDER):
    """Mean stationary marginal predictive NLL under the v2 smooth law."""
    m = int(D1.D1_M)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = C.solve_discrete_lyapunov(A, Q)
    Sig = C.sym(Cm @ Pinf @ Cm.T)
    loc = b.reshape(1, m)
    vv = np.diag(Sig).reshape(1, m)
    if not (np.isfinite(loc).all() and np.isfinite(vv).all()):
        raise ValueError("non-finite stationary eta moments")
    if np.any(vv < -1e-10):
        raise ValueError("invalid stationary eta variance")
    vv = np.maximum(vv, 0.0)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] != m:
        raise ValueError(f"invalid test count shape {Y.shape}")
    if link != "exp_linear":
        r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
        pred = C.predictive_mixture(
            link, family, loc, vv, Y, r=r,
            gain=float(params.get("gain", 1.0)),
            tau=float(params.get("tau", 0.0)),
            order=int(order), need_tails=False)
        nll_arr = np.asarray(pred["nll"], dtype=np.float64)
        if not np.isfinite(nll_arr).all():
            raise ValueError("non-finite predictive NLL")
        return float(np.mean(nll_arr))
    tau = float(params.get("tau", 0.0))
    nodes = L2.smooth_link_nodes(
        loc, vv, tau, order=int(order), dt=C.DT,
        width=D1.EXP_LINEAR_SMOOTH_WIDTH)
    lam = np.asarray(nodes["lam_nodes"], dtype=np.float64)
    weights = np.asarray(nodes["gh_weights"], dtype=np.float64)
    if not (np.isfinite(lam).all() and np.isfinite(weights).all()
            and np.all(weights > 0.0)):
        raise ValueError("non-finite smooth link nodes")
    yy = Y[..., None]
    if family == "poisson":
        lp = C.poisson_logpmf(yy, lam)
    elif family == "nb":
        r = np.asarray(params["r"], dtype=np.float64)
        if r.shape != (m,) or not np.isfinite(r).all() or np.any(r <= 0.0):
            raise ValueError("invalid NB r in predictive NLL")
        lp = C.nb_logpmf(yy, lam, r.reshape((1, m, 1)))
    else:
        raise ValueError(f"unknown family {family}")
    if not np.isfinite(lp).all():
        raise ValueError("non-finite log predictive density")
    logw = np.log(weights).reshape((1, 1, int(order)))
    logpmf = logsumexp(lp + logw, axis=-1)
    if not np.isfinite(logpmf).all():
        raise ValueError("non-finite smooth exp_linear predictive logpmf")
    return float(np.mean(-logpmf))


def _moments_rel_diff(mom_a, mom_b):
    out = {"sets": {}, "all_finite": True,
           "max_relative_difference": None}
    max_rel = 0.0
    all_fin = True
    for label in ("init", "stationary"):
        da = mom_a[label]
        db = mom_b[label]
        mean_rel = _rel_vec(da["mean"], db["mean"])
        var_rel = _rel_vec(da["var"], db["var"])
        cov_rel = _rel_frob(da["cov"], db["cov"])
        fin = bool(
            math.isfinite(mean_rel) and math.isfinite(var_rel)
            and math.isfinite(cov_rel) and da["all_finite"] and db["all_finite"])
        if not fin:
            all_fin = False
        else:
            max_rel = max(max_rel, mean_rel, var_rel, cov_rel)
        out["sets"][label] = {
            "mean_rel": C.safe_float(mean_rel),
            "var_rel": C.safe_float(var_rel),
            "cov_frob_rel": C.safe_float(cov_rel),
            "all_finite": bool(fin),
        }
    out["all_finite"] = bool(all_fin)
    out["max_relative_difference"] = (C.safe_float(max_rel) if all_fin else None)
    return out


# ---------------------------------------------------------------------------
# Tight evaluation summaries and FD
# ---------------------------------------------------------------------------
def _mode_info_native(info):
    if not isinstance(info, dict):
        return None
    return {str(k): _native(v) for k, v in info.items()}


def _tight_exception_summary(exc):
    msg = f"{type(exc).__name__}: {exc}"[:500]
    return {
        "ok": False, "error": msg, "error_type": "exception",
        "mode_converged": False, "mode_reason": "exception",
        "mode_accept": False, "accepted_reason": None,
        "mode_info": None, "mode_iterations": None,
        "mode_max_grad": None, "mode_info_max_grad": None,
        "objective": None, "f_joint": None, "logdet_H": None,
        "newton_decrement": None, "grad_inf": None,
        "grad_finite": False, "z_finite": False,
        "projected_grad_inf": None,
        "projected_error": "exception",
        "projected_rule": "v1_laplace.project_gradient(raw_bounds)",
        "all_finite": False,
    }


def _tight_summary(ev, raw=None, problem=None, compute_projected=True):
    ev = ev if isinstance(ev, dict) else {}
    info = ev.get("mode_info")
    z = ev.get("z")
    grad = ev.get("grad_raw")
    z_fin = bool(z is not None and _array_finite(z))
    grad_fin = bool(grad is not None and _array_finite(grad))
    grad_arr = None
    if grad is not None:
        try:
            grad_arr = np.asarray(grad, dtype=np.float64)
        except Exception:
            grad_arr = None
    max_grad = C.safe_float(ev.get("max_grad"))
    info_max_grad = None
    if isinstance(info, dict):
        info_max_grad = C.safe_float(info.get("max_grad"))
    proj_inf = None
    proj_error = None
    if compute_projected:
        try:
            if raw is None or problem is None:
                raise ValueError("raw/problem unavailable")
            raw_arr = np.asarray(raw, dtype=np.float64).ravel()
            if not np.isfinite(raw_arr).all():
                raise ValueError("non-finite raw")
            if not grad_fin or grad_arr is None or grad_arr.shape != raw_arr.shape:
                raise ValueError("non-finite or wrong-shape grad_raw")
            pg = L.project_gradient(grad_arr, raw_arr, problem.raw_bounds)
            if pg.shape != raw_arr.shape or not np.isfinite(pg).all():
                raise ValueError("non-finite projected gradient")
            proj_inf = float(np.max(np.abs(pg))) if pg.size else 0.0
            if not math.isfinite(proj_inf):
                proj_inf = None
                proj_error = "non-finite projected gradient inf-norm"
        except Exception as exc:
            proj_inf = None
            proj_error = f"{type(exc).__name__}: {exc}"[:300]
    mode_ok = bool(ev.get("ok") is True and ev.get("mode_converged") is True)
    scalar_ok = all(_finite_scalar(v) for v in (
        ev.get("objective"), ev.get("f_joint"), ev.get("logdet_H"),
        ev.get("newton_decrement"), ev.get("max_grad")))
    grad_inf = None
    if grad_fin and grad_arr is not None and grad_arr.size:
        gi = float(np.max(np.abs(grad_arr)))
        grad_inf = C.safe_float(gi)
    all_finite = bool(
        mode_ok and scalar_ok and z_fin and grad_fin
        and (not compute_projected or proj_inf is not None))
    return {
        "ok": bool(ev.get("ok") is True),
        "error": ev.get("error"),
        "error_type": ev.get("error_type"),
        "mode_converged": bool(ev.get("mode_converged") is True),
        "mode_reason": ev.get("mode_reason"),
        "mode_accept": bool(ev.get("mode_accept") is True),
        "accepted_reason": ev.get("accepted_reason"),
        "mode_info": _mode_info_native(info),
        "mode_iterations": _native(info.get("iterations"))
                            if isinstance(info, dict) else None,
        "mode_max_grad": max_grad,
        "mode_info_max_grad": info_max_grad,
        "objective": C.safe_float(ev.get("objective")),
        "f_joint": C.safe_float(ev.get("f_joint")),
        "logdet_H": C.safe_float(ev.get("logdet_H")),
        "newton_decrement": C.safe_float(ev.get("newton_decrement")),
        "grad_inf": grad_inf,
        "grad_finite": bool(grad_fin),
        "z_finite": bool(z_fin),
        "projected_grad_inf": C.safe_float(proj_inf)
                              if proj_inf is not None else None,
        "projected_error": proj_error,
        "projected_rule": "v1_laplace.project_gradient(raw_bounds)",
        "all_finite": bool(all_finite),
    }


def _side_summary(t):
    return {
        "ok": bool(t.get("ok", False)),
        "error": t.get("error"),
        "error_type": t.get("error_type"),
        "mode_converged": bool(t.get("mode_converged", False)),
        "mode_reason": t.get("mode_reason"),
        "mode_iterations": t.get("mode_iterations"),
        "mode_max_grad": t.get("mode_max_grad"),
        "objective": t.get("objective"),
        "all_finite": bool(t.get("all_finite", False)),
        "grad_finite": bool(t.get("grad_finite", False)),
        "z_finite": bool(t.get("z_finite", False)),
    }


def _eval_tight(problem, raw, z_init=None):
    try:
        ev = L2.eval_laplace_tight(
            problem, raw, grad_tol=float(V.MODE_TIGHT_GRAD_TOL),
            step_tol=float(V.MODE_TIGHT_STEP_TOL),
            max_iter=int(V.MODE_TIGHT_MAX_ITER), z_init=z_init,
            warm=False, accept_max_grad=float(V.MODE_ACCEPT_MAX_GRAD),
            require_converged=True)
        return ev, _tight_summary(ev, raw=raw, problem=problem)
    except Exception as exc:
        return None, _tight_exception_summary(exc)


def _fd_check_v2(problem, raw0, truth_name, d, seed):
    raw0 = np.asarray(raw0, dtype=np.float64).ravel()
    ev0, base = _eval_tight(problem, raw0, z_init=None)
    failure = {
        "ok": False, "error": None, "objective": None, "base": base,
        "directions": [], "n_rows_total": 0, "n_rows_finite": 0,
        "n_rows_ok": 0, "max_rel_error": None,
        "tol": float(D1.FD_TOL), "eps_values": [float(x) for x in D1.FD_EPS],
        "comparison_point": "raw0_init_truth_d1_perturbed",
        "all_finite": False,
    }
    if ev0 is None or not base["ok"] or not base["all_finite"]:
        failure["error"] = base.get("error") or "base tight evaluation failed"
        return failure
    g0 = ev0.get("grad_raw")
    z0 = ev0.get("z")
    if g0 is None or not _array_finite(g0):
        failure["error"] = "base analytic gradient unavailable/non-finite"
        return failure
    g0 = np.asarray(g0, dtype=np.float64).ravel()
    if g0.size != raw0.size:
        failure["error"] = "base analytic gradient size mismatch"
        return failure
    if z0 is None or not _array_finite(z0):
        failure["error"] = "base mode z unavailable/non-finite"
        return failure
    obj0 = base.get("objective")
    if not _finite_scalar(obj0):
        failure["error"] = "base objective unavailable/non-finite"
        return failure
    failure["objective"] = C.safe_float(obj0)

    directions = []
    global_ok = True
    global_fin = True
    finite_rels = []
    n_rows_total = 0
    n_rows_finite = 0
    n_rows_ok = 0
    for dir_idx in range(int(D1.FD_DIRS)):
        dir_rec = {
            "dir_index": int(dir_idx), "direction_seed": None,
            "direction_norm": None, "analytic": None,
            "eps_rows": [], "max_rel_error": None,
            "ok": False, "all_finite": False, "error": None,
        }
        try:
            dir_seed = D1.d1_seed_fd(truth_name, int(d), int(seed), int(dir_idx))
            dir_rec["direction_seed"] = int(dir_seed)
            rng = np.random.default_rng(dir_seed)
            v = np.asarray(rng.standard_normal(raw0.size), dtype=np.float64)
            nrm = float(np.linalg.norm(v))
            if not (math.isfinite(nrm) and nrm > 0.0):
                raise ValueError("invalid FD direction norm")
            direction = v / nrm
            analytic = float(np.dot(g0, direction))
            dir_rec["direction_norm"] = C.safe_float(nrm)
            dir_rec["analytic"] = C.safe_float(analytic)
            dir_fin = bool(math.isfinite(analytic))
            dir_ok = bool(dir_fin)
            dir_rels = []
            for eps in D1.FD_EPS:
                eps_f = float(eps)
                plus_raw = raw0 + eps_f * direction
                minus_raw = raw0 - eps_f * direction
                _, plus = _eval_tight(problem, plus_raw, z_init=z0.copy())
                _, minus = _eval_tight(problem, minus_raw, z_init=z0.copy())
                plus_sum = _side_summary(plus)
                minus_sum = _side_summary(minus)
                plus_fin = bool(plus_sum["all_finite"]
                                and _finite_scalar(plus_sum["objective"]))
                minus_fin = bool(minus_sum["all_finite"]
                                 and _finite_scalar(minus_sum["objective"]))
                fd = None
                abs_err = None
                rel = None
                denom = None
                row_fin = False
                row_ok = False
                row_err = None
                if plus_fin and minus_fin and dir_fin:
                    try:
                        fd = float((float(plus_sum["objective"])
                                    - float(minus_sum["objective"])) / (2.0 * eps_f))
                        denom = max(1e-8, abs(fd), abs(analytic))
                        abs_err = abs(fd - analytic)
                        rel = abs_err / denom
                        row_fin = bool(
                            math.isfinite(fd) and math.isfinite(denom)
                            and math.isfinite(abs_err) and math.isfinite(rel))
                    except Exception as exc:
                        row_err = f"{type(exc).__name__}: {exc}"[:240]
                        row_fin = False
                else:
                    if not plus_fin and not minus_fin:
                        row_err = "plus_and_minus_tight_failed"
                    elif not plus_fin:
                        row_err = "plus_tight_failed"
                    elif not minus_fin:
                        row_err = "minus_tight_failed"
                    elif not dir_fin:
                        row_err = "analytic_nonfinite"
                if row_fin:
                    row_ok = bool(rel <= float(D1.FD_TOL))
                    dir_rels.append(rel)
                    finite_rels.append(rel)
                    n_rows_finite += 1
                    if row_ok:
                        n_rows_ok += 1
                    else:
                        dir_ok = False
                else:
                    dir_fin = False
                    dir_ok = False
                    if row_err is None:
                        row_err = "nonfinite_fd_row"
                n_rows_total += 1
                eps_rec = {
                    "eps": eps_f,
                    "finite": bool(row_fin),
                    "ok": bool(row_ok),
                    "fd": C.safe_float(fd) if row_fin else None,
                    "analytic": C.safe_float(analytic)
                                if math.isfinite(analytic) else None,
                    "abs_error": C.safe_float(abs_err) if row_fin else None,
                    "rel_error": C.safe_float(rel) if row_fin else None,
                    "rel_denom": C.safe_float(denom) if row_fin else None,
                    "plus": plus_sum, "minus": minus_sum,
                    "error": row_err,
                }
                eps_rec["all_finite"] = bool(
                    row_fin and plus_sum["all_finite"] and minus_sum["all_finite"])
                eps_rec["ok"] = bool(row_ok and eps_rec["all_finite"])
                dir_rec["eps_rows"].append(eps_rec)
            dir_fin = bool(dir_fin and len(dir_rec["eps_rows"]) == len(D1.FD_EPS)
                           and all(r["all_finite"] for r in dir_rec["eps_rows"]))
            dir_ok = bool(dir_ok and dir_fin and len(dir_rec["eps_rows"]) == len(D1.FD_EPS)
                          and all(r["ok"] for r in dir_rec["eps_rows"]))
            dir_rec["all_finite"] = bool(dir_fin)
            dir_rec["ok"] = bool(dir_ok)
            if dir_fin and len(dir_rels) == len(D1.FD_EPS):
                dir_rec["max_rel_error"] = C.safe_float(max(dir_rels))
            if not dir_ok:
                global_ok = False
            if not dir_fin:
                global_fin = False
                if dir_rec["error"] is None:
                    bad_row = next((r["error"] for r in dir_rec["eps_rows"]
                                    if r["error"] is not None), None)
                    dir_rec["error"] = bad_row or "fd_direction_nonfinite"
        except Exception as exc:
            dir_rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            dir_rec["ok"] = False
            dir_rec["all_finite"] = False
            global_ok = False
            global_fin = False
        directions.append(dir_rec)

    expected_rows = int(D1.FD_DIRS) * len(D1.FD_EPS)
    all_fin = bool(
        base["all_finite"] and global_fin
        and len(directions) == int(D1.FD_DIRS)
        and n_rows_total == expected_rows
        and n_rows_finite == expected_rows
        and all(d["all_finite"] for d in directions)
        and all(r["all_finite"] for d in directions for r in d["eps_rows"]))
    ok = bool(
        all_fin and global_ok
        and len(directions) == int(D1.FD_DIRS)
        and all(d["ok"] for d in directions)
        and n_rows_ok == expected_rows)
    max_rel = None
    if all_fin:
        max_rel = C.safe_float(max(finite_rels)) if finite_rels else 0.0
    err = None
    if not all_fin:
        err = "fd_nonfinite_or_incomplete"
    return {
        "ok": bool(ok), "error": err, "objective": base.get("objective"),
        "base": base, "directions": directions,
        "n_rows_total": int(n_rows_total),
        "n_rows_finite": int(n_rows_finite),
        "n_rows_ok": int(n_rows_ok),
        "max_rel_error": max_rel,
        "tol": float(D1.FD_TOL),
        "eps_values": [float(x) for x in D1.FD_EPS],
        "comparison_point": "raw0_init_truth_d1_perturbed",
        "all_finite": bool(all_fin),
    }


# ---------------------------------------------------------------------------
# Identifiability diagnostic (report-only, no gate)
# ---------------------------------------------------------------------------
def _identifiability_v2(problem, raw_fit, params, link, family, truth_name,
                        d, seed, Y_test):
    out = {
        "directions": [],
        "total_max_relative_difference": None,
        "total_nll_abs_diff_max": None,
        "all_finite": False,
        "error": None,
        "perturb_fraction": float(D1.D1_IDENT_PERTURB_FRAC),
        "n_dirs_expected": int(D1.D1_IDENT_DIRS),
    }
    if params is None or raw_fit is None or not _array_finite(raw_fit):
        out["error"] = "fit params/raw unavailable/non-finite"
        return out
    if Y_test is None or not _array_finite(Y_test):
        out["error"] = "test counts unavailable/non-finite"
        return out
    raw_fit = np.asarray(raw_fit, dtype=np.float64).ravel()
    bounds = np.asarray(problem.raw_bounds, dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape != (raw_fit.size, 2):
        out["error"] = "raw bounds shape mismatch"
        return out
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    if (not np.isfinite(lo).all() or not np.isfinite(hi).all()
            or np.any(lo > hi)):
        out["error"] = "invalid raw bounds"
        return out
    max_rel_list = []
    nll_list = []
    all_fin = True
    n_dirs_fin = 0
    for dir_idx in range(int(D1.D1_IDENT_DIRS)):
        drec = {
            "dir_index": int(dir_idx), "direction_seed": None,
            "step_norm": None, "plus_n_clipped": None,
            "minus_n_clipped": None, "moments_rel_diff": None,
            "nll_plus": None, "nll_minus": None, "nll_abs_diff": None,
            "max_relative_difference": None, "all_finite": False,
            "error": None,
        }
        try:
            dir_seed = D1.d1_seed_ident(truth_name, int(d), int(seed), int(dir_idx))
            drec["direction_seed"] = int(dir_seed)
            rng = np.random.default_rng(dir_seed)
            v = np.asarray(rng.standard_normal(raw_fit.size), dtype=np.float64)
            nrm = float(np.linalg.norm(v))
            if not (math.isfinite(nrm) and nrm > 0.0):
                raise ValueError("invalid identifiability direction norm")
            direction = v / nrm
            step = float(D1.D1_IDENT_PERTURB_FRAC) * (hi - lo) * direction
            plus_pre = raw_fit + step
            minus_pre = raw_fit - step
            plus_raw = np.clip(plus_pre, lo, hi)
            minus_raw = np.clip(minus_pre, lo, hi)
            drec["step_norm"] = C.safe_float(float(np.linalg.norm(step)))
            drec["plus_n_clipped"] = int(np.sum(plus_pre != plus_raw))
            drec["minus_n_clipped"] = int(np.sum(minus_pre != minus_raw))
            if not (_array_finite(plus_raw) and _array_finite(minus_raw)):
                raise ValueError("non-finite perturbed raw")
            p_plus, _ = problem.decode_raw(plus_raw)
            p_minus, _ = problem.decode_raw(minus_raw)
            plus_params_fin = bool(all(_array_finite(vv) for vv in p_plus.values()))
            minus_params_fin = bool(all(_array_finite(vv) for vv in p_minus.values()))
            if not (plus_params_fin and minus_params_fin):
                raise ValueError("non-finite decoded perturbed params")
            mom_plus = observed_moments_v2(p_plus, link, family,
                                           order=D1.D1_GH_MATCH_ORDER)
            mom_minus = observed_moments_v2(p_minus, link, family,
                                            order=D1.D1_GH_MATCH_ORDER)
            rel_diff = _moments_rel_diff(mom_plus, mom_minus)
            nll_plus = predictive_nll_stationary_v2(
                p_plus, link, family, Y_test, order=D1.D1_GH_MATCH_ORDER)
            nll_minus = predictive_nll_stationary_v2(
                p_minus, link, family, Y_test, order=D1.D1_GH_MATCH_ORDER)
            nll_diff = abs(float(nll_plus) - float(nll_minus))
            fin = bool(
                rel_diff["all_finite"] and math.isfinite(nll_plus)
                and math.isfinite(nll_minus) and math.isfinite(nll_diff))
            drec["moments_rel_diff"] = rel_diff
            drec["nll_plus"] = C.safe_float(nll_plus)
            drec["nll_minus"] = C.safe_float(nll_minus)
            drec["nll_abs_diff"] = C.safe_float(nll_diff)
            drec["max_relative_difference"] = rel_diff["max_relative_difference"]
            drec["all_finite"] = bool(fin)
            if fin:
                max_rel_list.append(float(rel_diff["max_relative_difference"]))
                nll_list.append(nll_diff)
                n_dirs_fin += 1
            else:
                all_fin = False
                drec["error"] = "identifiability_nonfinite"
        except Exception as exc:
            drec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            drec["all_finite"] = False
            all_fin = False
        out["directions"].append(drec)
    out["all_finite"] = bool(all_fin
                             and len(out["directions"]) == int(D1.D1_IDENT_DIRS)
                             and n_dirs_fin == int(D1.D1_IDENT_DIRS))
    if out["all_finite"]:
        out["total_max_relative_difference"] = C.safe_float(max(max_rel_list))
        out["total_nll_abs_diff_max"] = C.safe_float(max(nll_list))
    else:
        out["error"] = "one_or_more_identifiability_directions_failed"
    return out


# ---------------------------------------------------------------------------
# Fit and record construction
# ---------------------------------------------------------------------------
def _fit_summary(res, fit_runtime):
    r = res if isinstance(res, dict) else {}
    return {
        "optimizer_success": bool(r.get("optimizer_success", False)),
        "optimizer_status": _native(r.get("optimizer_status")),
        "optimizer_message": r.get("optimizer_message"),
        "optimizer_reason": r.get("optimizer_reason"),
        "optimizer_nit": _native(r.get("optimizer_nit")),
        "optimizer_nfev": _native(r.get("optimizer_nfev")),
        "optimizer_njev": _native(r.get("optimizer_njev")),
        "optimizer_gtol_reached": bool(r.get("optimizer_gtol_reached", False)),
        "optimizer_kkt_history": _native(r.get("optimizer_kkt_history", [])),
        "optimizer_objective_history": _native(
            r.get("optimizer_objective_history", [])),
        "failure_messages": [str(x)[:300] for x in
                             (r.get("failure_messages") or [])[:20]],
        "n_failure_messages": _native(r.get("n_failure_messages", 0)),
        "final_eval_ok": bool(r.get("final_eval_ok", False)),
        "final_error": (str(r.get("final_error"))[:300]
                        if r.get("final_error") is not None else None),
        "objective_final": C.safe_float(r.get("objective_final")),
        "mode_converged": bool(r.get("mode_converged", False)),
        "mode_reason": r.get("mode_reason"),
        "mode_iterations": _native(r.get("mode_iterations")),
        "mode_max_grad": C.safe_float(r.get("mode_max_grad")),
        "mode_info": _mode_info_native(r.get("mode_info")),
        "projected_grad_inf": C.safe_float(r.get("projected_grad_inf")),
        "grad_inf": C.safe_float(r.get("grad_inf")),
        "raw_final": _vec_native(r.get("raw_final"))
                     if r.get("raw_final") is not None else None,
        "all_finite_result": bool(r.get("all_finite", False)),
        "runtime_seconds": C.safe_float(fit_runtime),
    }


def _fit_one(truth_name, link, family, d, seed):
    t0 = time.time()
    truth = draw_truth_params(truth_name, link, family, d, seed)
    Y = simulate_counts_for_truth_v2(
        truth_name, truth, link, family, d, seed, int(D1.D1_T))
    fit_flags = {
        "A": True, "Q": True, "V0": True, "mu0": True,
        "C": True, "b": True,
        "r": bool(family == "nb"),
        "gain": bool(link == "gain_softplus"),
        "tau": bool(link == "exp_linear"),
    }
    base = {
        "A": truth["A"], "Q": truth["Q"], "V0": truth["V0"],
        "mu0": truth["mu0"], "C": truth["C"], "b": truth["b"],
    }
    if family == "nb":
        base["r"] = truth["r"]
    if link == "gain_softplus":
        base["gain"] = float(truth["gain"])
    if link == "exp_linear":
        base["tau"] = float(truth["tau"])
    problem = L2.v2_problem(
        Y, base, family, link, fit_flags, d=int(d), gauge_mode="canonical")
    n_raw = int(problem.n_raw)
    bounds = np.asarray(problem.raw_bounds, dtype=np.float64)
    if bounds.shape != (n_raw, 2) or not np.isfinite(bounds).all():
        raise RuntimeError(f"invalid raw bounds shape/value: {bounds.shape}")
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    if np.any(lo > hi):
        raise RuntimeError("raw bounds lower > upper")
    raw_truth = np.asarray(problem.init_raw(base), dtype=np.float64).ravel()
    if raw_truth.size != n_raw or not np.isfinite(raw_truth).all():
        raise RuntimeError("non-finite truth raw initialization")
    rng_p = np.random.default_rng(D1.d1_seed_perturb(truth_name, int(d), int(seed)))
    g_pert = np.asarray(rng_p.standard_normal(n_raw), dtype=np.float64)
    perturb_norm = float(np.linalg.norm(g_pert))
    step = float(D1.D1_INIT_PERTURB_FRAC) * (hi - lo) * g_pert
    step_norm = float(np.linalg.norm(step))
    raw_pre = raw_truth + step
    raw0 = np.clip(raw_pre, lo, hi)
    n_clipped = int(np.sum(raw_pre != raw0))
    fit_init = {
        "n_raw": int(n_raw),
        "n_clipped": int(n_clipped),
        "perturb_frac": float(D1.D1_INIT_PERTURB_FRAC),
        "perturb_norm": C.safe_float(perturb_norm),
        "step_norm": C.safe_float(step_norm),
        "raw_truth_in_bounds": bool(
            np.all(raw_truth >= lo) and np.all(raw_truth <= hi)),
        "raw0_in_bounds": bool(
            np.all(raw0 >= lo) and np.all(raw0 <= hi)),
        "raw_truth": _vec_native(raw_truth),
        "raw0": _vec_native(raw0),
        "bounds": _native(bounds),
        "all_finite": bool(
            np.isfinite(raw_truth).all() and np.isfinite(raw0).all()
            and np.isfinite(bounds).all() and math.isfinite(perturb_norm)
            and math.isfinite(step_norm)),
        "error": None,
    }
    if not fit_init["all_finite"]:
        fit_init["error"] = "non-finite initial raw perturbation"
        raise RuntimeError(fit_init["error"])

    fd = _fd_check_v2(problem, raw0, truth_name, int(d), int(seed))
    t_fit = time.time()
    res = L.fit_laplace(
        problem, raw0=raw0, maxiter=int(D1.LBFGS_MAXITER),
        ftol=float(D1.LBFGS_FTOL), gtol=float(D1.LBFGS_GTOL),
        memory=int(D1.FIT_LBFGS_MEMORY), step_cap=float(D1.FIT_STEP_CAP_RAW),
    )
    fit_runtime = float(time.time() - t_fit)
    fit = _fit_summary(res, fit_runtime)
    params = res.get("params") if isinstance(res, dict) else None
    params_present = bool(params is not None and isinstance(params, dict))
    params_only_finite = bool(
        params_present and all(_array_finite(vv) for vv in params.values())
        and all(k in params for k in ("A", "Q", "V0", "mu0", "C", "b")))
    if family == "nb":
        params_only_finite = bool(
            params_only_finite and "r" in params and _array_finite(params["r"]))
    if link == "gain_softplus":
        params_only_finite = bool(
            params_only_finite and "gain" in params and _array_finite(params["gain"]))
    if link == "exp_linear":
        params_only_finite = bool(
            params_only_finite and "tau" in params and _array_finite(params["tau"]))

    raw_final = res.get("raw_final") if isinstance(res, dict) else None
    raw_final_ok = False
    raw_final_arr = None
    raw_roundtrip = {
        "ok": False, "params_decode_finite": False,
        "raw_roundtrip_finite": False, "raw_roundtrip_max_abs": None,
        "raw_final_in_bounds": False, "error": None,
    }
    if raw_final is not None:
        try:
            raw_final_arr = np.asarray(raw_final, dtype=np.float64).ravel()
            raw_final_ok = bool(raw_final_arr.size == n_raw
                                and np.isfinite(raw_final_arr).all())
            if raw_final_ok:
                raw_roundtrip["raw_final_in_bounds"] = bool(
                    np.all(raw_final_arr >= lo) and np.all(raw_final_arr <= hi))
                p_dec, _ = problem.decode_raw(raw_final_arr)
                p_dec_fin = bool(all(_array_finite(vv) for vv in p_dec.values()))
                raw_rt = np.asarray(problem.init_raw(p_dec), dtype=np.float64).ravel()
                rt_fin = bool(raw_rt.shape == raw_final_arr.shape
                              and np.isfinite(raw_rt).all())
                rt_max = (float(np.max(np.abs(raw_rt - raw_final_arr)))
                          if rt_fin and raw_rt.size else None)
                raw_roundtrip.update({
                    "ok": bool(p_dec_fin and rt_fin),
                    "params_decode_finite": bool(p_dec_fin),
                    "raw_roundtrip_finite": bool(rt_fin),
                    "raw_roundtrip_max_abs": C.safe_float(rt_max)
                                             if rt_max is not None else None,
                    "error": None if (p_dec_fin and rt_fin) else
                             "decode/raw roundtrip non-finite",
                })
        except Exception as exc:
            raw_roundtrip["error"] = f"{type(exc).__name__}: {exc}"[:300]
    else:
        raw_roundtrip["error"] = "raw_final unavailable"
    params_finite = bool(
        params_only_finite and raw_final_ok and raw_roundtrip["ok"])

    final_tight = None
    if raw_final_ok:
        _, final_tight = _eval_tight(problem, raw_final_arr, z_init=None)
    else:
        final_tight = _tight_exception_summary(
            RuntimeError("raw_final unavailable/non-finite"))
    report_mode_max_grad = fit.get("mode_max_grad")
    tight_mode_max_grad = final_tight.get("mode_max_grad")
    numeric_checks = {
        "fd_ok": bool(fd["ok"]),
        "final_eval_ok": bool(fit["final_eval_ok"] and final_tight["ok"]),
        "mode_converged": bool(fit["mode_converged"]
                               and final_tight["mode_converged"]),
        "mode_max_grad_ok": bool(
            _finite_scalar(report_mode_max_grad)
            and float(report_mode_max_grad) <= float(D1.MODE_GRAD_TOL)
            and _finite_scalar(tight_mode_max_grad)
            and float(tight_mode_max_grad) <= float(D1.MODE_GRAD_TOL)),
        "optimizer_gtol_reached": bool(fit["optimizer_gtol_reached"]),
        "kkt_ok": bool(
            _finite_scalar(final_tight.get("projected_grad_inf"))
            and float(final_tight["projected_grad_inf"]) <= float(D1.KKT_TOL)),
        "result_all_finite": bool(
            fit["all_finite_result"] and final_tight["all_finite"]),
        "params_finite": bool(params_finite),
        "fd_all_finite": bool(fd["all_finite"]),
    }
    numeric_ok = bool(all(numeric_checks.values()))

    test_rec = {
        "nll_true": None, "nll_fit": None, "abs_gap": None,
        "ok": False, "all_finite": False, "error": None,
        "test_shape": [int(D1.D1_TEST_T), int(D1.D1_M)],
        "gh_order": int(D1.D1_GH_MATCH_ORDER),
    }
    recovery = {
        "sets": {}, "mean_rel_max": None, "var_rel_max": None,
        "cov_frob_rel_max": None, "all_finite": False, "error": None,
        "rho_clip_count": None, "max_abs_rho_excess": None,
        "gh_order": int(D1.D1_GH_MATCH_ORDER),
    }
    recovery_ok = False
    Y_test = None
    test_data_error = None
    try:
        Y_test = simulate_test_stationary_v2(
            truth_name, truth, link, family, d, seed)
        if not _array_finite(Y_test):
            raise RuntimeError("non-finite test counts")
    except Exception as exc:
        test_data_error = f"{type(exc).__name__}: {exc}"[:300]
        Y_test = None

    if params_finite:
        try:
            truth_mom = observed_moments_v2(
                truth, link, family, order=D1.D1_GH_MATCH_ORDER)
            fit_mom = observed_moments_v2(
                params, link, family, order=D1.D1_GH_MATCH_ORDER)
            mean_rel = 0.0
            var_rel = 0.0
            cov_rel = 0.0
            sets_fin = True
            clip_total = 0
            excess_max = 0.0
            for label in ("init", "stationary"):
                tm = truth_mom[label]
                fm = fit_mom[label]
                mrel = _rel_vec(fm["mean"], tm["mean"])
                vrel = _rel_vec(fm["var"], tm["var"])
                crel = _rel_frob(fm["cov"], tm["cov"])
                row_fin = bool(
                    tm["all_finite"] and fm["all_finite"]
                    and math.isfinite(mrel) and math.isfinite(vrel)
                    and math.isfinite(crel))
                sets_fin = sets_fin and row_fin
                if row_fin:
                    mean_rel = max(mean_rel, mrel)
                    var_rel = max(var_rel, vrel)
                    cov_rel = max(cov_rel, crel)
                clip_total += int(fm["rho_clip_count"])
                if fm["max_abs_rho_excess"] is not None:
                    excess_max = max(excess_max,
                                     float(fm["max_abs_rho_excess"]))
                recovery["sets"][label] = {
                    "truth_mean": _vec_native(tm["mean"]),
                    "truth_var": _vec_native(tm["var"]),
                    "truth_cov": _mat_native(tm["cov"]),
                    "fit_mean": _vec_native(fm["mean"]),
                    "fit_var": _vec_native(fm["var"]),
                    "fit_cov": _mat_native(fm["cov"]),
                    "mean_rel": C.safe_float(mrel),
                    "var_rel": C.safe_float(vrel),
                    "cov_frob_rel": C.safe_float(crel),
                    "rho_clip_count": int(fm["rho_clip_count"]),
                    "max_abs_rho_excess": fm["max_abs_rho_excess"],
                    "all_finite": bool(row_fin),
                }
            all_recovery_fin = bool(
                sets_fin and math.isfinite(mean_rel)
                and math.isfinite(var_rel) and math.isfinite(cov_rel))
            recovery.update({
                "mean_rel_max": C.safe_float(mean_rel) if all_recovery_fin else None,
                "var_rel_max": C.safe_float(var_rel) if all_recovery_fin else None,
                "cov_frob_rel_max": C.safe_float(cov_rel) if all_recovery_fin else None,
                "rho_clip_count": int(clip_total),
                "max_abs_rho_excess": C.safe_float(excess_max),
                "all_finite": bool(all_recovery_fin),
            })
            recovery_ok = bool(
                all_recovery_fin
                and mean_rel <= float(D1.REC_MEAN_REL_TOL)
                and var_rel <= float(D1.REC_VAR_REL_TOL)
                and cov_rel <= float(D1.REC_COV_FROB_TOL))
        except Exception as exc:
            recovery["error"] = f"{type(exc).__name__}: {exc}"[:300]
            recovery_ok = False
        if Y_test is not None:
            try:
                nll_true = predictive_nll_stationary_v2(
                    truth, link, family, Y_test, order=D1.D1_GH_MATCH_ORDER)
                nll_fit = predictive_nll_stationary_v2(
                    params, link, family, Y_test, order=D1.D1_GH_MATCH_ORDER)
                gap = abs(float(nll_true) - float(nll_fit))
                fin = bool(math.isfinite(nll_true) and math.isfinite(nll_fit)
                           and math.isfinite(gap))
                test_rec.update({
                    "nll_true": C.safe_float(nll_true),
                    "nll_fit": C.safe_float(nll_fit),
                    "abs_gap": C.safe_float(gap),
                    "ok": bool(fin and gap <= float(D1.REC_NLL_GAP_TOL)),
                    "all_finite": bool(fin),
                    "error": None,
                })
            except Exception as exc:
                test_rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
        else:
            test_rec["error"] = test_data_error or "test counts unavailable"
    else:
        recovery["error"] = "fit params unavailable/non-finite"
        test_rec["error"] = "fit params unavailable/non-finite"
    recovery_pass = bool(
        recovery_ok and test_rec["ok"] and recovery["all_finite"]
        and test_rec["all_finite"])

    ident = _identifiability_v2(
        problem, raw_final_arr if raw_final_ok else None, params,
        link, family, truth_name, int(d), int(seed), Y_test)
    result_all_finite = bool(
        fd["all_finite"] and numeric_checks["result_all_finite"]
        and params_finite and recovery["all_finite"] and test_rec["all_finite"]
        and final_tight["all_finite"])
    result = {
        "truth_name": truth_name, "link": link, "family": family,
        "d": int(d), "seed": int(seed),
        "truth_params": _params_native(truth),
        "Y_shape": [int(D1.D1_T), int(D1.D1_M)],
        "fit_flags": fit_flags,
        "fit_init": fit_init,
        "fd": fd,
        "fit": fit,
        "fit_params": _params_native(params) if params_present else None,
        "params_finite_parts": {
            "params_all_finite": bool(params_only_finite),
            "raw_final_ok": bool(raw_final_ok),
            "raw_roundtrip": raw_roundtrip,
        },
        "final_tight": final_tight,
        "numeric_checks": numeric_checks,
        "numeric_ok": bool(numeric_ok),
        "recovery": recovery,
        "recovery_ok": bool(recovery_ok),
        "test_nll": test_rec,
        "identifiability": ident,
        "recovery_pass": bool(recovery_pass),
        "all_finite": bool(result_all_finite),
        "error": None,
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
    }
    return result


def _failed_record(truth_name, link, family, d, seed, exc):
    msg = f"{type(exc).__name__}: {exc}"[:500]
    false_checks = {
        "fd_ok": False, "final_eval_ok": False, "mode_converged": False,
        "mode_max_grad_ok": False, "optimizer_gtol_reached": False,
        "kkt_ok": False, "result_all_finite": False, "params_finite": False,
        "fd_all_finite": False,
    }
    tight = _tight_exception_summary(RuntimeError(msg))
    return {
        "truth_name": truth_name, "link": link, "family": family,
        "d": int(d), "seed": int(seed),
        "truth_params": {}, "Y_shape": [int(D1.D1_T), int(D1.D1_M)],
        "fit_flags": {},
        "fit_init": {
            "n_raw": None, "n_clipped": None,
            "perturb_frac": float(D1.D1_INIT_PERTURB_FRAC),
            "perturb_norm": None, "step_norm": None,
            "raw_truth_in_bounds": False, "raw0_in_bounds": False,
            "raw_truth": None, "raw0": None, "bounds": None,
            "all_finite": False, "error": msg,
        },
        "fd": {
            "ok": False, "error": msg, "objective": None, "base": tight,
            "directions": [], "n_rows_total": 0, "n_rows_finite": 0,
            "n_rows_ok": 0, "max_rel_error": None,
            "tol": float(D1.FD_TOL),
            "eps_values": [float(x) for x in D1.FD_EPS],
            "comparison_point": "raw0_init_truth_d1_perturbed",
            "all_finite": False,
        },
        "fit": {
            "optimizer_success": False, "optimizer_status": None,
            "optimizer_message": None, "optimizer_reason": "exception",
            "optimizer_nit": None, "optimizer_nfev": None,
            "optimizer_njev": None, "optimizer_gtol_reached": False,
            "optimizer_kkt_history": [], "optimizer_objective_history": [],
            "failure_messages": [msg], "n_failure_messages": 1,
            "final_eval_ok": False, "final_error": msg,
            "objective_final": None, "mode_converged": False,
            "mode_reason": "exception", "mode_iterations": None,
            "mode_max_grad": None, "mode_info": None,
            "projected_grad_inf": None, "grad_inf": None,
            "raw_final": None, "all_finite_result": False,
            "runtime_seconds": 0.0,
        },
        "fit_params": None,
        "params_finite_parts": {
            "params_all_finite": False, "raw_final_ok": False,
            "raw_roundtrip": {
                "ok": False, "params_decode_finite": False,
                "raw_roundtrip_finite": False, "raw_roundtrip_max_abs": None,
                "raw_final_in_bounds": False, "error": msg,
            },
        },
        "final_tight": tight,
        "numeric_checks": false_checks,
        "numeric_ok": False,
        "recovery": {
            "sets": {}, "mean_rel_max": None, "var_rel_max": None,
            "cov_frob_rel_max": None, "all_finite": False, "error": msg,
            "rho_clip_count": None, "max_abs_rho_excess": None,
            "gh_order": int(D1.D1_GH_MATCH_ORDER),
        },
        "recovery_ok": False,
        "test_nll": {
            "nll_true": None, "nll_fit": None, "abs_gap": None,
            "ok": False, "all_finite": False, "error": msg,
            "test_shape": [int(D1.D1_TEST_T), int(D1.D1_M)],
            "gh_order": int(D1.D1_GH_MATCH_ORDER),
        },
        "identifiability": {
            "directions": [],
            "total_max_relative_difference": None,
            "total_nll_abs_diff_max": None, "all_finite": False,
            "error": msg,
            "perturb_fraction": float(D1.D1_IDENT_PERTURB_FRAC),
            "n_dirs_expected": int(D1.D1_IDENT_DIRS),
        },
        "recovery_pass": False, "all_finite": False,
        "error": msg, "runtime_seconds": 0.0,
    }


# ---------------------------------------------------------------------------
# Document builder
# ---------------------------------------------------------------------------
def _thresholds_meta():
    return {
        "LBFGS_MAXITER": int(D1.LBFGS_MAXITER),
        "LBFGS_FTOL": float(D1.LBFGS_FTOL),
        "LBFGS_GTOL": float(D1.LBFGS_GTOL),
        "FIT_LBFGS_MEMORY": int(D1.FIT_LBFGS_MEMORY),
        "FIT_STEP_CAP_RAW": float(D1.FIT_STEP_CAP_RAW),
        "MODE_TOL": float(D1.MODE_TOL),
        "MODE_GRAD_TOL": float(D1.MODE_GRAD_TOL),
        "MODE_TIGHT_GRAD_TOL": float(V.MODE_TIGHT_GRAD_TOL),
        "MODE_TIGHT_STEP_TOL": float(V.MODE_TIGHT_STEP_TOL),
        "MODE_TIGHT_MAX_ITER": int(V.MODE_TIGHT_MAX_ITER),
        "MODE_ACCEPT_MAX_GRAD": float(V.MODE_ACCEPT_MAX_GRAD),
        "KKT_TOL": float(D1.KKT_TOL),
        "FD_EPS": [float(x) for x in D1.FD_EPS],
        "FD_DIRS": int(D1.FD_DIRS),
        "FD_TOL": float(D1.FD_TOL),
        "REC_MEAN_REL_TOL": float(D1.REC_MEAN_REL_TOL),
        "REC_VAR_REL_TOL": float(D1.REC_VAR_REL_TOL),
        "REC_COV_FROB_TOL": float(D1.REC_COV_FROB_TOL),
        "REC_NLL_GAP_TOL": float(D1.REC_NLL_GAP_TOL),
        "REC_MIN_SEED_FRAC": float(D1.REC_MIN_SEED_FRAC),
        "GH_MATCH_ORDER": int(D1.D1_GH_MATCH_ORDER),
        "EXP_LINEAR_SMOOTH_WIDTH": float(D1.EXP_LINEAR_SMOOTH_WIDTH),
        "INIT_PERTURB_FRAC": float(D1.D1_INIT_PERTURB_FRAC),
        "IDENT_PERTURB_FRAC": float(D1.D1_IDENT_PERTURB_FRAC),
        "IDENT_DIRS": int(D1.D1_IDENT_DIRS),
    }


def _seed_prefixes_meta():
    return {
        "raw": dict(D1.SEED_PREFIXES),
        "effective": dict(D1.EFFECTIVE_SEED_PREFIXES),
        "payload_format": "ETGI_V2|<prefix>|<parts...>",
    }


def _expected_keys():
    return [(name, int(d), int(seed))
            for name in D1.TRUTH_NAMES
            for d in D1.D1_DIMS
            for seed in D1.D1_SEEDS]


def _blocked_document(p0_ctx, proto_ctx):
    p0_ok = bool(p0_ctx.get("ok") is True)
    proto_ok = bool(proto_ctx.get("ok") is True)
    header = D1.d1_header(D1.SCHEMA_RESULT, proto_ctx, p0_ctx)
    blocked_reasons = []
    if not p0_ok:
        blocked_reasons.extend(p0_ctx.get("errors") or ["p0_prerequisite_failed"])
    if not proto_ok:
        blocked_reasons.extend(proto_ctx.get("errors") or ["protocol_failed"])
    gates = {g: False for g in D1.GATE_ORDER}
    gates["p0_prerequisite_ok"] = p0_ok
    gates["protocol_ok"] = proto_ok
    gates["all_ok"] = False
    doc = dict(header)
    doc.update({
        "module": "etgi_v2_d1_synthetic",
        "command": "formal",
        "blocked_by_p0": bool(not p0_ok),
        "blocked_by_protocol": bool(not proto_ok),
        "blocked_by": blocked_reasons,
        "blocked_reasons": blocked_reasons,
        "p0_prerequisite": {
            "ok": p0_ok,
            "errors": list(p0_ctx.get("errors") or []),
            "checks": p0_ctx.get("checks"),
            "p0_score_summary": p0_ctx.get("p0_score_summary"),
            "p0_validation_summary": p0_ctx.get("p0_validation_summary"),
        },
        "protocol_checks": proto_ctx.get("checks"),
        "truths": list(D1.TRUTH_NAMES),
        "dims": [int(x) for x in D1.D1_DIMS],
        "seeds": [int(x) for x in D1.D1_SEEDS],
        "thresholds": _thresholds_meta(),
        "seed_prefixes": _seed_prefixes_meta(),
        "results": [],
        "group_summaries": {},
        "group_gates": {},
        "gates": gates,
        "gate_order": list(D1.GATE_ORDER),
        "d1_gate": {"pass": False, "gates": gates,
                    "blocked_by": blocked_reasons},
        "n_records": 0,
        "expected_n_records": len(_expected_keys()),
        "runtime_seconds": 0.0,
        "all_finite": True,
    })
    doc = _native(doc)
    doc["all_finite"] = bool(V.all_finite_obj(doc))
    return doc


def _fit_task(task):
    truth_name, link, family, d, seed = task
    try:
        return _fit_one(truth_name, link, family, int(d), int(seed))
    except Exception as exc:
        return _failed_record(
            truth_name, link, family, int(d), int(seed), exc)


def _checkpoint_path():
    return os.environ.get("D1_CHECKPOINT",
                          "/tmp/etgi_v2_d1_records_checkpoint.json")


def _record_key(task):
    truth_name, _link, _family, d, seed = task
    return f"{truth_name}|d={int(d)}|seed={int(seed)}"


def _load_checkpoint(protocol_sha, tasks):
    path = _checkpoint_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            return {}
        if payload.get("protocol_sha256") != protocol_sha:
            return {}
        records = payload.get("records")
        if not isinstance(records, dict):
            return {}
        valid_keys = {_record_key(t) for t in tasks}
        return {k: records[k] for k in valid_keys
                if isinstance(records.get(k), dict)}
    except Exception:
        return {}


def _save_checkpoint(protocol_sha, records):
    path = _checkpoint_path()
    tmp = path + ".tmp"
    payload = {"protocol_sha256": protocol_sha, "records": records}
    D1.write_json(tmp, payload)
    os.replace(tmp, path)

def _d1_worker_count(n_tasks):
    raw = os.environ.get("D1_WORKERS", "6")
    try:
        requested = int(raw)
    except ValueError:
        requested = 6
    available = os.cpu_count() or 1
    return max(1, min(int(requested), int(available), int(n_tasks)))


def build_document():
    t0 = time.time()
    p0_ctx = D1.check_p0_prerequisite()
    proto_ctx = D1.check_protocol()
    if not (p0_ctx["ok"] and proto_ctx["ok"]):
        return _blocked_document(p0_ctx, proto_ctx)

    tasks = []
    for truth_name in D1.TRUTH_NAMES:
        link, family = D1.TRUTH_LINK_FAMILY[truth_name]
        for d in D1.D1_DIMS:
            for seed in D1.D1_SEEDS:
                tasks.append((truth_name, link, family, int(d), int(seed)))

    protocol_sha = proto_ctx.get("protocol_sha256")
    cached = _load_checkpoint(protocol_sha, tasks)
    results = [None] * len(tasks)
    pending = []
    for idx, task in enumerate(tasks):
        key = _record_key(task)
        if key in cached:
            results[idx] = cached[key]
        else:
            pending.append((idx, task))
    if cached:
        print(f"D1_CHECKPOINT loaded={len(cached)} "
              f"pending={len(pending)}", flush=True)

    workers = _d1_worker_count(max(1, len(pending)))
    if pending and workers > 1:
        ctx = multiprocessing.get_context("spawn")
        done = 0
        cached_out = dict(cached)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            fut_to_pair = {ex.submit(_fit_task, task): (idx, task)
                           for idx, task in pending}
            for fut in as_completed(fut_to_pair):
                idx, task = fut_to_pair[fut]
                rec = fut.result()
                results[idx] = rec
                cached_out[_record_key(task)] = rec
                _save_checkpoint(protocol_sha, cached_out)
                done += 1
                if done % 5 == 0 or done == len(pending):
                    tn, _lk, _fm, td, ts = task
                    print(f"D1_PROGRESS {done}/{len(pending)} "
                          f"elapsed={time.time() - t0:.1f}s "
                          f"last={tn}|d={td}|seed={ts}", flush=True)
    elif pending:
        cached_out = dict(cached)
        for done, (idx, task) in enumerate(pending, 1):
            rec = _fit_task(task)
            results[idx] = rec
            cached_out[_record_key(task)] = rec
            _save_checkpoint(protocol_sha, cached_out)
            if done % 5 == 0 or done == len(pending):
                tn, _lk, _fm, td, ts = task
                print(f"D1_PROGRESS {done}/{len(pending)} "
                      f"elapsed={time.time() - t0:.1f}s "
                      f"last={tn}|d={td}|seed={ts}", flush=True)

    expected_keys = _expected_keys()
    observed_keys = [(r["truth_name"], int(r["d"]), int(r["seed"]))
                     for r in results]
    unique_keys = set(observed_keys)
    complete_all_records = bool(
        len(results) == len(expected_keys)
        and observed_keys == expected_keys
        and len(unique_keys) == len(expected_keys))

    group_summaries = {}
    group_gates = {}
    n_seeds = len(D1.D1_SEEDS)
    min_pass = int(math.ceil(float(D1.REC_MIN_SEED_FRAC) * n_seeds - 1e-12))
    all_groups_complete = True
    all_frac_ok = True
    for truth_name in D1.TRUTH_NAMES:
        link, family = D1.TRUTH_LINK_FAMILY[truth_name]
        for d in D1.D1_DIMS:
            key = f"{truth_name}|d={int(d)}"
            grp = [r for r in results
                   if r["truth_name"] == truth_name and r["d"] == int(d)]
            n_rec = len(grp)
            n_pass = int(sum(1 for r in grp if r["recovery_pass"]))
            frac = float(n_pass / n_rec) if n_rec else None
            complete = bool(n_rec == n_seeds)
            frac_ok = bool(complete and n_pass >= min_pass)
            grp_numeric = bool(bool(grp) and all(r["numeric_ok"] for r in grp))
            grp_fd = bool(bool(grp) and all(r["fd"]["ok"] and r["fd"]["all_finite"]
                                            for r in grp))
            grp_mode = bool(bool(grp) and all(
                r["numeric_checks"]["mode_converged"]
                and r["numeric_checks"]["mode_max_grad_ok"] for r in grp))
            grp_kkt = bool(bool(grp) and all(
                r["numeric_checks"]["kkt_ok"]
                and r["numeric_checks"]["optimizer_gtol_reached"]
                and r["numeric_checks"]["final_eval_ok"] for r in grp))
            grp_finite = bool(bool(grp) and all(r["all_finite"] for r in grp))
            group_summaries[key] = {
                "truth_name": truth_name, "link": link, "family": family,
                "d": int(d), "n_records": int(n_rec),
                "n_recovery_pass": int(n_pass),
                "recovery_fraction": C.safe_float(frac),
                "min_pass_required": int(min_pass),
                "recovery_pass_seeds": [int(r["seed"]) for r in grp
                                        if r["recovery_pass"]],
                "failed_recovery_seeds": [int(r["seed"]) for r in grp
                                          if not r["recovery_pass"]],
                "n_numeric_ok": int(sum(1 for r in grp if r["numeric_ok"])),
                "n_fd_ok": int(sum(1 for r in grp
                                   if r["fd"]["ok"] and r["fd"]["all_finite"])),
                "all_fit_numeric_ok": grp_numeric,
                "all_fd_ok": grp_fd,
                "all_mode_ok": grp_mode,
                "all_kkt_ok": grp_kkt,
                "all_seed_recovery_pass": bool(
                    bool(grp) and all(r["recovery_pass"] for r in grp)),
                "all_finite": grp_finite,
            }
            group_gates[key] = {
                "complete": complete,
                "recovery_fraction_ok": frac_ok,
                "all_fit_numeric_ok": grp_numeric,
                "all_fd_ok": grp_fd,
                "all_mode_ok": grp_mode,
                "all_kkt_ok": grp_kkt,
                "all_finite": grp_finite,
            }
            all_groups_complete = all_groups_complete and complete
            all_frac_ok = all_frac_ok and frac_ok

    all_fit_numeric_ok = bool(
        bool(results) and all(r["numeric_ok"] for r in results))
    fd_all_ok = bool(
        bool(results) and all(r["fd"]["ok"] and r["fd"]["all_finite"]
                              for r in results))
    mode_all_ok = bool(
        bool(results) and all(r["numeric_checks"]["mode_converged"]
                              and r["numeric_checks"]["mode_max_grad_ok"]
                              for r in results))
    kkt_all_ok = bool(
        bool(results) and all(r["numeric_checks"]["kkt_ok"]
                              and r["numeric_checks"]["optimizer_gtol_reached"]
                              and r["numeric_checks"]["final_eval_ok"]
                              for r in results))
    finite_all_ok = bool(
        bool(results) and all(r["all_finite"] for r in results))
    gates = {
        "p0_prerequisite_ok": bool(p0_ctx["ok"]),
        "protocol_ok": bool(proto_ctx["ok"]),
        "complete_all_records": bool(complete_all_records),
        "all_fit_numeric_ok": bool(all_fit_numeric_ok),
        "fd_all_ok": bool(fd_all_ok),
        "mode_all_ok": bool(mode_all_ok),
        "kkt_all_ok": bool(kkt_all_ok),
        "finite_all_ok": bool(finite_all_ok),
        "all_groups_complete": bool(all_groups_complete),
        "recovery_fraction_all_ok": bool(all_frac_ok),
    }
    gates["all_ok"] = bool(all(gates[g] is True
                               for g in D1.GATE_ORDER if g != "all_ok"))
    gates = {g: bool(gates[g]) for g in D1.GATE_ORDER}

    header = D1.d1_header(D1.SCHEMA_RESULT, proto_ctx, p0_ctx)
    doc = dict(header)
    doc.update({
        "module": "etgi_v2_d1_synthetic",
        "command": "formal",
        "blocked_by_p0": False,
        "blocked_by_protocol": False,
        "blocked_by": [],
        "blocked_reasons": [],
        "p0_prerequisite": {
            "ok": bool(p0_ctx["ok"]),
            "errors": list(p0_ctx.get("errors") or []),
            "checks": p0_ctx.get("checks"),
            "p0_score_summary": p0_ctx.get("p0_score_summary"),
            "p0_validation_summary": p0_ctx.get("p0_validation_summary"),
        },
        "protocol_checks": proto_ctx.get("checks"),
        "truths": list(D1.TRUTH_NAMES),
        "truth_link_family": {
            k: {"link": v[0], "family": v[1]}
            for k, v in D1.TRUTH_LINK_FAMILY.items()
        },
        "dims": [int(x) for x in D1.D1_DIMS],
        "seeds": [int(x) for x in D1.D1_SEEDS],
        "T": int(D1.D1_T), "M": int(D1.D1_M),
        "test_T": int(D1.D1_TEST_T),
        "gh_match_order": int(D1.D1_GH_MATCH_ORDER),
        "thresholds": _thresholds_meta(),
        "seed_prefixes": _seed_prefixes_meta(),
        "results": results,
        "group_summaries": group_summaries,
        "group_gates": group_gates,
        "gates": gates,
        "gate_order": list(D1.GATE_ORDER),
        "d1_gate": {
            "pass": bool(gates["all_ok"]),
            "gates": gates,
            "failed_gates": [g for g in D1.GATE_ORDER
                             if g != "all_ok" and gates[g] is not True],
            "blocked_by": [],
        },
        "n_records": int(len(results)),
        "expected_n_records": int(len(expected_keys)),
        "n_unique_records": int(len(unique_keys)),
        "n_groups": int(len(group_summaries)),
        "n_groups_complete": int(sum(
            1 for g in group_gates.values() if g["complete"])),
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
        "all_finite": bool(finite_all_ok),
    })
    doc = _native(doc)
    doc["all_finite"] = bool(
        finite_all_ok and V.all_finite_obj(doc))
    if doc["all_finite"] and not V.all_finite_obj(doc):
        raise RuntimeError("internal all_finite inconsistency")
    return doc


def cmd_formal():
    doc = build_document()
    if not V.all_finite_obj(doc):
        raise RuntimeError("D1 document contains non-finite values")
    D1.write_json(D1.RESULT_PATH, doc)
    ckpt = _checkpoint_path()
    if os.path.isfile(ckpt):
        os.unlink(ckpt)
    ckpt_tmp = ckpt + ".tmp"
    if os.path.isfile(ckpt_tmp):
        os.unlink(ckpt_tmp)
    print(f"WROTE {D1.RESULT_PATH} gates={doc['gates']} "
          f"runtime={doc['runtime_seconds']:.2f}s "
          f"n_records={len(doc.get('results', []))}")
    if not doc["gates"]["all_ok"]:
        print("D1_GATE_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["formal"])
    args = ap.parse_args()
    if args.mode == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()

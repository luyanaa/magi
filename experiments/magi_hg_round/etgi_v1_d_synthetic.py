#!/usr/bin/env python3
"""ETGI v1 stage D: synthetic correctness / recovery audit.

Synthetic truth is generated exactly as frozen in design rationale 22, fitted
in the canonical gauge with the shared Laplace engine, and checked for finite
difference gradient accuracy, mode/KKT convergence, observed-domain moment
recovery, and stationary predictive NLL recovery.  No legacy model is used as
a numerical oracle or as a correctness reference.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L

SCHEMA = "magi_hg.etgi_v1.d_synthetic.v1"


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


def _finite_scalar(x):
    return bool(x is not None and isinstance(x, (int, float, np.integer, np.floating))
                and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x)))


def _mat_native(a):
    return [[C.safe_float(x) for x in row] for row in np.asarray(a, dtype=np.float64)]


def _vec_native(a):
    return [C.safe_float(x) for x in np.asarray(a, dtype=np.float64).reshape(-1)]


def _params_native(p):
    out = {}
    for k, v in p.items():
        if k in ("A", "Q", "V0", "C"):
            out[k] = _mat_native(v)
        elif k in ("mu0", "b", "r"):
            out[k] = _vec_native(v)
        elif k in ("gain", "tau", "pivot_rows"):
            out[k] = _native(v)
    return out


# ---------------------------------------------------------------------------
# Synthetic truth and counts
# ---------------------------------------------------------------------------
def _lower_factor(rng, dim, diag_lo, diag_hi, off_lo, off_hi):
    """Row-wise lower-triangular Cholesky factor with fixed draw order."""
    L = np.zeros((int(dim), int(dim)), dtype=np.float64)
    for i in range(int(dim)):
        for j in range(i + 1):
            if i == j:
                L[i, j] = float(rng.uniform(diag_lo, diag_hi))
            else:
                L[i, j] = float(rng.uniform(off_lo, off_hi))
    return L


def draw_truth_params(truth_name, link, family, d, seed):
    """Draw canonical truth parameters in the frozen fixed order."""
    d = int(d)
    m = int(C.D_M)
    rng = np.random.default_rng(C.etgi_seed(C.D_INIT_SEED_PREFIX, truth_name, d, seed))
    # 1. A: standard normal, spectral radius 0.5, elementwise guard.
    A = np.asarray(rng.standard_normal((d, d)), dtype=np.float64)
    rad = float(np.max(np.abs(np.linalg.eigvals(A)))) if d > 0 else 0.0
    if not math.isfinite(rad):
        raise RuntimeError("non-finite spectral radius while drawing truth A")
    if rad > 0.0:
        A = A * (0.5 / rad)
    maxabs = float(np.max(np.abs(A))) if A.size else 0.0
    if maxabs > 2.0:
        A = A * (2.0 / maxabs)
    # 2. Q and V0 from lower Cholesky factors.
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
    # 3. mu0 ~ U(-0.5, 0.5)^d.
    mu0 = np.asarray(rng.uniform(-0.5, 0.5, size=d), dtype=np.float64)
    # 4. canonical C.
    Cm = np.zeros((m, d), dtype=np.float64)
    if d <= m:
        Cm[:d, :d] = np.eye(d)
        if m > d:
            Cm[d:, :] = np.asarray(rng.uniform(-0.7, 0.7, size=((m - d) * d)), dtype=np.float64).reshape(m - d, d)
    else:
        if d != m + 1:
            raise ValueError("truth generator supports d <= m or d == m+1")
        Cm[:, :m] = np.eye(m)
    # 5. b ~ U(-2, 2)^m.
    b = np.asarray(rng.uniform(-2.0, 2.0, size=m), dtype=np.float64)
    # 6. NB r componentwise exp(U(log 0.5, log 20)).
    r = None
    if family == "nb":
        r = np.exp(np.asarray(rng.uniform(math.log(0.5), math.log(20.0), size=m), dtype=np.float64))
    # 7. gain ~ U(0.5, 2.0) only for gain_softplus.
    gain = 1.0
    if link == "gain_softplus":
        gain = float(rng.uniform(0.5, 2.0))
    # 8. tau ~ U(-1, 1) only for exp_linear.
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


def _draw_counts(rng, z, A, Q_chol, Cm, b, link, family, gain, tau, n_steps, r=None):
    """Generate counts with fixed draw order: Y_t then transition z_{t+1}."""
    d = z.shape[0]
    m = b.shape[0]
    Y = np.empty((int(n_steps), m), dtype=np.float64)
    for t in range(int(n_steps)):
        eta = Cm @ z + b
        g, _, _, _ = C.link_eval(eta, link, gain, tau)
        lam = C.DT * g
        if not (np.isfinite(lam).all() and np.max(lam) > 0.0):
            raise RuntimeError("non-finite/non-positive lambda while drawing counts")
        if family == "poisson":
            Y[t] = rng.poisson(lam).astype(np.float64)
        elif family == "nb":
            p = (np.asarray(r, dtype=np.float64) /
                 (np.asarray(r, dtype=np.float64) + np.maximum(lam, 1e-300)))
            Y[t] = rng.negative_binomial(r, p).astype(np.float64)
        else:
            raise ValueError(f"unknown family {family}")
        noise = Q_chol @ rng.standard_normal(d)
        z = A @ z + noise
    return Y


def simulate_counts_for_truth(truth_name, params, link, family, d, seed, n_steps):
    d = int(d)
    rng = np.random.default_rng(C.etgi_seed(C.D_SYNTH_SEED_PREFIX, truth_name, d, seed))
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
    return _draw_counts(
        rng, z0, A, Lq, Cm, b, link, family,
        float(params.get("gain", 1.0)), float(params.get("tau", 0.0)),
        n_steps, r=r,
    )


def simulate_test_stationary(truth_name, params, link, family, d, seed):
    d = int(d)
    rng = np.random.default_rng(C.etgi_seed(C.D_TEST_SEED_PREFIX, truth_name, d, seed))
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = C.solve_discrete_lyapunov(A, Q)
    Lp = np.linalg.cholesky(C.sym(Pinf))
    Lq = np.linalg.cholesky(C.sym(Q))
    z0 = Lp @ rng.standard_normal(d)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    return _draw_counts(
        rng, z0, A, Lq, Cm, b, link, family,
        float(params.get("gain", 1.0)), float(params.get("tau", 0.0)),
        int(C.D_TEST_T), r=r,
    )


# ---------------------------------------------------------------------------
# Moments / NLL recovery metrics
# ---------------------------------------------------------------------------
def _latent_sets(params):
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
    for label, loc, Sig in (("init", loc_init, Sig_init), ("stationary", loc_stat, Sig_stat)):
        diag = np.diag(Sig)
        if not np.all(np.isfinite(diag)) or np.any(diag < -1e-10):
            raise ValueError(f"invalid latent marginal variance in {label}")
        out[label] = {"loc": loc, "Sigma": Sig, "diag": np.maximum(diag, 0.0)}
    return out
def observed_moments(params, link, family, order=128):
    """Observed-domain mean, variance, covariance (GH128)."""
    sets = _latent_sets(params)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    gain = float(params.get("gain", 1.0))
    tau = float(params.get("tau", 0.0))
    out = {}
    for label, item in sets.items():
        loc = np.asarray(item["loc"], dtype=np.float64)
        Sig = np.asarray(item["Sigma"], dtype=np.float64)
        m = loc.shape[0]
        vv = np.asarray(item["diag"], dtype=np.float64)
        obs_dummy = np.zeros((1, m), dtype=np.float64)
        pred = C.predictive_mixture(
            link, family, loc.reshape(1, m), vv.reshape(1, m), obs_dummy,
            r=r, gain=gain, tau=tau, order=int(order), need_tails=False,
        )
        mean = np.asarray(pred["mean"], dtype=np.float64).reshape(m)
        var = np.asarray(pred["var"], dtype=np.float64).reshape(m)
        cov = np.diag(var).astype(np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                eprod, _ = C.pair_softplus_expectation(
                    loc[i], vv[i], loc[j], vv[j], Sig[i, j], link,
                    order=int(order), dt=C.DT, gain=gain, tau=tau,
                )
                cov[i, j] = float(eprod) - float(mean[i]) * float(mean[j])
                cov[j, i] = cov[i, j]
        out[label] = {
            "mean": mean, "var": var, "cov": cov,
            "all_finite": bool(np.isfinite(mean).all() and np.isfinite(var).all()
                               and np.isfinite(cov).all()),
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


def predictive_nll_stationary(params, link, family, Y, order=128):
    """Mean marginal predictive NLL on a (T, m) count matrix, stationary eta."""
    m = int(C.D_M)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = C.solve_discrete_lyapunov(A, Q)
    Sig = C.sym(Cm @ Pinf @ Cm.T)
    loc = b.reshape(1, m)
    vv = np.diag(Sig).reshape(1, m)
    if np.any(vv < -1e-10):
        raise ValueError("invalid stationary eta variance")
    vv = np.maximum(vv, 0.0)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    pred = C.predictive_mixture(
        link, family, loc, vv, np.asarray(Y, dtype=np.float64),
        r=r, gain=float(params.get("gain", 1.0)),
        tau=float(params.get("tau", 0.0)), order=int(order), need_tails=False,
    )
    return float(np.mean(pred["nll"]))


def _truth_moments_and_nll(params, link, family, Y_test):
    mom = observed_moments(params, link, family, order=C.D_GH_MATCH_ORDER)
    nll = predictive_nll_stationary(params, link, family, Y_test, order=C.D_GH_MATCH_ORDER)
    return mom, nll


# ---------------------------------------------------------------------------
# FD check and one fit
# ---------------------------------------------------------------------------
def _fd_check(problem, raw0, truth_name, d, seed):
    try:
        obj0, g0, _ = problem.objective_grad_fresh(raw0)
        analytic_ok = bool(_finite_scalar(obj0) and np.isfinite(g0).all())
    except Exception as exc:
        return {
            "ok": False, "error": f"objective_grad_fresh failed: {type(exc).__name__}: {exc}",
            "objective": None, "directions": [], "max_rel_error": None,
            "all_finite": False,
        }
    if not analytic_ok or g0.size != raw0.size:
        return {
            "ok": False, "error": "non-finite analytic objective/gradient or size mismatch",
            "objective": C.safe_float(obj0), "directions": [], "max_rel_error": None,
            "all_finite": False,
        }
    directions = []
    max_rel = 0.0
    all_fin = True
    ok = True
    for dir_idx in range(int(C.D_FD_DIRS)):
        rng = np.random.default_rng(C.etgi_seed(
            C.D_FD_SEED_PREFIX, truth_name, int(d), int(seed), int(dir_idx)))
        v = np.asarray(rng.standard_normal(raw0.size), dtype=np.float64)
        nrm = float(np.linalg.norm(v))
        if not (math.isfinite(nrm) and nrm > 0.0):
            ok = False
            directions.append({"dir_index": dir_idx, "ok": False, "error": "invalid direction"})
            continue
        direction = v / nrm
        analytic = float(np.dot(g0, direction))
        eps_rows = []
        dir_ok = bool(math.isfinite(analytic))
        dir_max = 0.0
        for eps in C.D_FD_EPS:
            try:
                fd = float(problem.raw_fd_direction(raw0, direction, float(eps)))
                denom = max(1e-8, abs(fd), abs(analytic))
                abs_err = abs(fd - analytic)
                rel = abs_err / denom
                fin = bool(math.isfinite(fd) and math.isfinite(rel) and math.isfinite(abs_err))
            except Exception as exc:
                fd = None
                abs_err = None
                rel = None
                fin = False
                dir_ok = False
                eps_rows.append({
                    "eps": float(eps), "fd": None, "abs_error": None,
                    "rel_error": None, "finite": False,
                    "error": f"{type(exc).__name__}: {exc}"[:240],
                })
                continue
            if not fin:
                dir_ok = False
                all_fin = False
            else:
                dir_max = max(dir_max, rel)
                max_rel = max(max_rel, rel)
                if rel > C.D_FD_TOL:
                    dir_ok = False
            eps_rows.append({
                "eps": float(eps), "fd": C.safe_float(fd),
                "abs_error": C.safe_float(abs_err), "rel_error": C.safe_float(rel),
                "finite": bool(fin), "error": None,
            })
        if not dir_ok:
            ok = False
        directions.append({
            "dir_index": int(dir_idx), "analytic": C.safe_float(analytic),
            "direction_norm": C.safe_float(nrm), "max_rel_error": C.safe_float(dir_max),
            "eps_rows": eps_rows, "ok": bool(dir_ok),
        })
    return {
        "ok": bool(ok and all_fin and len(directions) == int(C.D_FD_DIRS)),
        "error": None,
        "objective": C.safe_float(obj0),
        "directions": directions,
        "max_rel_error": C.safe_float(max_rel),
        "tol": float(C.D_FD_TOL),
        "comparison_point": "raw0_init_truth",
        "all_finite": bool(all_fin),
    }


def _fit_one(truth_name, link, family, d, seed):
    t0 = time.time()
    truth = draw_truth_params(truth_name, link, family, d, seed)
    Y = simulate_counts_for_truth(truth_name, truth, link, family, d, seed, int(C.D_T))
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
    spec = L.spec_default(Y, base, family, link, fit_flags, d=int(d), gauge_mode="canonical")
    problem = L.LaplaceProblem(Y, spec)
    raw0 = problem.init_raw(base)
    fd = _fd_check(problem, raw0, truth_name, d, seed)
    t_fit = time.time()
    res = L.fit_laplace(
        problem, raw0=raw0, maxiter=int(C.D_LBFGS_MAXITER),
        ftol=float(C.D_LBFGS_FTOL), gtol=float(C.D_LBFGS_GTOL),
        memory=int(C.FIT_LBFGS_MEMORY), step_cap=float(C.FIT_STEP_CAP_RAW),
    )
    fit_runtime = float(time.time() - t_fit)
    params = res.get("params")
    params_finite = bool(
        params is not None
        and all(np.all(np.isfinite(np.asarray(v, dtype=np.float64)))
                for v in params.values())
    )
    mode_max_grad = res.get("mode_max_grad")
    kkt = res.get("projected_grad_inf")
    mode_ok = bool(res.get("mode_converged") and _finite_scalar(mode_max_grad)
                   and float(mode_max_grad) <= float(C.D_MODE_GRAD_TOL))
    kkt_ok = bool(_finite_scalar(kkt) and float(kkt) <= float(C.D_KKT_TOL))
    numeric_checks = {
        "fd_ok": bool(fd["ok"]),
        "final_eval_ok": bool(res.get("final_eval_ok", False)),
        "mode_converged": bool(res.get("mode_converged", False)),
        "mode_max_grad_ok": bool(mode_ok),
        "optimizer_gtol_reached": bool(res.get("optimizer_gtol_reached", False)),
        "kkt_ok": bool(kkt_ok),
        "result_all_finite": bool(res.get("all_finite", False)),
        "params_finite": bool(params_finite),
        "fd_all_finite": bool(fd["all_finite"]),
    }
    numeric_ok = bool(all(numeric_checks.values()))

    # Recovery against stationary independent test sample.
    recovery = {
        "sets": {}, "mean_rel_max": None, "var_rel_max": None,
        "cov_frob_rel_max": None, "all_finite": False,
        "error": None,
    }
    test_rec = {"nll_true": None, "nll_fit": None, "abs_gap": None, "ok": False,
                "all_finite": False, "error": None}
    recovery_ok = False
    if params is not None and params_finite:
        try:
            truth_mom, _ = _truth_moments_and_nll(
                truth, link, family, np.zeros((2, int(C.D_M)), dtype=np.float64))
            fit_mom = observed_moments(params, link, family, order=C.D_GH_MATCH_ORDER)
            mean_rel = 0.0
            var_rel = 0.0
            cov_rel = 0.0
            sets_fin = True
            for label in ("init", "stationary"):
                tm = truth_mom[label]
                fm = fit_mom[label]
                mean_rel = max(mean_rel, _rel_vec(fm["mean"], tm["mean"]))
                var_rel = max(var_rel, _rel_vec(fm["var"], tm["var"]))
                cov_rel = max(cov_rel, _rel_frob(fm["cov"], tm["cov"]))
                row_fin = bool(tm["all_finite"] and fm["all_finite"])
                sets_fin = sets_fin and row_fin
                recovery["sets"][label] = {
                    "truth_mean": _vec_native(tm["mean"]),
                    "truth_var": _vec_native(tm["var"]),
                    "truth_cov": _mat_native(tm["cov"]),
                    "fit_mean": _vec_native(fm["mean"]),
                    "fit_var": _vec_native(fm["var"]),
                    "fit_cov": _mat_native(fm["cov"]),
                    "mean_rel": C.safe_float(_rel_vec(fm["mean"], tm["mean"])),
                    "var_rel": C.safe_float(_rel_vec(fm["var"], tm["var"])),
                    "cov_frob_rel": C.safe_float(_rel_frob(fm["cov"], tm["cov"])),
                    "all_finite": row_fin,
                }
            all_recovery_fin = bool(
                sets_fin and math.isfinite(mean_rel) and math.isfinite(var_rel)
                and math.isfinite(cov_rel)
            )
            recovery.update({
                "mean_rel_max": C.safe_float(mean_rel),
                "var_rel_max": C.safe_float(var_rel),
                "cov_frob_rel_max": C.safe_float(cov_rel),
                "all_finite": all_recovery_fin,
            })
            recovery_ok = bool(
                all_recovery_fin
                and mean_rel <= float(C.D_REC_MEAN_REL_TOL)
                and var_rel <= float(C.D_REC_VAR_REL_TOL)
                and cov_rel <= float(C.D_REC_COV_FROB_TOL)
            )
        except Exception as exc:
            recovery["error"] = f"{type(exc).__name__}: {exc}"[:300]
            recovery_ok = False
        try:
            Y_test = simulate_test_stationary(truth_name, truth, link, family, d, seed)
            nll_true = predictive_nll_stationary(
                truth, link, family, Y_test, order=C.D_GH_MATCH_ORDER)
            nll_fit = predictive_nll_stationary(
                params, link, family, Y_test, order=C.D_GH_MATCH_ORDER)
            gap = abs(float(nll_true) - float(nll_fit))
            fin = bool(math.isfinite(nll_true) and math.isfinite(nll_fit)
                       and math.isfinite(gap))
            test_rec.update({
                "nll_true": C.safe_float(nll_true),
                "nll_fit": C.safe_float(nll_fit),
                "abs_gap": C.safe_float(gap),
                "ok": bool(fin and gap <= float(C.D_REC_NLL_GAP_TOL)),
                "all_finite": fin,
                "error": None,
            })
        except Exception as exc:
            test_rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    else:
        recovery["error"] = "fit params unavailable/non-finite"
        test_rec["error"] = "fit params unavailable/non-finite"

    recovery_pass = bool(
        recovery_ok and test_rec["ok"] and recovery["all_finite"] and test_rec["all_finite"]
    )
    result_all_finite = bool(
        fd["all_finite"] and numeric_checks["result_all_finite"] and params_finite
        and recovery["all_finite"] and test_rec["all_finite"]
    )
    fit_summary = {
        "optimizer_status": res.get("optimizer_status"),
        "optimizer_reason": res.get("optimizer_reason"),
        "optimizer_nit": res.get("optimizer_nit"),
        "optimizer_nfev": res.get("optimizer_nfev"),
        "optimizer_gtol_reached": bool(res.get("optimizer_gtol_reached", False)),
        "final_eval_ok": bool(res.get("final_eval_ok", False)),
        "objective_final": C.safe_float(res.get("objective_final")),
        "mode_converged": bool(res.get("mode_converged", False)),
        "mode_reason": res.get("mode_reason"),
        "mode_iterations": res.get("mode_iterations"),
        "mode_max_grad": C.safe_float(mode_max_grad),
        "projected_grad_inf": C.safe_float(kkt),
        "grad_inf": C.safe_float(res.get("grad_inf")),
        "all_finite_result": bool(res.get("all_finite", False)),
        "failure_messages": res.get("failure_messages", [])[:20],
        "n_failure_messages": int(res.get("n_failure_messages", 0)),
        "runtime_seconds": C.safe_float(fit_runtime),
    }
    if res.get("final_error") is not None:
        fit_summary["final_error"] = str(res.get("final_error"))[:300]
    result = {
        "truth_name": truth_name, "link": link, "family": family,
        "d": int(d), "seed": int(seed),
        "truth_params": _params_native(truth),
        "Y_shape": [int(C.D_T), int(C.D_M)],
        "fit_flags": fit_flags,
        "fd": fd,
        "fit": fit_summary,
        "numeric_checks": numeric_checks,
        "numeric_ok": bool(numeric_ok),
        "recovery": recovery,
        "recovery_ok": bool(recovery_ok),
        "test_nll": test_rec,
        "recovery_pass": bool(recovery_pass),
        "fit_params": _params_native(params) if params is not None else None,
        "all_finite": bool(result_all_finite),
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
    }
    return result


# ---------------------------------------------------------------------------
# Document builder
# ---------------------------------------------------------------------------
def _load_json_if_exists(path):
    try:
        if not path.is_file():
            return None, f"missing:{path}"
        return C.load_json(path), None
    except Exception as exc:
        return None, f"load_error:{type(exc).__name__}:{exc}"


def _gate_ok(doc):
    if not isinstance(doc, dict):
        return False
    gates = doc.get("gates")
    if not isinstance(gates, dict):
        return False
    return bool(gates.get("all_ok") is True
                and all(v is not False for v in gates.values()))


def _thresholds_meta():
    return {
        "D_T": int(C.D_T), "D_M": int(C.D_M),
        "D_BASE_SEED": int(C.D_BASE_SEED),
        "D_GH_MATCH_ORDER": int(C.D_GH_MATCH_ORDER),
        "D_LBFGS_MAXITER": int(C.D_LBFGS_MAXITER),
        "D_LBFGS_FTOL": float(C.D_LBFGS_FTOL),
        "D_LBFGS_GTOL": float(C.D_LBFGS_GTOL),
        "D_MODE_TOL": float(C.D_MODE_TOL),
        "D_MODE_GRAD_TOL": float(C.D_MODE_GRAD_TOL),
        "D_KKT_TOL": float(C.D_KKT_TOL),
        "D_FD_EPS": [float(x) for x in C.D_FD_EPS],
        "D_FD_DIRS": int(C.D_FD_DIRS),
        "D_FD_TOL": float(C.D_FD_TOL),
        "D_REC_MEAN_REL_TOL": float(C.D_REC_MEAN_REL_TOL),
        "D_REC_VAR_REL_TOL": float(C.D_REC_VAR_REL_TOL),
        "D_REC_COV_FROB_TOL": float(C.D_REC_COV_FROB_TOL),
        "D_REC_NLL_GAP_TOL": float(C.D_REC_NLL_GAP_TOL),
        "D_REC_MIN_SEED_FRAC": float(C.D_REC_MIN_SEED_FRAC),
        "D_TEST_T": int(C.D_TEST_T),
    }


def _seed_prefixes_meta():
    return {
        "init": C.D_INIT_SEED_PREFIX,
        "synth": C.D_SYNTH_SEED_PREFIX,
        "fd": C.D_FD_SEED_PREFIX,
        "test": C.D_TEST_SEED_PREFIX,
    }


def _blocked_document(pctx, blocked_a, blocked_b, blocked_c, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False}
    blocked_by = []
    if blocked_a:
        gates["blocked_by_a_gate"] = True
        blocked_by.append("A")
    if blocked_b:
        gates["blocked_by_b_gate"] = True
        blocked_by.append("B")
    if blocked_c:
        gates["blocked_by_c_gate"] = True
        blocked_by.append("C")
    doc.update({
        "module": "etgi_v1_d_synthetic",
        "command": "formal",
        "blocked_by_a_gate": bool(blocked_a),
        "blocked_by_b_gate": bool(blocked_b),
        "blocked_by_c_gate": bool(blocked_c),
        "blocked_by": blocked_by,
        "blocked_reasons": list(reasons),
        "truths": [list(x) for x in C.D_TRUTHS],
        "dims": [int(x) for x in C.D_DIMS],
        "seeds": [int(x) for x in C.D_SEEDS],
        "thresholds": _thresholds_meta(),
        "seed_prefixes": _seed_prefixes_meta(),
        "results": [],
        "group_summaries": {},
        "group_gates": {},
        "gates": gates,
        "d_gate": {"pass": False, "gates": gates, "blocked_by": blocked_by},
        "runtime_seconds": 0.0,
        "status_text": C.ETGI_STATUS_TEXT,
        "all_finite": True,
    })
    return _native(doc)


def _failed_record(truth_name, link, family, d, seed, exc):
    msg = f"{type(exc).__name__}: {exc}"[:500]
    false_checks = {
        "fd_ok": False, "final_eval_ok": False, "mode_converged": False,
        "mode_max_grad_ok": False, "optimizer_gtol_reached": False,
        "kkt_ok": False, "result_all_finite": False, "params_finite": False,
        "fd_all_finite": False,
    }
    return {
        "truth_name": truth_name, "link": link, "family": family,
        "d": int(d), "seed": int(seed),
        "truth_params": {}, "Y_shape": [int(C.D_T), int(C.D_M)],
        "fit_flags": {},
        "fd": {
            "ok": False, "error": msg, "objective": None,
            "directions": [], "max_rel_error": None,
            "tol": float(C.D_FD_TOL), "comparison_point": "raw0_init_truth",
            "all_finite": False,
        },
        "fit": {
            "optimizer_status": None, "optimizer_reason": "exception",
            "optimizer_nit": None, "optimizer_nfev": None,
            "optimizer_gtol_reached": False, "final_eval_ok": False,
            "objective_final": None, "mode_converged": False,
            "mode_reason": "exception", "mode_iterations": None,
            "mode_max_grad": None, "projected_grad_inf": None,
            "grad_inf": None, "all_finite_result": False,
            "failure_messages": [msg], "n_failure_messages": 1,
            "runtime_seconds": 0.0,
        },
        "numeric_checks": false_checks,
        "numeric_ok": False,
        "recovery": {
            "sets": {}, "mean_rel_max": None, "var_rel_max": None,
            "cov_frob_rel_max": None, "all_finite": False, "error": msg,
        },
        "recovery_ok": False,
        "test_nll": {
            "nll_true": None, "nll_fit": None, "abs_gap": None,
            "ok": False, "all_finite": False, "error": msg,
        },
        "recovery_pass": False, "fit_params": None,
        "all_finite": False, "error": msg, "runtime_seconds": 0.0,
    }


def build_document(protocol_ctx=None):
    pctx = C.protocol_context() if protocol_ctx is None else protocol_ctx
    if not pctx["checks"].get("all_ok", False):
        raise RuntimeError(f"ETGI protocol not frozen/valid: {pctx['checks']}")
    a_doc, a_err = _load_json_if_exists(C.A_PATH)
    b_doc, b_err = _load_json_if_exists(C.B_PATH)
    c_doc, c_err = _load_json_if_exists(C.C_PATH)
    a_ok = bool(a_err is None and _gate_ok(a_doc))
    b_ok = bool(b_err is None and _gate_ok(b_doc))
    c_ok = bool(c_err is None and _gate_ok(c_doc))
    if not (a_ok and b_ok and c_ok):
        reasons = []
        for err, ok, name in ((a_err, a_ok, "A"), (b_err, b_ok, "B"),
                              (c_err, c_ok, "C")):
            if err is not None:
                reasons.append(err)
            if not ok:
                reasons.append(f"{name.lower()}_gate_not_passed")
        return _blocked_document(pctx, not a_ok, not b_ok, not c_ok, reasons)
    t0 = time.time()
    results = []
    for truth_name, link, family in C.D_TRUTHS:
        for d in C.D_DIMS:
            for seed in C.D_SEEDS:
                try:
                    rec = _fit_one(truth_name, link, family, int(d), int(seed))
                except Exception as exc:
                    rec = _failed_record(
                        truth_name, link, family, int(d), int(seed), exc)
                results.append(rec)
    group_summaries = {}
    group_gates = {}
    n_seeds = len(C.D_SEEDS)
    min_pass = int(math.ceil(float(C.D_REC_MIN_SEED_FRAC) * n_seeds - 1e-12))
    all_groups_complete = True
    all_frac_ok = True
    for truth_name, link, family in C.D_TRUTHS:
        for d in C.D_DIMS:
            key = f"{truth_name}|d={int(d)}"
            grp = [r for r in results
                   if r["truth_name"] == truth_name and r["d"] == int(d)]
            n_rec = len(grp)
            n_pass = int(sum(1 for r in grp if r["recovery_pass"]))
            frac = float(n_pass / n_rec) if n_rec else None
            complete = bool(n_rec == n_seeds)
            frac_ok = bool(complete and n_pass >= min_pass)
            group_summaries[key] = {
                "truth_name": truth_name, "link": link, "family": family, "d": int(d),
                "n_records": n_rec, "n_recovery_pass": n_pass,
                "recovery_fraction": C.safe_float(frac),
                "min_pass_required": min_pass,
                "all_fit_numeric_ok": bool(all(r["numeric_ok"] for r in grp)),
                "all_seed_recovery_pass": bool(all(r["recovery_pass"] for r in grp)),
                "all_finite": bool(all(r["all_finite"] for r in grp)),
            }
            group_gates[key] = {
                "complete": complete,
                "recovery_fraction_ok": frac_ok,
                "all_fit_numeric_ok": bool(all(r["numeric_ok"] for r in grp)),
            }
            all_groups_complete = all_groups_complete and complete
            all_frac_ok = all_frac_ok and frac_ok
    all_fit_numeric_ok = bool(all(r["numeric_ok"] for r in results))
    fd_all_ok = bool(all(r["fd"]["ok"] and r["fd"]["all_finite"] for r in results))
    mode_all_ok = bool(all(r["numeric_checks"]["mode_converged"]
                           and r["numeric_checks"]["mode_max_grad_ok"] for r in results))
    kkt_all_ok = bool(all(r["numeric_checks"]["kkt_ok"]
                          and r["numeric_checks"]["optimizer_gtol_reached"]
                          and r["numeric_checks"]["final_eval_ok"] for r in results))
    finite_all_ok = bool(all(r["all_finite"] for r in results))
    expected_n = len(C.D_TRUTHS) * len(C.D_DIMS) * len(C.D_SEEDS)
    gates = {
        "complete_all_records": bool(len(results) == expected_n),
        "all_fit_numeric_ok": all_fit_numeric_ok,
        "fd_all_ok": fd_all_ok,
        "mode_all_ok": mode_all_ok,
        "kkt_all_ok": kkt_all_ok,
        "finite_all_ok": finite_all_ok,
        "all_groups_complete": bool(all_groups_complete),
        "recovery_fraction_all_ok": bool(all_frac_ok),
    }
    gates["all_ok"] = bool(all(gates.values()))
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    doc.update({
        "blocked_by_a_gate": False,
        "blocked_by_b_gate": False,
        "blocked_by_c_gate": False,
        "blocked_by": [],
        "blocked_reasons": [],
        "module": "etgi_v1_d_synthetic",
        "command": "formal",
        "truths": [list(x) for x in C.D_TRUTHS],
        "dims": [int(x) for x in C.D_DIMS],
        "seeds": [int(x) for x in C.D_SEEDS],
        "thresholds": _thresholds_meta(),
        "seed_prefixes": _seed_prefixes_meta(),
        "results": results,
        "group_summaries": group_summaries,
        "group_gates": group_gates,
        "gates": gates,
        "d_gate": {"pass": bool(gates["all_ok"]), "gates": gates,
                   "blocked_by": []},
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
        "status_text": C.ETGI_STATUS_TEXT,
        "all_finite": bool(
            gates["all_ok"] and finite_all_ok
            and C.all_finite_obj(_native(results))
            and C.all_finite_obj(group_summaries)
        ),
    })
    doc = _native(doc)
    doc["all_finite"] = bool(doc["all_finite"] and C.all_finite_obj(doc))
    return doc


def cmd_formal():
    doc = build_document()
    C.write_json(C.D_PATH, doc)
    print(f"WROTE {C.D_PATH} gates={doc['gates']} runtime={doc['runtime_seconds']:.2f}s")
    if not doc["gates"]["all_ok"]:
        print("D_GATE_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["formal"])
    args = ap.parse_args()
    if args.command == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()

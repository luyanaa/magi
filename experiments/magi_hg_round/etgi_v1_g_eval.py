#!/usr/bin/env python3
"""ETGI v1 stage G: development-only stable evaluation of stage-F fits.

Implements design rationale 25.  Formal evaluation runs only after the stage-F
gate passes; otherwise an explicit blocked archive is written.  The historical
six-animal test window is repeatedly used across development phases; this is
development evaluation only, not independent confirmation.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import nrc_bridge_common as N

SCHEMA = "magi_hg.etgi_v1.g_eval.v1"
MODULE = "etgi_v1_g_eval"
G_CUM_H = 8
G_LAG_REPORT_MAX = 32
G_PI = np.pi


def _native(obj):
    if isinstance(obj, dict):
        return {str(k): _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_native(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return C.safe_float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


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
    return bool(gates.get("all_ok") is True and all(v is not False for v in gates.values()))


def _params_from_f(fit_rec):
    pj = fit_rec.get("params")
    if not isinstance(pj, dict):
        raise ValueError("F fit params missing")
    link = str(fit_rec.get("link"))
    family = str(fit_rec.get("family"))
    d = int(C.K_DIM)
    m = int(C.N_OBS)
    required = ["A", "Q", "V0", "mu0", "C", "b"]
    if family == "nb":
        required.append("r")
    if link == "gain_softplus":
        required.append("gain")
    if link == "exp_linear":
        required.append("tau")
    for k in required:
        if k not in pj or pj[k] is None:
            raise ValueError(f"F fit params missing required field {k}")
    p = {}
    for k in ("A", "Q", "V0", "mu0", "C", "b"):
        p[k] = np.asarray(pj[k], dtype=np.float64)
    for k in ("gain", "tau"):
        if k in pj and pj[k] is not None:
            p[k] = float(pj[k])
    if "r" in pj and pj["r"] is not None:
        p["r"] = np.asarray(pj["r"], dtype=np.float64)
    shapes = {
        "A": (d, d), "Q": (d, d), "V0": (d, d),
        "mu0": (d,), "C": (m, d), "b": (m,),
    }
    for k, shp in shapes.items():
        if p[k].shape != shp:
            raise ValueError(f"F param {k} shape {p[k].shape} != {shp}")
        if not _finite_array(p[k]):
            raise ValueError(f"F param {k} nonfinite")
    p["Q"] = C.sym(p["Q"])
    p["V0"] = C.sym(p["V0"])
    for k in ("Q", "V0"):
        if not _finite_array(p[k]):
            raise ValueError(f"F param {k} nonfinite after symmetrize")
        try:
            np.linalg.cholesky(p[k])
        except Exception as exc:
            raise ValueError(f"F param {k} not SPD: {exc}") from exc
    if family == "nb":
        r = p["r"]
        if not _finite_array(r) or np.any(r <= 0.0):
            raise ValueError("F param r nonpositive or nonfinite")
        if r.ndim == 0:
            r = np.full((m,), float(r), dtype=np.float64)
        elif r.shape != (m,):
            raise ValueError(f"F param r shape {r.shape} != {(m,)}")
        p["r"] = r
    if link == "gain_softplus" and not (np.isfinite(p["gain"]) and p["gain"] > 0.0):
        raise ValueError("F param gain invalid")
    if link == "exp_linear" and not np.isfinite(p["tau"]):
        raise ValueError("F param tau nonfinite")
    return p


def _finite_array(x):
    return bool(np.all(np.isfinite(np.asarray(x, dtype=np.float64))))


def _pred_finite(pred, require_tails=True):
    if not isinstance(pred, dict):
        return False
    for k in ("logpmf", "pmf", "nll", "cdf_prev", "tail", "mean", "var",
              "lam_nodes", "gh_weights"):
        if k not in pred or not _finite_array(pred[k]):
            return False
    tt = pred.get("tail_thresholds")
    if require_tails:
        if not isinstance(tt, dict):
            return False
        for k in C.TAIL_THRESHOLDS:
            if str(k) not in tt or not _finite_array(tt[str(k)]):
                return False
    elif not isinstance(tt, dict):
        return False
    return True


def _rel_frob(a, b, denom_b=True):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not (_finite_array(a) and _finite_array(b)):
        return float("nan")
    den = float(np.linalg.norm(b, "fro")) if denom_b else 1.0
    return float(np.linalg.norm(a - b, "fro") / max(1e-12, den))


def _ci95(values):
    vals = np.asarray(values, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return None
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return [C.safe_float(lo), C.safe_float(hi)]


def _circular_indices(n, block, rng):
    n = int(n)
    block = int(block)
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=nblocks)
    out = np.concatenate([(int(s) + np.arange(block)) % n for s in starts])
    return out[:n].astype(np.int64)


def _fit_fixed_problem(animal, label, fit_rec, Y_train):
    p = _params_from_f(fit_rec)
    link = str(fit_rec["link"])
    family = str(fit_rec["family"])
    fit_flags = {k: False for k in ("A", "Q", "V0", "mu0", "C", "b", "r", "gain", "tau")}
    spec = L.spec_default(Y_train, p, family, link, fit_flags,
                          d=C.K_DIM, gauge_mode="free")
    problem = L.LaplaceProblem(Y_train, spec)
    raw = np.zeros(problem.n_raw, dtype=np.float64)
    p_eval, ctx, ms = problem.eval_mode(raw, return_hessian=True, warm=False)
    info = dict(ms.get("info", {}))
    if not info.get("converged", False):
        raise RuntimeError(f"fixed-parameter mode did not converge: {info}")
    z = np.asarray(ms["z"], dtype=np.float64)
    if z.shape != (problem.T, C.K_DIM) or not _finite_array(z):
        raise RuntimeError("fixed-parameter mode z nonfinite or wrong shape")
    Hdiag, off = problem.posterior_at_mode(ms, p_eval)
    _, fac = problem._block_solve(Hdiag, off, np.zeros((problem.T, C.K_DIM)), need_factor=True)
    Sdiag, Roff = problem._block_inverse_blocks(Hdiag, off, fac["factors"], fac["Ls"])
    P_end = np.asarray(Sdiag[-1], dtype=np.float64)
    P_end = 0.5 * (P_end + P_end.T)
    m_end = z[-1].copy()
    if not (_finite_array(Hdiag) and _finite_array(off)
            and _finite_array(Sdiag) and _finite_array(P_end)
            and _finite_array(m_end)):
        raise RuntimeError("fixed-parameter posterior covariance nonfinite")
    if P_end.shape != (C.K_DIM, C.K_DIM):
        raise RuntimeError(f"fixed-parameter P_end shape {P_end.shape}")
    try:
        np.linalg.cholesky(P_end)
    except Exception as exc:
        raise RuntimeError(f"fixed-parameter P_end not SPD: {exc}") from exc
    p_out = p_eval
    p_out["Q"] = C.sym(p_out["Q"])
    p_out["V0"] = C.sym(p_out["V0"])
    return {
        "params": p_out, "link": link, "family": family,
        "mode_info": info, "m_end": m_end, "P_end": P_end,
        "mode_iterations": int(info.get("iterations", 0)),
        "mode_max_grad": C.safe_float(info.get("max_grad")),
    }


def _forecast_trajectory(params, m_end, P_end, horizon):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Ps = []
    ms = []
    m = np.asarray(m_end, dtype=np.float64).copy()
    P = np.asarray(P_end, dtype=np.float64).copy()
    for _ in range(int(horizon)):
        m = A @ m
        P = A @ P @ A.T + Q
        P = 0.5 * (P + P.T)
        ms.append(m.copy())
        Ps.append(P.copy())
    mean_traj = np.empty((int(horizon), b.shape[0]), dtype=np.float64)
    var_latent = np.empty_like(mean_traj)
    for h in range(int(horizon)):
        mean_traj[h] = Cm @ ms[h] + b
        var_latent[h] = np.diag(Cm @ Ps[h] @ Cm.T)
    return mean_traj, np.maximum(var_latent, 0.0), ms, Ps


def _predictive(params, link, family, loc, var_lat, obs, order, need_tails=True):
    r = params.get("r") if family == "nb" else None
    gain = float(params.get("gain", 1.0)) if link == "gain_softplus" else 1.0
    tau = float(params.get("tau", 0.0)) if link == "exp_linear" else 0.0
    return C.predictive_mixture(link, family, loc, var_lat, obs, r=r,
                                gain=gain, tau=tau, order=int(order), dt=C.DT,
                                need_tails=need_tails)


def _empirical_lag_corr_1(y, k):
    y = np.asarray(y, dtype=np.float64)
    if y.size <= k:
        return None
    a = y[: y.size - k]
    b = y[k:]
    ma = float(np.mean(a))
    mb = float(np.mean(b))
    da = a - ma
    db = b - mb
    sa = float(np.sqrt(np.mean(da * da)))
    sb = float(np.sqrt(np.mean(db * db)))
    if not (np.isfinite(sa) and np.isfinite(sb)) or sa <= 0.0 or sb <= 0.0:
        return None
    val = float(np.mean(da * db) / (sa * sb))
    return val if np.isfinite(val) else None


def _analytic_predictive_cov(params, link, family, m_lat, P_lat):
    """Analytic single-time observation mean/covariance for z~N(m_lat,P_lat)."""
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    m_lat = np.asarray(m_lat, dtype=np.float64).reshape(-1)
    P_lat = C.sym(np.asarray(P_lat, dtype=np.float64))
    if m_lat.shape[0] != Cm.shape[1] or P_lat.shape != (Cm.shape[1], Cm.shape[1]):
        raise ValueError("latent mean/covariance shape mismatch")
    loc = Cm @ m_lat + b
    cov_eta = Cm @ P_lat @ Cm.T
    cov_eta = 0.5 * (cov_eta + cov_eta.T)
    v_eta = np.maximum(np.diag(cov_eta), 0.0)
    pm = _predictive(params, link, family, loc, v_eta, np.zeros_like(b),
                     C.G_COV_GH_ORDER, need_tails=False)
    mean_l = pm["mean"]
    m = b.shape[0]
    ai = np.broadcast_to(loc[:, None], (m, m))
    aj = np.broadcast_to(loc[None, :], (m, m))
    vi = np.broadcast_to(v_eta[:, None], (m, m))
    vj = np.broadcast_to(v_eta[None, :], (m, m))
    eprod, _ = C.pair_softplus_expectation(
        ai, vi, aj, vj, cov_eta, link, order=C.G_COV_GH_ORDER,
        dt=C.DT, gain=float(params.get("gain", 1.0)) if link == "gain_softplus" else 1.0,
        tau=float(params.get("tau", 0.0)) if link == "exp_linear" else 0.0)
    cov_y = eprod - np.outer(mean_l, mean_l)
    for i in range(m):
        cov_y[i, i] = pm["var"][i]
    cov_y = 0.5 * (cov_y + cov_y.T)
    finite = bool(
        _finite_array(mean_l) and _finite_array(pm["var"]) and _finite_array(cov_y)
        and _finite_array(loc) and _finite_array(v_eta)
        and C.all_finite_obj(pm)
    )
    return {
        "loc": loc, "cov_eta": cov_eta, "v_eta": v_eta,
        "mean_y": mean_l, "var_y": pm["var"], "cov_y": cov_y,
        "all_finite": finite,
    }


def _stationary_stats(params, link, family):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Pinf = C.sym(C.solve_discrete_lyapunov(A, Q))
    pred_cov = _analytic_predictive_cov(
        params, link, family, np.zeros(A.shape[0]), Pinf)
    return {
        "Pinf": Pinf,
        "v_eta": pred_cov["v_eta"],
        "var_y": pred_cov["var_y"],
        "cov_y": pred_cov["cov_y"],
        "mean_y": pred_cov["mean_y"],
        "all_finite": bool(pred_cov["all_finite"] and _finite_array(Pinf)),
    }


def _analytic_lag_corr(params, link, family, stat):
    A = np.asarray(params["A"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = stat["Pinf"]
    v_eta = stat["v_eta"]
    var_y = stat["var_y"]
    lags = np.arange(1, G_LAG_REPORT_MAX + 1, dtype=np.int64)
    cov_eta = np.empty((b.shape[0], lags.size), dtype=np.float64)
    for j, k in enumerate(lags):
        cross = Pinf @ np.linalg.matrix_power(A, int(k)).T
        ce = Cm @ cross @ Cm.T
        cov_eta[:, j] = np.diag(ce)
    bb = np.broadcast_to(b[:, None], cov_eta.shape)
    vv = np.broadcast_to(v_eta[:, None], cov_eta.shape)
    gain = float(params.get("gain", 1.0)) if link == "gain_softplus" else 1.0
    tau = float(params.get("tau", 0.0)) if link == "exp_linear" else 0.0
    cov_lam, _ = C.cov_from_latent(bb, vv, bb, vv, cov_eta, link,
                                   order=C.G_COV_GH_ORDER, dt=C.DT,
                                   gain=gain, tau=tau)
    out = {}
    for ui in range(b.shape[0]):
        row = []
        for j, k in enumerate(lags):
            denom = float(var_y[ui])
            if np.isfinite(denom) and denom > 0.0 and np.isfinite(cov_lam[ui, j]):
                val = float(cov_lam[ui, j] / denom)
            else:
                val = None
            row.append({"lag": int(k), "analytic_corr": val})
        out[str(C.PROBES[ui])] = row
    return out


def _tail_per_probe(pred, Y_test):
    out = {}
    for ui in range(Y_test.shape[1]):
        rows = {}
        y = Y_test[:, ui]
        for k in C.TAIL_THRESHOLDS:
            emp = float(np.mean(y >= float(k)))
            pr = float(np.mean(pred["tail_thresholds"][str(k)][:, ui]))
            rows[str(k)] = {
                "threshold": int(k),
                "emp_mean": C.safe_float(emp),
                "pred_mean": C.safe_float(pr),
                "abs_diff_mean": C.safe_float(abs(pr - emp)),
                "max_abs_cell_diff": C.safe_float(np.max(
                    np.abs(pred["tail_thresholds"][str(k)][:, ui] - (y >= float(k))))),
            }
        out[str(C.PROBES[ui])] = rows
    return out


def _pit_per_probe(pred, Y_test, animal):
    out = {}
    for ui in range(Y_test.shape[1]):
        probe = int(C.PROBES[ui])
        u = np.empty(Y_test.shape[0], dtype=np.float64)
        for h in range(Y_test.shape[0]):
            rng = np.random.default_rng(C.etgi_seed(C.G_PIT_SEED_PREFIX, animal, probe, h + 1))
            u[h] = float(rng.random())
        pit_raw = pred["cdf_prev"][:, ui] + u * pred["pmf"][:, ui]
        tol = float(C.C_PIT_ILLEGAL_TOL)
        illegal = int(np.sum((pit_raw < -tol) | (pit_raw > 1.0 + tol)))
        finite = bool(np.all(np.isfinite(pit_raw)))
        if finite:
            s = np.sort(pit_raw)
            n = s.size
            ks = float(max(np.max(np.arange(1, n + 1) / n - s),
                           np.max(s - np.arange(0, n) / n)))
            mean = float(np.mean(s))
            var = float(np.var(s))
        else:
            ks = mean = var = None
        out[str(probe)] = {
            "probe": probe, "n": int(Y_test.shape[0]),
            "pit_ks": C.safe_float(ks), "pit_mean": C.safe_float(mean),
            "pit_var": C.safe_float(var), "pit_min": C.safe_float(np.min(pit_raw)) if finite else None,
            "pit_max": C.safe_float(np.max(pit_raw)) if finite else None,
            "pit_raw_min": C.safe_float(np.min(pit_raw)) if finite else None,
            "pit_raw_max": C.safe_float(np.max(pit_raw)) if finite else None,
            "pit_illegal_count": illegal, "all_finite": finite,
            "clipped": False,
        }
    return out


def _cov_pack(pred32, Y_test):
    m = Y_test.shape[1]
    emp_cov = np.cov(Y_test, rowvar=False, ddof=0)
    S_cond = np.diag(np.mean(pred32["var"], axis=0))
    C_mu = np.cov(pred32["mean"], rowvar=False, ddof=0)
    S_pooled = S_cond + C_mu
    S_pooled = 0.5 * (S_pooled + S_pooled.T)
    h_cum = G_CUM_H
    n_blocks = Y_test.shape[0] // h_cum
    Yuse = Y_test[: n_blocks * h_cum]
    obs_cum = Yuse.reshape(n_blocks, h_cum, m).sum(axis=1)
    mean_use = pred32["mean"][: n_blocks * h_cum].reshape(n_blocks, h_cum, m)
    var_use = pred32["var"][: n_blocks * h_cum].reshape(n_blocks, h_cum, m)
    mean_cum = mean_use.sum(axis=1)
    var_cum = var_use.sum(axis=1)
    emp_cum = np.cov(obs_cum, rowvar=False, ddof=0)
    S_cond_cum = np.diag(np.mean(var_cum, axis=0))
    C_mu_cum = np.cov(mean_cum, rowvar=False, ddof=0)
    S_pooled_cum = S_cond_cum + C_mu_cum
    S_pooled_cum = 0.5 * (S_pooled_cum + S_pooled_cum.T)
    return {
        "emp_cov": emp_cov, "S_pooled": S_pooled, "S_cond": S_cond, "C_mu": C_mu,
        "rel_frob": _rel_frob(S_pooled, emp_cov),
        "obs_cum": obs_cum, "mean_cum": mean_cum, "var_cum": var_cum,
        "emp_cum": emp_cum, "S_pooled_cum": S_pooled_cum,
        "rel_frob_cum": _rel_frob(S_pooled_cum, emp_cum),
        "n_blocks": int(n_blocks), "cum_h": int(h_cum),
        "all_finite": bool(
            _finite_array(emp_cov) and _finite_array(S_pooled)
            and _finite_array(emp_cum) and _finite_array(S_pooled_cum)
            and np.isfinite(_rel_frob(S_pooled, emp_cov))
            and np.isfinite(_rel_frob(S_pooled_cum, emp_cum))
        ),
    }


def _lag_report(params, link, family, stat, Y_test):
    analytic = _analytic_lag_corr(params, link, family, stat)
    out = {}
    lag1 = {}
    for ui in range(Y_test.shape[1]):
        probe = int(C.PROBES[ui])
        ap = analytic[str(probe)]
        rows = []
        for k in range(1, G_LAG_REPORT_MAX + 1):
            emp = _empirical_lag_corr_1(Y_test[:, ui], k)
            a = ap[k - 1]["analytic_corr"]
            diff = None if (emp is None or a is None) else abs(float(emp) - float(a))
            row = {"lag": int(k), "empirical": C.safe_float(emp) if emp is not None else None,
                   "analytic": C.safe_float(a) if a is not None else None,
                   "abs_diff": C.safe_float(diff) if diff is not None else None}
            if k in C.G_LAGS:
                row["pre_registered_lag"] = True
            rows.append(row)
            if k == 1:
                lag1[str(probe)] = {
                    "lag": 1, "empirical": row["empirical"],
                    "analytic": row["analytic"], "abs_diff": row["abs_diff"],
                    "gate": bool(diff is not None and diff <= C.G_LAG1_ABS_TOL),
                }
        out[str(probe)] = rows
    return out, lag1


def _bootstrap_probe(animal, probe, pred_primary, pred_mean, Y_test, ui):
    T = Y_test.shape[0]
    B = int(C.G_BOOT_B)
    block = int(C.G_BOOT_BLOCK)
    nll_vals = np.asarray(pred_primary["nll"][:, ui], dtype=np.float64)
    y_obs = np.asarray(Y_test[:, ui], dtype=np.float64)
    pit_series = None
    u = np.empty(T, dtype=np.float64)
    for h in range(T):
        rngp = np.random.default_rng(C.etgi_seed(C.G_PIT_SEED_PREFIX, animal, probe, h + 1))
        u[h] = float(rngp.random())
    pit_series = np.asarray(pred_primary["cdf_prev"][:, ui], dtype=np.float64) + \
        u * np.asarray(pred_primary["pmf"][:, ui], dtype=np.float64)
    tail_series = {
        str(k): (np.asarray(pred_primary["tail_thresholds"][str(k)][:, ui], dtype=np.float64)
                 - (y_obs >= float(k)).astype(np.float64))
        for k in C.TAIL_THRESHOLDS
    }

    def seed_for(metric, b):
        return np.random.default_rng(C.etgi_seed(C.G_BOOT_SEED_PREFIX, animal, probe, metric, b))

    # NLL bootstrap draws
    nll_boot = np.empty(B, dtype=np.float64)
    undef_nll = 0
    for b in range(B):
        idx = _circular_indices(T, block, seed_for("nll", b))
        vals = nll_vals[idx]
        v = float(np.mean(vals)) if np.all(np.isfinite(vals)) else float("nan")
        nll_boot[b] = v
        if not np.isfinite(v):
            undef_nll += 1
    # tail bootstrap draws: paired (pred, emp) contributions per threshold; one index draw per b
    tail_boot = {str(k): np.empty(B, dtype=np.float64) for k in C.TAIL_THRESHOLDS}
    tail_pred_boot = {str(k): np.empty(B, dtype=np.float64) for k in C.TAIL_THRESHOLDS}
    tail_emp_boot = {str(k): np.empty(B, dtype=np.float64) for k in C.TAIL_THRESHOLDS}
    undef_tail = {str(k): 0 for k in C.TAIL_THRESHOLDS}
    for b in range(B):
        idx = _circular_indices(T, block, seed_for("tail", b))
        for k in C.TAIL_THRESHOLDS:
            ks = str(k)
            vdiff = float(np.mean(tail_series[ks][idx])) if np.all(
                np.isfinite(tail_series[ks][idx])) else float("nan")
            predv = float(np.mean(pred_primary["tail_thresholds"][ks][idx, ui]))
            empv = float(np.mean(y_obs[idx] >= float(k)))
            tail_boot[ks][b] = vdiff
            tail_pred_boot[ks][b] = predv
            tail_emp_boot[ks][b] = empv
            if not (np.isfinite(vdiff) and np.isfinite(predv) and np.isfinite(empv)):
                undef_tail[ks] += 1
    # PIT bootstrap draws
    pit_mean_boot = np.empty(B, dtype=np.float64)
    pit_var_boot = np.empty(B, dtype=np.float64)
    pit_undef = 0
    for b in range(B):
        idx = _circular_indices(T, block, seed_for("pit", b))
        vals = pit_series[idx]
        if np.all(np.isfinite(vals)):
            pit_mean_boot[b] = float(np.mean(vals))
            pit_var_boot[b] = float(np.var(vals))
        else:
            pit_mean_boot[b] = float("nan")
            pit_var_boot[b] = float("nan")
            pit_undef += 1
    # lag1 paired obs / predicted mean bootstrap draws
    pred_seq = np.asarray(pred_mean[:, ui], dtype=np.float64)
    lag1_obs_boot = np.empty(B, dtype=np.float64)
    lag1_pred_boot = np.empty(B, dtype=np.float64)
    lag1_diff_boot = np.empty(B, dtype=np.float64)
    lag1_undef = 0
    for b in range(B):
        idx = _circular_indices(T, block, seed_for("lag1", b))
        obs_r = _empirical_lag_corr_1(y_obs[idx], 1)
        pred_r = _empirical_lag_corr_1(pred_seq[idx], 1)
        if obs_r is None or pred_r is None:
            lag1_obs_boot[b] = float("nan")
            lag1_pred_boot[b] = float("nan")
            lag1_diff_boot[b] = float("nan")
            lag1_undef += 1
        else:
            lag1_obs_boot[b] = obs_r
            lag1_pred_boot[b] = pred_r
            lag1_diff_boot[b] = obs_r - pred_r
    tail_finite = all(
        _finite_array(tail_series[str(k)]) and _finite_array(tail_boot[str(k)])
        and _finite_array(tail_pred_boot[str(k)])
        and _finite_array(tail_emp_boot[str(k)]) and undef_tail[str(k)] == 0
        for k in C.TAIL_THRESHOLDS)
    all_finite = bool(
        tail_finite and undef_nll == 0 and pit_undef == 0 and lag1_undef == 0
        and _finite_array(nll_vals) and _finite_array(nll_boot)
        and _finite_array(pit_series) and _finite_array(pit_mean_boot)
        and _finite_array(pit_var_boot) and _finite_array(y_obs)
        and _finite_array(pred_seq) and _finite_array(lag1_obs_boot)
        and _finite_array(lag1_pred_boot) and _finite_array(lag1_diff_boot))
    return {
        "all_finite": all_finite,
        "probe": probe,
        "nll": {
            "mean": C.safe_float(np.mean(nll_vals)),
            "boot_mean": C.safe_float(np.nanmean(nll_boot)) if np.any(np.isfinite(nll_boot)) else None,
            "ci95": _ci95(nll_boot), "undefined_count": int(undef_nll), "draws": B,
        },
        "tail": {
            str(k): {
                "paired_diff_mean": C.safe_float(np.mean(tail_series[str(k)])),
                "paired_diff_boot_mean": C.safe_float(np.nanmean(tail_boot[str(k)]))
                if np.any(np.isfinite(tail_boot[str(k)])) else None,
                "paired_diff_ci95": _ci95(tail_boot[str(k)]),
                "pred_ci95": _ci95(tail_pred_boot[str(k)]),
                "emp_ci95": _ci95(tail_emp_boot[str(k)]),
                "undefined_count": int(undef_tail[str(k)]),
            } for k in C.TAIL_THRESHOLDS
        },
        "pit": {
            "mean_ci95": _ci95(pit_mean_boot), "var_ci95": _ci95(pit_var_boot),
            "undefined_count": int(pit_undef), "draws": B,
        },
        "lag1": {
            "obs_ci95": _ci95(lag1_obs_boot),
            "pred_mean_ci95": _ci95(lag1_pred_boot),
            "diff_ci95": _ci95(lag1_diff_boot),
            "undefined_count": int(lag1_undef), "draws": B,
        },
    }


def _bootstrap_cov(animal, Y_test, S_pooled, S_pooled_cum):
    T = Y_test.shape[0]
    m = Y_test.shape[1]
    B = int(C.G_BOOT_B)
    block = int(C.G_BOOT_BLOCK)
    cov_rel = np.empty(B, dtype=np.float64)
    cov_cum_rel = np.empty(B, dtype=np.float64)
    undef_cov = 0
    undef_cum = 0
    h_cum = G_CUM_H
    n_blocks = T // h_cum
    for b in range(B):
        rng = np.random.default_rng(C.etgi_seed(C.G_BOOT_SEED_PREFIX, animal, "cov", "pooled", b))
        idx = _circular_indices(T, block, rng)
        emp_b = np.cov(Y_test[idx], rowvar=False, ddof=0)
        rel = _rel_frob(S_pooled, emp_b)
        cov_rel[b] = rel
        if not np.isfinite(rel):
            undef_cov += 1
        rng2 = np.random.default_rng(C.etgi_seed(C.G_BOOT_SEED_PREFIX, animal, "cov_cum", "pooled", b))
        idx2 = _circular_indices(T, block, rng2)
        Yres = Y_test[idx2]
        Yuse = Yres[: n_blocks * h_cum]
        obs_cum_b = Yuse.reshape(n_blocks, h_cum, m).sum(axis=1)
        emp_cum_b = np.cov(obs_cum_b, rowvar=False, ddof=0)
        rel_c = _rel_frob(S_pooled_cum, emp_cum_b)
        cov_cum_rel[b] = rel_c
        if not np.isfinite(rel_c):
            undef_cum += 1
    return {
        "all_finite": bool(
            undef_cov == 0 and undef_cum == 0
            and _finite_array(cov_rel) and _finite_array(cov_cum_rel)),
        "pooled": {
            "boot_mean": C.safe_float(np.nanmean(cov_rel)) if np.any(np.isfinite(cov_rel)) else None,
            "ci95": _ci95(cov_rel), "undefined_count": int(undef_cov), "draws": B,
        },
        "pooled_cum": {
            "boot_mean": C.safe_float(np.nanmean(cov_cum_rel)) if np.any(np.isfinite(cov_cum_rel)) else None,
            "ci95": _ci95(cov_cum_rel), "undefined_count": int(undef_cum), "draws": B,
        },
    }


def _freegen_one(animal, label, params, link, family, stat, m_end, P_end):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    d = A.shape[0]
    m = b.shape[0]
    if family not in ("poisson", "nb"):
        raise ValueError(f"unknown family {family}")
    gain = float(params.get("gain", 1.0)) if link == "gain_softplus" else 1.0
    tau = float(params.get("tau", 0.0)) if link == "exp_linear" else 0.0
    r = params.get("r") if family == "nb" else None
    if family == "nb" and (r is None or not _finite_array(r) or np.any(np.asarray(r) <= 0.0)):
        raise ValueError("freegen NB r invalid")
    Pinf = np.asarray(stat.get("Pinf"), dtype=np.float64)
    target_train = np.asarray(stat.get("train_end_cov"), dtype=np.float64)
    if not (_finite_array(Pinf) and _finite_array(target_train)
            and target_train.shape == (m, m)):
        raise ValueError("freegen analytic covariance target invalid")
    try:
        Lpinf = np.linalg.cholesky(0.5 * (Pinf + Pinf.T))
        Lpend = np.linalg.cholesky(0.5 * (P_end + P_end.T))
        Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    except Exception as exc:
        return {"error": f"cholesky_failed:{type(exc).__name__}:{exc}",
                "all_finite": False}
    draws = int(C.G_FREEGEN_DRAWS)
    steps = int(C.G_FREEGEN_STEPS)
    out_modes = {}
    for mode in ("stationary", "train_end"):
        traj = np.empty((draws, steps, m), dtype=np.float64)
        for draw in range(draws):
            rng = np.random.default_rng(C.etgi_seed(C.G_FREEGEN_SEED_PREFIX, animal, label, mode, draw))
            if mode == "stationary":
                z = Lpinf @ rng.standard_normal(d)
            else:
                z = np.asarray(m_end, dtype=np.float64) + Lpend @ rng.standard_normal(d)
            for t in range(steps):
                eta = Cm @ z + b
                lam = C.DT * C.link_eval(eta, link, gain, tau)[0]
                if not _finite_array(lam) or np.any(lam < 0.0):
                    raise RuntimeError("freegen lambda nonfinite or negative")
                if family == "poisson":
                    y = rng.poisson(lam)
                else:
                    p_nb = r / (r + lam)
                    if not _finite_array(p_nb) or np.any((p_nb <= 0.0) | (p_nb >= 1.0)):
                        raise RuntimeError("freegen NB probability invalid")
                    y = rng.negative_binomial(r, p_nb)
                traj[draw, t] = np.asarray(y, dtype=np.float64)
                z = A @ z + Lq @ rng.standard_normal(d)
        target_cov = stat["cov_y"] if mode == "stationary" else stat["train_end_cov"]
        per_draw_rel = np.empty(draws, dtype=np.float64)
        per_draw_lag = np.empty((draws, m), dtype=np.float64)
        for draw in range(draws):
            emp = np.cov(traj[draw], rowvar=False, ddof=0)
            per_draw_rel[draw] = _rel_frob(emp, target_cov)
            for ui in range(m):
                v = _empirical_lag_corr_1(traj[draw, :, ui], 1)
                per_draw_lag[draw, ui] = float("nan") if v is None else float(v)
        mc = {
            "mean": np.mean(traj, axis=(0, 1)),
            "var": np.var(traj, axis=(0, 1)),
        }
        tails = {}
        for ui in range(m):
            probe = int(C.PROBES[ui])
            ty = {}
            for k in C.TAIL_THRESHOLDS:
                per_draw_freq = np.mean(traj[:, :, ui] >= float(k), axis=1)
                ty[str(k)] = {
                    "mc_mean": C.safe_float(np.mean(per_draw_freq)),
                    "ci95": _ci95(per_draw_freq),
                }
            lag_vals = per_draw_lag[:, ui]
            finite_lag = lag_vals[np.isfinite(lag_vals)]
            tails[str(probe)] = {
                "mc_mean": C.safe_float(mc["mean"][ui]),
                "mc_var": C.safe_float(mc["var"][ui]),
                "tail_freq": ty,
                "lag1": {
                    "mc_mean": C.safe_float(np.mean(finite_lag)) if finite_lag.size else None,
                    "ci95": _ci95(finite_lag),
                    "undefined_draws": int(draws - finite_lag.size),
                },
            }
        out_modes[mode] = {
            "seeds": {"prefix": C.G_FREEGEN_SEED_PREFIX, "animal": animal,
                      "label": label, "mode": mode, "draws": draws, "steps": steps},
            "per_probe": tails,
            "cov_rel_frob": {
                "per_draw": [C.safe_float(v) for v in per_draw_rel],
                "mc_mean": C.safe_float(np.nanmean(per_draw_rel))
                if np.any(np.isfinite(per_draw_rel)) else None,
                "ci95": _ci95(per_draw_rel),
                "undefined_draws": int(np.sum(~np.isfinite(per_draw_rel))),
                "target_label": "stationary_cov" if mode == "stationary" else "train_end_analytic_cov",
            },
            "all_finite": bool(np.all(np.isfinite(traj))),
        }
    return {"modes": out_modes,
            "all_finite": bool(all(v["all_finite"] for v in out_modes.values()))}


def _fit_eval(animal, label, fit_rec):
    t0 = time.time()
    counts = N.load_counts(animal)
    Yprobe = np.asarray(counts["Yprobes"], dtype=np.float64)
    Y_train = Yprobe[:C.T_FIT]
    Y_test = Yprobe[C.T_FIT:C.TOTAL_BINS]
    fixed = _fit_fixed_problem(animal, label, fit_rec, Y_train)
    params = fixed["params"]
    link = fixed["link"]
    family = fixed["family"]
    horizon = Y_test.shape[0]
    mean_traj, var_lat, _, _ = _forecast_trajectory(params, fixed["m_end"], fixed["P_end"], horizon)
    with np.errstate(all="ignore"):
        pred_primary = _predictive(params, link, family, mean_traj, var_lat, Y_test,
                                   C.G_PIT_ORDER, need_tails=True)
        pred32 = _predictive(params, link, family, mean_traj, var_lat, Y_test,
                             C.G_COV_GH_ORDER, need_tails=False)
        cov_pack = _cov_pack(pred32, Y_test)
        stat = _stationary_stats(params, link, family)
        train_end = _analytic_predictive_cov(
            params, link, family, fixed["m_end"], fixed["P_end"])
        stat["train_end_cov"] = train_end["cov_y"]
        lag_all, lag1 = _lag_report(params, link, family, stat, Y_test)
        tails = _tail_per_probe(pred_primary, Y_test)
        pit = _pit_per_probe(pred_primary, Y_test, animal)
        nll_by_probe = {}
        for ui in range(Y_test.shape[1]):
            probe = int(C.PROBES[ui])
            nll_by_probe[str(probe)] = {
                "mean_nll": C.safe_float(np.mean(pred_primary["nll"][:, ui])),
                "sum_nll": C.safe_float(np.sum(pred_primary["nll"][:, ui])),
                "all_finite": _finite_array(pred_primary["nll"][:, ui]),
            }
        nll_mean = C.safe_float(np.mean(pred_primary["nll"]))
        nll_total = C.safe_float(np.sum(pred_primary["nll"]))
        # candidate-gate booleans for this fit
        pit_ok = bool(all(
            row["all_finite"] and row["pit_illegal_count"] == 0
            and row["pit_ks"] is not None and row["pit_ks"] <= C.G_PIT_KS_TOL
            and row["pit_mean"] is not None and abs(row["pit_mean"] - 0.5) <= C.G_PIT_MEAN_TOL
            and row["pit_var"] is not None and abs(row["pit_var"] - C.G_PIT_VAR_TARGET) <= C.G_PIT_VAR_TOL
            for row in pit.values()))
        tail_ok = bool(all(
            v["abs_diff_mean"] is not None
            and np.isfinite(v["abs_diff_mean"])
            and v["abs_diff_mean"] <= C.G_TAIL_ABS_TOL
            for pr in tails.values() for v in pr.values()))
        lag1_ok = bool(all(v["gate"] for v in lag1.values()))
        cov_ok = bool(np.isfinite(cov_pack["rel_frob"])
                      and cov_pack["rel_frob"] <= C.G_COV_REL_FROB_TOL
                      and np.isfinite(cov_pack["rel_frob_cum"])
                      and cov_pack["rel_frob_cum"] <= C.G_COV_REL_FROB_TOL)
        tails_finite = all(
            v["abs_diff_mean"] is not None and v["emp_mean"] is not None
            and v["pred_mean"] is not None and v["max_abs_cell_diff"] is not None
            for pr in tails.values() for v in pr.values())
        lag_finite = all(
            row["empirical"] is not None and row["analytic"] is not None
            and row["abs_diff"] is not None
            for rows in lag_all.values() for row in rows)
        finite = bool(
            C.all_finite_obj(nll_by_probe) and C.all_finite_obj(tails)
            and tails_finite
            and C.all_finite_obj(pit) and all(row["all_finite"] for row in pit.values())
            and C.all_finite_obj(lag_all) and lag_finite
            and C.all_finite_obj(lag1) and C.all_finite_obj(cov_pack)
            and _finite_array(mean_traj) and _finite_array(var_lat)
            and _finite_array(fixed["m_end"]) and _finite_array(fixed["P_end"])
            and bool(stat.get("all_finite")) and bool(train_end.get("all_finite"))
            and bool(cov_pack.get("all_finite"))
            and _pred_finite(pred_primary, require_tails=True)
            and _pred_finite(pred32, require_tails=False)
        )
    return {
        "animal": animal, "label": label, "link": link, "family": family,
        "gain": C.safe_float(params.get("gain", 1.0)) if link == "gain_softplus" else None,
        "tau": C.safe_float(params.get("tau", 0.0)) if link == "exp_linear" else None,
        "mode_info": {k: v for k, v in fixed["mode_info"].items() if k != "last_obs_error"},
        "mode_iterations": fixed["mode_iterations"],
        "mode_max_grad": fixed["mode_max_grad"],
        "m_end": [C.safe_float(v) for v in fixed["m_end"]],
        "P_end": [[C.safe_float(v) for v in row] for row in fixed["P_end"]],
        "P_end_eig_minmax": [
            C.safe_float(np.min(np.linalg.eigvalsh(fixed["P_end"]))),
            C.safe_float(np.max(np.linalg.eigvalsh(fixed["P_end"]))),
        ],
        "Pinf_eig_minmax": [
            C.safe_float(np.min(np.linalg.eigvalsh(stat["Pinf"]))),
            C.safe_float(np.max(np.linalg.eigvalsh(stat["Pinf"]))),
        ],
        "forecast": {
            "nll_mean_per_cell": nll_mean,
            "nll_total_sum": nll_total,
            "nll_by_probe": nll_by_probe,
            "tail_by_probe": tails,
            "pit_by_probe": pit,
            "lag_by_probe": lag_all,
            "lag1_gate_by_probe": lag1,
            "covariance": {
                "emp_cov": cov_pack["emp_cov"].tolist(),
                "S_pooled": cov_pack["S_pooled"].tolist(),
                "S_cond": cov_pack["S_cond"].tolist(),
                "C_mu": cov_pack["C_mu"].tolist(),
                "rel_frob": cov_pack["rel_frob"],
                "emp_cum": cov_pack["emp_cum"].tolist(),
                "S_pooled_cum": cov_pack["S_pooled_cum"].tolist(),
                "rel_frob_cum": cov_pack["rel_frob_cum"],
                "n_blocks": cov_pack["n_blocks"], "cum_h": cov_pack["cum_h"],
            },
            "gate_checks": {
                "pit_ok": pit_ok, "tail_ok": tail_ok,
                "lag1_ok": lag1_ok, "cov_ok": cov_ok,
            },
            "all_finite": finite,
        },
        "runtime_seconds": C.safe_float(time.time() - t0),
        "_ok": True,
        "_params": params,
        "_m_end": fixed["m_end"],
        "_P_end": fixed["P_end"],
        "_stat": stat,
        "_pred_primary": pred_primary,
        "_pred_mean_gh32": pred32["mean"],
        "_Y_test": Y_test,
        "_cov_pack": cov_pack,
    }


def _blocked_document(pctx, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False, "blocked_by_f_gate": True}
    doc.update({
        "module": MODULE,
        "command": "formal",
        "dev_caveat": C.G_DEV_CAVEAT,
        "blocked_by_f_gate": True,
        "blocked_by": ["F"],
        "blocked_reasons": reasons,
        "thresholds": {
            "G_PIT_KS_TOL": float(C.G_PIT_KS_TOL),
            "G_PIT_MEAN_TOL": float(C.G_PIT_MEAN_TOL),
            "G_PIT_VAR_TOL": float(C.G_PIT_VAR_TOL),
            "G_TAIL_ABS_TOL": float(C.G_TAIL_ABS_TOL),
            "G_COV_REL_FROB_TOL": float(C.G_COV_REL_FROB_TOL),
            "G_LAG1_ABS_TOL": float(C.G_LAG1_ABS_TOL),
            "G_NLL_IMPROVE_TOL": float(C.G_NLL_IMPROVE_TOL),
            "G_PIT_ORDER": int(C.G_PIT_ORDER),
            "G_COV_GH_ORDER": int(C.G_COV_GH_ORDER),
            "G_BOOT_B": int(C.G_BOOT_B),
            "G_BOOT_BLOCK": int(C.G_BOOT_BLOCK),
            "G_FREEGEN_DRAWS": int(C.G_FREEGEN_DRAWS),
            "G_FREEGEN_STEPS": int(C.G_FREEGEN_STEPS),
            "G_CUM_H": int(G_CUM_H),
            "G_LAGS": list(C.G_LAGS),
        },
        "fits": [], "animals": {}, "bootstrap": {}, "freegen": {},
        "gates": gates,
        "g_gate": {"pass": False, "gates": gates,
                   "blocked_by_f_gate": True, "blocked_by": ["F"]},
        "gate_c_fixed": {"passed": False, "reason": "promotion fixed not passed this round"},
        "promotion_gate": {"passed": False, "scored": False, "promotion": "none"},
        "runtime_seconds": 0.0,
        "all_finite": True,
    })
    return _native(doc)




def _failed_fit_eval(animal, label, fit_rec, exc):
    link = str(fit_rec.get("link")) if isinstance(fit_rec, dict) else ""
    family = str(fit_rec.get("family")) if isinstance(fit_rec, dict) else ""
    msg = f"{type(exc).__name__}: {exc}"
    return {
        "animal": animal, "label": label, "link": link, "family": family,
        "gain": None, "tau": None,
        "mode_info": {"converged": False, "reason": "fit_eval_error"},
        "mode_iterations": None, "mode_max_grad": None,
        "m_end": [], "P_end": [],
        "P_end_eig_minmax": [None, None], "Pinf_eig_minmax": [None, None],
        "forecast": {
            "nll_mean_per_cell": None, "nll_total_sum": None,
            "nll_by_probe": {}, "tail_by_probe": {}, "pit_by_probe": {},
            "lag_by_probe": {}, "lag1_gate_by_probe": {},
            "covariance": {
                "emp_cov": [], "S_pooled": [], "S_cond": [], "C_mu": [],
                "rel_frob": None, "emp_cum": [], "S_pooled_cum": [],
                "rel_frob_cum": None, "n_blocks": 0, "cum_h": int(G_CUM_H),
            },
            "gate_checks": {
                "pit_ok": False, "tail_ok": False,
                "lag1_ok": False, "cov_ok": False,
            },
            "all_finite": False,
        },
        "error": msg,
        "runtime_seconds": 0.0,
        "_ok": False,
    }


def _failed_bootstrap_probe(probe, msg):
    return {
        "all_finite": False, "error": msg, "probe": int(probe),
        "nll": {"mean": None, "boot_mean": None, "ci95": None,
                "undefined_count": None, "draws": int(C.G_BOOT_B)},
        "tail": {
            str(k): {
                "paired_diff_mean": None, "paired_diff_boot_mean": None,
                "paired_diff_ci95": None, "pred_ci95": None, "emp_ci95": None,
                "undefined_count": None,
            } for k in C.TAIL_THRESHOLDS
        },
        "pit": {"mean_ci95": None, "var_ci95": None,
                "undefined_count": None, "draws": int(C.G_BOOT_B)},
        "lag1": {"obs_ci95": None, "pred_mean_ci95": None, "diff_ci95": None,
                 "undefined_count": None, "draws": int(C.G_BOOT_B)},
    }


def _failed_bootstrap_cov(msg):
    return {
        "all_finite": False, "error": msg,
        "pooled": {"boot_mean": None, "ci95": None,
                   "undefined_count": None, "draws": int(C.G_BOOT_B)},
        "pooled_cum": {"boot_mean": None, "ci95": None,
                       "undefined_count": None, "draws": int(C.G_BOOT_B)},
    }


def _freegen_failure(msg):
    return {"modes": {}, "all_finite": False, "error": msg}


def _bootstrap_record_ok(rec):
    return bool(isinstance(rec, dict) and rec.get("error") is None
                and rec.get("all_finite") is True)


def _bootstrap_label_ok(label_boot):
    if not isinstance(label_boot, dict):
        return False
    if not _bootstrap_record_ok(label_boot.get("pooled_cov")):
        return False
    for probe in C.PROBES:
        if not _bootstrap_record_ok(label_boot.get(str(probe))):
            return False
    return True


def _freegen_record_ok(rec):
    if not isinstance(rec, dict) or rec.get("error") is not None:
        return False
    if rec.get("all_finite") is not True:
        return False
    modes = rec.get("modes")
    if not isinstance(modes, dict) or set(modes.keys()) != {"stationary", "train_end"}:
        return False
    return all(isinstance(modes.get(mode), dict)
               and modes[mode].get("all_finite") is True
               for mode in ("stationary", "train_end"))


def build_document():
    pctx = C.protocol_context()
    if not pctx["checks"].get("all_ok", False):
        raise RuntimeError(f"ETGI protocol not frozen/valid: {pctx['checks']}")
    t0 = time.time()
    f_doc, f_err = _load_json_if_exists(C.F_PATH)
    f_ok = bool(f_err is None and _gate_ok(f_doc))
    if not f_ok:
        reasons = [f_err] if f_err else []
        reasons.append("f_gate_not_passed")
        return _blocked_document(pctx, reasons)
    fits_in = f_doc.get("fits", [])
    if not isinstance(fits_in, list) or len(fits_in) != len(C.ANIMALS) * 2:
        return _blocked_document(
            pctx, [f"unexpected_f_fits:{len(fits_in) if isinstance(fits_in, list) else 'nonlist'}"])
    by_key = {(str(r.get("animal")), str(r.get("label"))): r
              for r in fits_in if isinstance(r, dict)}
    if len(by_key) != len(fits_in):
        return _blocked_document(pctx, ["duplicate_or_invalid_f_fit_keys"])

    fit_evals = []
    for animal in C.ANIMALS:
        for label in ("selected", "baseline_exp_poisson"):
            rec = by_key.get((animal, label))
            if rec is None:
                ev = _failed_fit_eval(
                    animal, label, {},
                    RuntimeError(f"missing F fit {animal}/{label}"))
            else:
                try:
                    ev = _fit_eval(animal, label, rec)
                except Exception as exc:
                    ev = _failed_fit_eval(animal, label, rec, exc)
            fit_evals.append(ev)
            print(f"[G] {animal}/{label} "
                  f"mode_ok={ev.get('mode_info', {}).get('converged')} "
                  f"finite={ev.get('forecast', {}).get('all_finite')} "
                  f"ok={ev.get('_ok')}", flush=True)

    bootstrap = {}
    freegen = {}
    aux_failures = []
    for ev in fit_evals:
        animal = ev["animal"]
        label = ev["label"]
        animal_boot = bootstrap.setdefault(animal, {})
        label_boot = animal_boot.setdefault(label, {})
        if not ev.get("_ok"):
            msg = str(ev.get("error", "fit_eval_failed"))
            label_boot["pooled_cov"] = _failed_bootstrap_cov(msg)
            for probe in C.PROBES:
                label_boot[str(probe)] = _failed_bootstrap_probe(probe, msg)
            freegen.setdefault(animal, {})[label] = _freegen_failure(msg)
            aux_failures.append(f"fit_eval_failed:{animal}/{label}")
            continue
        try:
            label_boot["pooled_cov"] = _bootstrap_cov(
                animal, ev["_Y_test"], ev["_cov_pack"]["S_pooled"],
                ev["_cov_pack"]["S_pooled_cum"])
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            label_boot["pooled_cov"] = _failed_bootstrap_cov(msg)
            aux_failures.append(f"bootstrap_cov_failed:{animal}/{label}")
        for ui in range(ev["_Y_test"].shape[1]):
            probe = int(C.PROBES[ui])
            try:
                label_boot[str(probe)] = _bootstrap_probe(
                    animal, probe, ev["_pred_primary"], ev["_pred_mean_gh32"],
                    ev["_Y_test"], ui)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                label_boot[str(probe)] = _failed_bootstrap_probe(probe, msg)
                aux_failures.append(f"bootstrap_probe_failed:{animal}/{label}/{probe}")
        if not _bootstrap_record_ok(label_boot.get("pooled_cov")):
            aux_failures.append(f"bootstrap_cov_nonfinite:{animal}/{label}")
        for probe in C.PROBES:
            if not _bootstrap_record_ok(label_boot.get(str(probe))):
                aux_failures.append(
                    f"bootstrap_probe_nonfinite:{animal}/{label}/{int(probe)}")
        try:
            with np.errstate(all="ignore"):
                fg = _freegen_one(
                    animal, label, ev["_params"], ev["link"], ev["family"],
                    ev["_stat"], ev["_m_end"], ev["_P_end"])
            if not isinstance(fg, dict):
                raise RuntimeError("freegen returned non-dict")
            if "modes" not in fg:
                msg = str(fg.get("error", "freegen_missing_modes"))
                fg = _freegen_failure(msg)
            elif fg.get("all_finite") is not True:
                aux_failures.append(f"freegen_nonfinite:{animal}/{label}")
        except Exception as exc:
            fg = _freegen_failure(f"{type(exc).__name__}: {exc}")
            aux_failures.append(f"freegen_failed:{animal}/{label}")
        freegen.setdefault(animal, {})[label] = fg

    n_cells = len(C.ANIMALS) * C.N_OBS * (C.TOTAL_BINS - C.T_FIT)
    if all(ev.get("_ok") for ev in fit_evals):
        nll_sums = {}
        for ev in fit_evals:
            nll_sums.setdefault(ev["label"], []).append(
                float(np.sum(ev["_pred_primary"]["nll"])))
        base_nll = float(np.sum(nll_sums["baseline_exp_poisson"]) / n_cells)
        cand_nll = float(np.sum(nll_sums["selected"]) / n_cells)
        nll_improvement = float(base_nll - cand_nll)
        nll_gate = bool(
            np.isfinite(base_nll) and np.isfinite(cand_nll)
            and np.isfinite(nll_improvement)
            and nll_improvement >= C.G_NLL_IMPROVE_TOL)
    else:
        base_nll = cand_nll = nll_improvement = None
        nll_gate = False

    selected_evals = [ev for ev in fit_evals if ev["label"] == "selected"]
    selected_fits_ok = bool(
        len(selected_evals) == len(C.ANIMALS)
        and all(ev.get("_ok") for ev in selected_evals))
    fit_all_finite = bool(
        len(fit_evals) == len(C.ANIMALS) * 2
        and all(ev.get("_ok") and ev["forecast"]["all_finite"] for ev in fit_evals))
    freegen_all_ok = bool(all(
        _freegen_record_ok(freegen.get(a, {}).get(label))
        for a in C.ANIMALS
        for label in ("selected", "baseline_exp_poisson")))
    bootstrap_all_ok = bool(all(
        _bootstrap_label_ok(bootstrap.get(a, {}).get(label))
        for a in C.ANIMALS
        for label in ("selected", "baseline_exp_poisson")))
    all_calc_finite = bool(
        fit_all_finite and freegen_all_ok and bootstrap_all_ok
        and not aux_failures)
    gate_checks = {
        "f_gate_passed": bool(f_ok),
        "selected_pit_all_ok": bool(
            selected_fits_ok
            and all(ev["forecast"]["gate_checks"]["pit_ok"] for ev in selected_evals)),
        "selected_tail_all_ok": bool(
            selected_fits_ok
            and all(ev["forecast"]["gate_checks"]["tail_ok"] for ev in selected_evals)),
        "selected_cov_all_ok": bool(
            selected_fits_ok
            and all(ev["forecast"]["gate_checks"]["cov_ok"] for ev in selected_evals)),
        "selected_lag1_all_ok": bool(
            selected_fits_ok
            and all(ev["forecast"]["gate_checks"]["lag1_ok"] for ev in selected_evals)),
        "selected_pit_illegal_zero": bool(
            selected_fits_ok
            and all(
                len(ev["forecast"]["pit_by_probe"]) == C.N_OBS
                and all(row.get("all_finite") is True
                        and row.get("pit_illegal_count") == 0
                        for row in ev["forecast"]["pit_by_probe"].values())
                for ev in selected_evals)),
        "nll_improvement_ok": bool(nll_gate),
        "all_finite": bool(all_calc_finite),
    }
    gates = dict(gate_checks)
    gates["all_ok"] = bool(all(gates.values()))

    fits_out = []
    animals_out = {}
    for ev in fit_evals:
        fit_out = {k: v for k, v in ev.items() if not k.startswith("_")}
        fit_out["fit_ok"] = bool(ev.get("_ok"))
        fit_out["animal"] = ev["animal"]
        fit_out["label"] = ev["label"]
        fits_out.append(fit_out)
        forecast = ev["forecast"]
        cov = forecast["covariance"]
        animals_out.setdefault(ev["animal"], {})[ev["label"]] = {
            "link": ev["link"], "family": ev["family"],
            "fit_ok": bool(ev.get("_ok")),
            "mode_info": ev.get("mode_info", {}),
            "P_end_eig_minmax": ev.get("P_end_eig_minmax", [None, None]),
            "Pinf_eig_minmax": ev.get("Pinf_eig_minmax", [None, None]),
            "forecast_gate_checks": forecast["gate_checks"],
            "forecast_all_finite": bool(forecast["all_finite"]),
            "nll_mean_per_cell": forecast["nll_mean_per_cell"],
            "cov_rel_frob": cov["rel_frob"],
            "cov_rel_frob_cum": cov["rel_frob_cum"],
        }
    bootstrap_out = _native(bootstrap)
    freegen_out = _native(freegen)
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    doc.update({
        "module": MODULE,
        "command": "formal",
        "dev_caveat": C.G_DEV_CAVEAT,
        "f_source_sha256": C.sha_file(C.F_PATH),
        "blocked_by_f_gate": False,
        "blocked_by": [],
        "blocked_reasons": [],
        "thresholds": {
            "G_PIT_KS_TOL": float(C.G_PIT_KS_TOL),
            "G_PIT_MEAN_TOL": float(C.G_PIT_MEAN_TOL),
            "G_PIT_VAR_TOL": float(C.G_PIT_VAR_TOL),
            "G_TAIL_ABS_TOL": float(C.G_TAIL_ABS_TOL),
            "G_COV_REL_FROB_TOL": float(C.G_COV_REL_FROB_TOL),
            "G_LAG1_ABS_TOL": float(C.G_LAG1_ABS_TOL),
            "G_NLL_IMPROVE_TOL": float(C.G_NLL_IMPROVE_TOL),
            "G_PIT_ORDER": int(C.G_PIT_ORDER),
            "G_COV_GH_ORDER": int(C.G_COV_GH_ORDER),
            "G_BOOT_B": int(C.G_BOOT_B),
            "G_BOOT_BLOCK": int(C.G_BOOT_BLOCK),
            "G_FREEGEN_DRAWS": int(C.G_FREEGEN_DRAWS),
            "G_FREEGEN_STEPS": int(C.G_FREEGEN_STEPS),
            "G_CUM_H": int(G_CUM_H),
            "G_LAGS": list(C.G_LAGS),
            "G_LAG_REPORT_MAX": int(G_LAG_REPORT_MAX),
        },
        "nll_summary": {
            "n_cells": int(n_cells),
            "baseline_mean_nll": C.safe_float(base_nll)
            if base_nll is not None else None,
            "selected_mean_nll": C.safe_float(cand_nll)
            if cand_nll is not None else None,
            "improvement_baseline_minus_selected": C.safe_float(nll_improvement)
            if nll_improvement is not None else None,
            "gate_threshold": float(C.G_NLL_IMPROVE_TOL),
            "gate": bool(nll_gate),
        },
        "aux_failures": list(aux_failures),
        "fits": fits_out,
        "animals": animals_out,
        "bootstrap": bootstrap_out,
        "freegen": freegen_out,
        "gates": gates,
        "g_gate": {
            "pass": bool(gates["all_ok"]), "gates": gates,
            "gate_c_fixed_not_passed": True,
            "blocked_by": [],
            "blocked_by_f_gate": False,
        },
        "gate_c_fixed": {
            "passed": False,
            "reason": "promotion fixed not passed this round",
            "promotion": "none", "scored": False,
        },
        "promotion_gate": {"passed": False, "scored": False, "promotion": "none"},
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
        "all_finite": bool(gates["all_ok"] and all_calc_finite),
    })
    doc = _native(doc)
    doc["all_finite"] = bool(doc["all_finite"] and C.all_finite_obj(doc))
    return doc

def cmd_formal():
    doc = build_document()
    C.write_json(C.G_PATH, doc)
    print(f"WROTE {C.G_PATH} gates={doc['gates']} runtime={doc['runtime_seconds']:.2f}s")
    if not doc["gates"]["all_ok"]:
        print("G_GATE_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["formal"])
    args = ap.parse_args()
    if args.command == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()

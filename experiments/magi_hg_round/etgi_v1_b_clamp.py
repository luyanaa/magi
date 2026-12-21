#!/usr/bin/env python3
"""ETGI v1 stage B: matched clamp audit, archive reproduction, and dispersion scan.

Independent implementation of the archived STCA T2/T4 analytical clamp
semantics.  Only data/filter reconstruction and JSON utilities are reused from
``nrc_bridge_common``; STCA helpers are not used as numerical oracles.  No
promotion or scoring is performed here.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from scipy.special import betainc, betaincc, gammaln, gammainc, gammaincc, logsumexp

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_p0 as P0

ARCHIVE_PATH = Path("results/magi_hg/stca_v1_score.json")
SCHEMA = "magi_hg.etgi_v1.b_clamp.v1"
REPRO_MODELS = ("T2", "T4")
MODES = ("clamp_floor", "fixed")
GRID_LABELS = ("train", "eval")


# ---------------------------------------------------------------------------
# Native/JSON helpers
# ---------------------------------------------------------------------------
def _sf(x):
    return C.safe_float(x)


def _list_safe(arr):
    a = np.asarray(arr, dtype=np.float64)
    return [C.safe_float(v) for v in a.reshape(-1)]


def _mat_safe(arr):
    a = np.asarray(arr, dtype=np.float64)
    return [[C.safe_float(v) for v in row] for row in a]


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


def _rmin_key(rmin: float) -> str:
    return f"{float(rmin):.6g}"


# ---------------------------------------------------------------------------
# GH / distribution primitives (independent implementation)
# ---------------------------------------------------------------------------
def _gh(order: int):
    z, w, lw = C.gh_nodes(int(order))
    return (np.asarray(z, dtype=np.float64),
            np.asarray(w, dtype=np.float64),
            np.asarray(lw, dtype=np.float64))


def _poisson_logpmf(y, lam):
    yb, lb = np.broadcast_arrays(np.asarray(y, dtype=np.float64),
                                 np.asarray(lam, dtype=np.float64))
    safe = np.where(lb > 0.0, lb, 1.0)
    loglam = np.where(lb > 0.0, np.log(safe), -np.inf)
    term = np.where(yb > 0.0, yb * loglam, 0.0)
    val = term - lb - gammaln(yb + 1.0)
    return np.where((lb <= 0.0) & (yb > 0.0), -np.inf, val)


def _poisson_tail(k, lam):
    kk, ll = np.broadcast_arrays(np.asarray(k, dtype=np.float64),
                                 np.asarray(lam, dtype=np.float64))
    val = gammainc(kk, np.maximum(ll, 0.0))
    val = np.where(ll > 0.0, val, 0.0)
    return np.clip(val, 0.0, 1.0)


def _nb_branch_valid(r):
    rr = np.asarray(r, dtype=np.float64)
    return np.isfinite(rr) & (rr <= C.B_R_POISSON_LIMIT) & (rr > 0.0)


def _nb_logpmf_branch(y, lam, r):
    """NB logpmf with Poisson-limit branch when r is nonfinite/large/invalid."""
    yb, lb, rb = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64), np.asarray(lam, dtype=np.float64),
        np.asarray(r, dtype=np.float64))
    valid = _nb_branch_valid(rb)
    safe_r = np.where(valid, rb, 1.0)
    lf = np.maximum(lb, 0.0)
    safe_l = np.where(lf > 0.0, lf, 1.0)
    loglam = np.where(lf > 0.0, np.log(safe_l), -np.inf)
    logden = np.log(safe_r + lf)
    term = np.where(yb > 0.0, yb * (loglam - logden), 0.0)
    nb = (gammaln(yb + safe_r) - gammaln(safe_r) - gammaln(yb + 1.0)
          + safe_r * (np.log(safe_r) - logden) + term)
    nb = np.where((lf <= 0.0) & (yb > 0.0), -np.inf, nb)
    pois = _poisson_logpmf(yb, lb)
    return np.where(valid, nb, pois)


def _nb_tail_branch(k, lam, r):
    kk, ll, rr = np.broadcast_arrays(
        np.asarray(k, dtype=np.float64), np.asarray(lam, dtype=np.float64),
        np.asarray(r, dtype=np.float64))
    valid = _nb_branch_valid(rr)
    safe_r = np.where(valid, rr, 1.0)
    lf = np.maximum(ll, 0.0)
    denom = safe_r + lf
    p = np.where(denom > 0.0, lf / np.maximum(denom, 1e-300), 0.0)
    p = np.clip(p, 0.0, 1.0)
    nb = betainc(kk, safe_r, p)
    nb = np.where(lf > 0.0, nb, 0.0)
    nb = np.clip(nb, 0.0, 1.0)
    pois = _poisson_tail(kk, ll)
    return np.where(valid, nb, pois)


def _poisson_cdf_prev(y, lam):
    yb, lb = np.broadcast_arrays(np.asarray(y, dtype=np.float64),
                                 np.asarray(lam, dtype=np.float64))
    lf = np.maximum(lb, 0.0)
    return np.where(yb > 0.0, gammaincc(yb, lf), 0.0)


def _nb_cdf_prev_branch(y, lam, r):
    yb, lb, rb = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64), np.asarray(lam, dtype=np.float64),
        np.asarray(r, dtype=np.float64))
    valid = _nb_branch_valid(rb)
    safe_r = np.where(valid, rb, 1.0)
    lf = np.maximum(lb, 0.0)
    x = safe_r / (safe_r + lf)
    nb = np.where(yb > 0.0, betainc(safe_r, yb, x), 0.0)
    pois = _poisson_cdf_prev(yb, lb)
    return np.where(valid, nb, pois)


# ---------------------------------------------------------------------------
# T4 softplus matching and dispersion
# ---------------------------------------------------------------------------
def _softplus_eval(loc_flat, v_flat, z, w, dt, need_second=False):
    a = np.asarray(loc_flat, dtype=np.float64).reshape(-1)
    v = np.maximum(np.asarray(v_flat, dtype=np.float64).reshape(-1), 0.0)
    n = a.size
    m1 = np.empty(n, dtype=np.float64)
    m2 = np.empty(n, dtype=np.float64) if need_second else None
    sv = np.sqrt(v)
    chunk = 256
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        x = a[s:e, None] + sv[s:e, None] * z[None, :]
        lam = float(dt) * np.logaddexp(0.0, x)
        m1[s:e] = lam @ w
        if need_second:
            m2[s:e] = (lam * lam) @ w
    return m1, m2


def _solve_softplus_intercepts(mu, v, dt, order, tol, max_iter):
    """Archive-compatible bisection, implemented independently."""
    mu_arr = np.asarray(mu, dtype=np.float64)
    v_arr = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    shape = np.broadcast(mu_arr, v_arr).shape
    m = np.broadcast_to(mu_arr, shape).reshape(-1).copy()
    vv = np.broadcast_to(v_arr, shape).reshape(-1).copy()
    n = m.size
    z, w, _ = _gh(order)
    zero = m <= 0.0
    active = ~zero
    lo = np.full(n, -80.0, dtype=np.float64)
    hi = np.full(n, 80.0, dtype=np.float64)
    expanded = 0
    flo = np.full(n, np.nan, dtype=np.float64)
    fhi = np.full(n, np.nan, dtype=np.float64)
    for _ in range(16):
        flo = _softplus_eval(lo, vv, z, w, dt)[0] - m
        fhi = _softplus_eval(hi, vv, z, w, dt)[0] - m
        need_lo = active & (flo > 0.0)
        need_hi = active & (fhi < 0.0)
        if not (np.any(need_lo) or np.any(need_hi)):
            break
        lo = np.where(need_lo, lo * 2.0, lo)
        hi = np.where(need_hi, hi * 2.0, hi)
        expanded += 1
    flo = _softplus_eval(lo, vv, z, w, dt)[0] - m
    fhi = _softplus_eval(hi, vv, z, w, dt)[0] - m
    bracketed = active & (flo <= 0.0) & (fhi >= 0.0)
    work = bracketed.copy()
    lo_w = lo.copy()
    hi_w = hi.copy()
    iters = 0
    for it in range(int(max_iter)):
        width = hi_w - lo_w
        todo = work & (width > float(tol))
        if not np.any(todo):
            break
        iters = it + 1
        mid = 0.5 * (lo_w + hi_w)
        fm = _softplus_eval(mid, vv, z, w, dt)[0] - m
        pos = fm > 0.0
        hi_w = np.where(todo & pos, mid, hi_w)
        lo_w = np.where(todo & (~pos), mid, lo_w)
    a = np.full(n, np.nan, dtype=np.float64)
    a[zero] = -80.0
    a[work] = 0.5 * (lo_w[work] + hi_w[work])
    bad = active & ~work
    if np.any(bad):
        a[bad] = np.where(flo[bad] > 0.0, lo[bad], hi[bad])
    residual = _softplus_eval(a, vv, z, w, dt)[0] - m
    width_final = np.where(work, hi_w - lo_w, np.inf)
    converged = work & (width_final <= float(tol) * 2.0 + 1e-15)
    rel = np.abs(residual) / np.maximum(np.abs(m), 1e-300)
    bwidth = float(np.max(width_final[work])) if np.any(work) else None
    summary = {
        "order": int(order),
        "bisection_tol": float(tol),
        "max_iter": int(max_iter),
        "iterations": int(iters),
        "bracket_expanded_count": int(expanded),
        "bracketed_count": int(np.sum(bracketed)),
        "not_bracketed_count": int(np.sum(active & ~bracketed)),
        "zero_target_count": int(np.sum(zero)),
        "converged_count": int(np.sum(converged)),
        "converged_all": bool(np.all(converged | zero)),
        "max_abs_residual": C.safe_float(np.max(np.abs(residual))) if n else None,
        "max_rel_residual": C.safe_float(np.max(rel)) if n else None,
        "max_bracket_width": C.safe_float(bwidth),
        "intercept_min": C.safe_float(np.min(a)) if n else None,
        "intercept_max": C.safe_float(np.max(a)) if n else None,
        "all_finite": bool(np.all(np.isfinite(a)) and np.all(np.isfinite(residual))),
    }
    return a.reshape(shape), summary


def _softplus_moments(a, v, dt, order, z=None, w=None):
    if z is None or w is None:
        z, w, _ = _gh(order)
    shape = np.broadcast(a, v).shape
    af, vf = np.broadcast_arrays(np.asarray(a, dtype=np.float64),
                                 np.asarray(v, dtype=np.float64))
    m1, m2 = _softplus_eval(af.reshape(-1), vf.reshape(-1), z, w, dt, need_second=True)
    m1 = m1.reshape(shape)
    m2 = m2.reshape(shape)
    raw_var = m2 - m1 * m1
    var = np.maximum(raw_var, 0.0)
    return {
        "mean_lam": m1,
        "second_lam": m2,
        "var_lam": var,
        "var_lam_raw": raw_var,
        "negative_raw_var_count": int(np.sum(raw_var < 0.0)),
    }


def _r4_solution(mu, v, mean_lam, second_lam, var_lam, bounds):
    mu = np.asarray(mu, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    mean_lam = np.asarray(mean_lam, dtype=np.float64)
    second_lam = np.asarray(second_lam, dtype=np.float64)
    var_lam = np.maximum(np.asarray(var_lam, dtype=np.float64), 0.0)
    lo, hi = float(bounds[0]), float(bounds[1])
    extra_target = mu * mu * np.maximum(np.expm1(v), 0.0)
    var_target = mu + extra_target
    denom = extra_target - var_lam
    poisson = denom <= 0.0
    safe_den = np.where(poisson, 1.0, denom)
    r_raw = np.where(poisson, np.inf, second_lam / safe_den)
    finite_raw = np.isfinite(r_raw) & ~poisson
    r_clamped = np.where(poisson, np.inf, np.clip(r_raw, lo, hi))
    clamp_low = finite_raw & (r_raw < lo)
    clamp_high = finite_raw & (r_raw > hi)
    in_bounds = finite_raw & ~clamp_low & ~clamp_high
    fin = finite_raw
    extra_lam = np.where(np.isfinite(r_clamped),
                         second_lam / np.where(np.isfinite(r_clamped), r_clamped, 1.0),
                         0.0)
    pred_var = mean_lam + var_lam + extra_lam
    summary = {
        "formula": (
            "target_extra=mu^2*max(expm1(v),0); var_lam=E[lam^2]-E[lam]^2; "
            "if target_extra<=var_lam: r=inf (Poisson limit, clamp); else "
            "r=E[lam^2]/(target_extra-var_lam); clamp r to bounds"
        ),
        "r_bounds": [lo, hi],
        "n_cells": int(np.asarray(mu).size),
        "poisson_limit_count": int(np.sum(poisson)),
        "clamp_low_count": int(np.sum(clamp_low)),
        "clamp_high_count": int(np.sum(clamp_high)),
        "in_bounds_count": int(np.sum(in_bounds)),
        "clamp_total_count": int(np.sum(clamp_low) + np.sum(clamp_high)),
        "raw_finite_count": int(np.sum(fin)),
        "raw_finite_min": C.safe_float(np.min(r_raw[fin])) if np.any(fin) else None,
        "raw_finite_max": C.safe_float(np.max(r_raw[fin])) if np.any(fin) else None,
        "r_finite_min": C.safe_float(np.min(r_clamped[fin])) if np.any(fin) else None,
        "r_finite_max": C.safe_float(np.max(r_clamped[fin])) if np.any(fin) else None,
        "target_extra_sum": C.safe_float(np.sum(extra_target)),
        "var_lam_sum": C.safe_float(np.sum(var_lam)),
        "pred_var_over_target_mean_abs_err": C.safe_float(
            np.mean(np.abs(pred_var - var_target))),
        "pred_var_over_target_max_abs_err": C.safe_float(
            np.max(np.abs(pred_var - var_target))),
        "pred_var_over_target_max_rel_err": C.safe_float(
            np.max(np.abs(pred_var - var_target)
                   / np.maximum(np.abs(var_target), 1e-300))),
        "all_finite": bool(np.all(np.isfinite(r_clamped))
                           and np.all(np.isfinite(pred_var))
                           and np.all(np.isfinite(extra_target))),
    }
    return {
        "r_raw": r_raw,
        "r_clamped": r_clamped,
        "poisson_limit": poisson,
        "pred_var": pred_var,
        "extra_target": extra_target,
        "var_target": var_target,
        "summary": summary,
    }


def _t2_raw(v):
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    r_raw = np.where(v > 0.0, 1.0 / np.maximum(np.expm1(v), 1e-300), np.inf)
    poisson = (~np.isfinite(r_raw)) | (r_raw > C.B_R_POISSON_LIMIT) | (r_raw <= 0.0)
    r_eff = np.where(poisson, np.inf, r_raw)
    finite_r = np.isfinite(r_raw) & ~poisson
    summary = {
        "definition": "r2=1/expm1(v); v<=0 -> Poisson limit (inf)",
        "total_cells": int(r_raw.size),
        "poisson_limit_count": int(np.sum(poisson)),
        "finite_min": C.safe_float(np.min(r_raw[finite_r])) if np.any(finite_r) else None,
        "finite_max": C.safe_float(np.max(r_raw[finite_r])) if np.any(finite_r) else None,
    }
    return {
        "r_raw": r_raw,
        "r_eff": r_eff,
        "poisson_limit": poisson,
        "summary": summary,
    }


def _softplus_nodes(loc, v, dt, order, z, w):
    loc = np.asarray(loc, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    shape = loc.shape
    lf = loc.reshape(-1)
    vf = v.reshape(-1)
    sv = np.sqrt(vf)
    lam = np.empty((lf.size, z.size), dtype=np.float64)
    chunk = 256
    for s in range(0, lf.size, chunk):
        e = min(lf.size, s + chunk)
        x = lf[s:e, None] + sv[s:e, None] * z[None, :]
        lam[s:e] = float(dt) * np.logaddexp(0.0, x)
    return lam, shape


def _t4_logpmf_from_nodes(lam, shape, y, r, lw):
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    rr = np.asarray(r, dtype=np.float64).reshape(-1)
    n = yf.size
    out = np.empty(n, dtype=np.float64)
    chunk = 128
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        yy = yf[s:e, None]
        rmat = np.broadcast_to(rr[s:e, None], lam[s:e].shape)
        cond = _nb_logpmf_branch(yy, lam[s:e], rmat)
        vals = lw[None, :] + cond
        vals = np.where(np.isfinite(vals), vals, -np.inf)
        out[s:e] = logsumexp(vals, axis=1)
    return out.reshape(shape)


def _t4_tails_from_nodes(lam, shape, r, thresholds, lw, chunk=128):
    rr = np.asarray(r, dtype=np.float64).reshape(-1)
    n = rr.size
    outs = []
    for k in thresholds:
        out = np.empty(n, dtype=np.float64)
        kk = float(k)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            rmat = np.broadcast_to(rr[s:e, None], lam[s:e].shape)
            tc = _nb_tail_branch(kk, lam[s:e], rmat)
            good = np.isfinite(tc) & (tc > 0.0)
            logtc = np.where(good, np.log(np.where(good, tc, 1.0)), -np.inf)
            vals = np.where(good, lw[None, :] + logtc, -np.inf)
            lse = logsumexp(vals, axis=1)
            out[s:e] = np.where(np.isfinite(lse),
                                np.exp(np.clip(lse, -745.0, 0.0)), 0.0)
        outs.append(out.reshape(shape))
    return outs


def _t4_cdf_prev_from_nodes(lam, shape, y, r, w, chunk=128):
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    rr = np.asarray(r, dtype=np.float64).reshape(-1)
    n = yf.size
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        yy = yf[s:e, None]
        rmat = np.broadcast_to(rr[s:e, None], lam[s:e].shape)
        cdf = _nb_cdf_prev_branch(yy, lam[s:e], rmat)
        out[s:e] = cdf @ w
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Archive-compatible summaries
# ---------------------------------------------------------------------------
def _nll_summary(logpmf):
    lp = np.asarray(logpmf, dtype=np.float64)
    raw_nll = -lp
    floor_log = math.log(1e300)
    floor_hits = int(np.sum((~np.isfinite(raw_nll)) | (raw_nll > floor_log)))
    nonfinite_raw = int(np.sum(~np.isfinite(raw_nll)))
    nll = np.where(np.isfinite(raw_nll), raw_nll, floor_log)
    nll = np.minimum(nll, floor_log)
    O, H, n = nll.shape
    return {
        "overall": C.safe_float(np.mean(nll)),
        "h4": C.safe_float(np.mean(nll[:, 3, :])) if H >= 4 else None,
        "h8": C.safe_float(np.mean(nll[:, 7, :])) if H >= 8 else None,
        "by_horizon": _list_safe(np.array([np.mean(nll[:, hi, :]) for hi in range(H)])),
        "by_probe": _list_safe(np.array([np.mean(nll[:, :, ui]) for ui in range(n)])),
        "n_points": int(nll.size),
        "pmf_floor": 1e-300,
        "nll_floor_log": float(floor_log),
        "floor_hit_count": floor_hits,
        "raw_nonfinite_count": nonfinite_raw,
        "all_finite": bool(np.all(np.isfinite(nll))),
    }


def _tail_summary(pred_tails, obs, thresholds):
    obs = np.asarray(obs, dtype=np.float64)
    pred_mean, emp_mean, abs_diff = [], [], []
    pred_by_probe, emp_by_probe = [], []
    for k, pg in zip(thresholds, pred_tails):
        pg = np.asarray(pg, dtype=np.float64)
        p = float(np.mean(pg))
        e = float(np.mean(obs >= float(k)))
        pred_mean.append(p)
        emp_mean.append(e)
        abs_diff.append(abs(p - e))
        pred_by_probe.append([float(np.mean(pg[:, :, ui])) for ui in range(obs.shape[2])])
        emp_by_probe.append([float(np.mean(obs[:, :, ui] >= float(k)))
                             for ui in range(obs.shape[2])])
    fin = C.all_finite_obj([pred_mean, emp_mean, abs_diff, pred_by_probe, emp_by_probe])
    return {
        "thresholds": [int(k) for k in thresholds],
        "definition": (
            "pred_tail_mean_by_threshold=mean over grid of P(Y>=k); "
            "emp_tail_mean_by_threshold=mean over grid of 1(y>=k); "
            "pred/emp means are unweighted over the 48x8x12 grid"
        ),
        "pred_tail_mean_by_threshold": _list_safe(np.array(pred_mean)),
        "emp_tail_mean_by_threshold": _list_safe(np.array(emp_mean)),
        "abs_diff_by_threshold": _list_safe(np.array(abs_diff)),
        "max_abs_diff": C.safe_float(np.max(abs_diff)) if abs_diff else None,
        "pred_tail_mean_by_probe_by_threshold": [
            _list_safe(np.array(row)) for row in pred_by_probe],
        "emp_tail_mean_by_probe_by_threshold": [
            _list_safe(np.array(row)) for row in emp_by_probe],
        "all_finite": bool(fin),
    }


def _residual_moment_summary(obs, mean_model, var_model):
    obs = np.asarray(obs, dtype=np.float64)
    mu = np.asarray(mean_model, dtype=np.float64)
    var = np.maximum(np.asarray(var_model, dtype=np.float64), 1e-300)
    r = (obs - mu) / np.sqrt(var)
    mean_r = float(np.mean(r))
    var_r = float(np.mean((r - mean_r) ** 2))
    skew = float(np.mean(r ** 3))
    fourth = float(np.mean(r ** 4))
    mean_mu = float(np.mean(mu))
    mean_var = float(np.mean(var))
    var_mu = float(np.var(mu, ddof=1))
    pooled_var = float(mean_var + var_mu)
    pooled_fano = pooled_var / mean_mu if mean_mu > 0.0 else None
    emp_mean = float(np.mean(obs))
    emp_var = float(np.mean((obs - emp_mean) ** 2))
    emp_fano = emp_var / emp_mean if emp_mean > 0.0 else None
    by_probe = []
    for ui in range(obs.shape[2]):
        rp = r[:, :, ui]
        mp = mu[:, :, ui]
        vp = var[:, :, ui]
        mpr = float(np.mean(rp))
        pvar = float(np.mean(vp) + np.var(mp, ddof=1))
        mean_mp = float(np.mean(mp))
        by_probe.append({
            "probe": int(C.PROBES[ui]),
            "mean": C.safe_float(mpr),
            "var": C.safe_float(np.mean((rp - mpr) ** 2)),
            "skew": C.safe_float(np.mean(rp ** 3)),
            "fourth_moment": C.safe_float(np.mean(rp ** 4)),
            "pooled_var": C.safe_float(pvar),
            "pooled_fano": C.safe_float(pvar / mean_mp) if mean_mp > 0.0 else None,
            "mean_mu": C.safe_float(mean_mp),
        })
    all_fin = bool(np.all(np.isfinite(r)) and all(
        math.isfinite(float(x)) for x in
        [mean_r, var_r, skew, fourth, mean_mu, mean_var,
         pooled_var, emp_mean, emp_var]))
    return {
        "definition": (
            "r=(y-mean_model)/sqrt(var_model); mean=mean(r); var=mean((r-mean)^2); "
            "skew=mean(r^3); fourth_moment=mean(r^4); "
            "pooled_var=mean(var_model)+var(mean_model,ddof=1); "
            "pooled_fano=pooled_var/mean(mean_model); empirical stats use ddof=0"
        ),
        "overall": {
            "n": int(r.size),
            "mean": C.safe_float(mean_r),
            "var": C.safe_float(var_r),
            "skew": C.safe_float(skew),
            "fourth_moment": C.safe_float(fourth),
            "mean_mu": C.safe_float(mean_mu),
            "mean_var": C.safe_float(mean_var),
            "var_mu_ddof1": C.safe_float(var_mu),
            "pooled_var": C.safe_float(pooled_var),
            "pooled_fano": C.safe_float(pooled_fano),
            "empirical_mean": C.safe_float(emp_mean),
            "empirical_var_ddof0": C.safe_float(emp_var),
            "empirical_fano": C.safe_float(emp_fano),
        },
        "by_probe": by_probe,
        "all_finite": all_fin,
    }


def _mean_var_matching(model_mean, pred_var, mu, var_target):
    mean_err = np.abs(np.asarray(model_mean) - np.asarray(mu))
    var_err = np.abs(np.asarray(pred_var) - np.asarray(var_target))
    all_fin = bool(np.all(np.isfinite(mean_err)) and np.all(np.isfinite(var_err)))
    return {
        "target_mean": "mu=exp(clip(logDT+eta+0.5*v,-745,700))",
        "target_variance": "mu+mu^2*max(expm1(v),0)",
        "mean_abs_err_mean": C.safe_float(np.mean(mean_err)),
        "mean_max_abs_err": C.safe_float(np.max(mean_err)),
        "mean_max_rel_err": C.safe_float(
            np.max(mean_err / np.maximum(np.abs(np.asarray(mu)), 1e-300))),
        "variance_abs_err_mean_vs_S2_target": C.safe_float(np.mean(var_err)),
        "variance_max_abs_err_vs_S2_target": C.safe_float(np.max(var_err)),
        "variance_max_rel_err_vs_S2_target": C.safe_float(
            np.max(var_err / np.maximum(np.abs(np.asarray(var_target)), 1e-300))),
        "all_finite": all_fin,
    }


def _pit_summary_raw(pit_raw, tol):
    p = np.asarray(pit_raw, dtype=np.float64).reshape(-1)
    illegal = (p < -tol) | (p > 1.0 + tol)
    clipped = (p < 0.0) | (p > 1.0)
    flat = np.sort(p)
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N))) if N else 0.0
    return {
        "n": int(N),
        "mean": C.safe_float(np.mean(p)) if N else None,
        "var": C.safe_float(np.var(p)) if N else None,
        "ks": C.safe_float(ks),
        "min": C.safe_float(np.min(p)) if N else None,
        "max": C.safe_float(np.max(p)) if N else None,
        "pit_clipped_count": int(np.sum(clipped)),
        "pit_illegal_count": int(np.sum(illegal)),
        "pit_legality_tol": float(tol),
        "pit_legal_before_clip": bool(not np.any(illegal)),
        "all_finite": bool(np.all(np.isfinite(p))),
    }


def _draw_u(prefix, animal, grid_label, shape):
    """Deterministic per-cell uniforms with frozen seed parts.

    parts = (animal, grid_label, oi, hi+1, ui), matching C.pit_stats indexing.
    """
    u = np.empty(shape, dtype=np.float64)
    O, H, n = shape
    for oi in range(O):
        for hi in range(H):
            for ui in range(n):
                rng = np.random.default_rng(
                    C.etgi_seed(prefix, animal, grid_label, oi, hi + 1, ui))
                u[oi, hi, ui] = rng.random()
    return u


# ---------------------------------------------------------------------------
# Data loading and per-grid raw quantities
# ---------------------------------------------------------------------------
def _load_animal(animal: str):
    old, old_path = P0._load_old_cell(animal)
    rec = B.reconstruct_filter(animal, old["params"])
    eta_eval, v_raw_eval = B.forecast_from_filter(
        rec["ms"], rec["Ps"], rec["A"], rec["Q_calc"],
        rec["plugin_W"], rec["plugin_a"], B.ORIGINS, B.HORIZON)
    v_eval = np.maximum(v_raw_eval, 0.0)
    obs_eval = np.stack(
        [rec["hist_full"][int(r0):int(r0) + B.HORIZON, list(C.PROBES)]
         for r0 in B.ORIGINS], axis=0).astype(np.float64)
    eta_train, v_raw_train = B.forecast_from_filter(
        rec["ms"], rec["Ps"], rec["A"], rec["Q_calc"],
        rec["plugin_W"], rec["plugin_a"], B.S3_TRAIN_ORIGINS, B.S3_TRAIN_HORIZON)
    v_train = np.maximum(v_raw_train, 0.0)
    obs_train = np.stack(
        [[rec["hist_full"][int(r0) + hi, list(C.PROBES)]
          for hi in range(B.S3_TRAIN_HORIZON)] for r0 in B.S3_TRAIN_ORIGINS],
        axis=0).astype(np.float64)
    return {
        "animal": animal,
        "old_path": str(old_path),
        "rec": rec,
        "eval": {"eta": eta_eval, "v": v_eval, "obs": obs_eval},
        "train": {"eta": eta_train, "v": v_train, "obs": obs_train},
    }


def _grid_raw(grid, order):
    eta = grid["eta"]
    v = grid["v"]
    obs = grid["obs"]
    lm = C.LOGDT + eta
    mu = np.exp(np.clip(lm + 0.5 * v, -745.0, 700.0))
    var_target = mu + mu * mu * np.maximum(np.expm1(v), 0.0)
    t2 = _t2_raw(v)
    # T4 matching at the requested GH order
    a4, a4_summary = _solve_softplus_intercepts(
        mu, v, C.DT, order, C.B_MATCH_TOL, C.B_MATCH_MAX_ITER)
    z, w, lw = _gh(order)
    mom = _softplus_moments(a4, v, C.DT, order, z=z, w=w)
    r4 = _r4_solution(mu, v, mom["mean_lam"], mom["second_lam"],
                      mom["var_lam"], C.R4_BOUNDS)
    lam_nodes, shape = _softplus_nodes(a4, v, C.DT, order, z, w)
    return {
        "obs": obs,
        "eta": eta,
        "v": v,
        "mu": mu,
        "var_target": var_target,
        "T2": t2,
        "T4": {
            **r4,
            "a4": a4,
            "a4_summary": a4_summary,
            "moments": mom,
            "lam_nodes": lam_nodes,
            "shape": shape,
            "z": z, "w": w, "lw": lw,
            "order": int(order),
        },
    }


def _model_eval(model, raw, order, need_pit_u=None):
    """Evaluate one model at a fixed r configuration.

    raw contains the grid-specific fields.  ``r_override`` may be supplied in
    raw under key ``r_eval``; otherwise raw r_eff is used.
    """
    obs = raw["obs"]
    shape = obs.shape if model == "T4" else obs.shape
    if model == "T2":
        r = raw["T2"].get("r_eval", raw["T2"]["r_eff"])
        mu = raw["mu"]
        logpmf = _nb_logpmf_branch(obs, mu, r)
        pmf = np.exp(logpmf)
        cdf_prev = _nb_cdf_prev_branch(obs, mu, r)
        tails = [_nb_tail_branch(float(k), mu, r)
                 for k in C.B_EVAL_TAIL_THRESHOLDS]
        rf = np.asarray(r, dtype=np.float64)
        mean_model = mu
        var_model = np.where(np.isfinite(rf), mu + mu * mu / np.where(np.isfinite(rf), rf, 1.0), mu)
    else:
        t4 = raw["T4"]
        r = t4.get("r_eval", t4["r_clamped"])
        lam = t4["lam_nodes"]
        lw = t4["lw"]
        w = t4["w"]
        logpmf = _t4_logpmf_from_nodes(lam, shape, obs, r, lw)
        pmf = np.exp(logpmf)
        cdf_prev = _t4_cdf_prev_from_nodes(lam, shape, obs, r, w)
        tails = _t4_tails_from_nodes(lam, shape, r, C.B_EVAL_TAIL_THRESHOLDS, lw)
        rf = np.asarray(r, dtype=np.float64)
        mean_model = t4["moments"]["mean_lam"]
        var_model = t4["moments"]["var_lam"] + np.where(
            np.isfinite(rf),
            t4["moments"]["second_lam"] / np.where(np.isfinite(rf), rf, 1.0),
            0.0)
        var_model = mean_model + var_model
    out = {
        "logpmf": logpmf,
        "pmf": pmf,
        "cdf_prev": cdf_prev,
        "tails": tails,
        "mean_model": mean_model,
        "var_model": var_model,
        "r": r,
    }
    if need_pit_u is not None:
        raw_pit = cdf_prev + need_pit_u * pmf
        out["pit_raw"] = raw_pit
    return out


def _model_metrics(model, raw, ev, need_pit_u=None):
    obs = raw["obs"]
    nll = _nll_summary(ev["logpmf"])
    tail = _tail_summary(ev["tails"], obs, C.B_EVAL_TAIL_THRESHOLDS)
    resid = _residual_moment_summary(obs, ev["mean_model"], ev["var_model"])
    matching = _mean_var_matching(ev["mean_model"], ev["var_model"],
                                  raw["mu"], raw["var_target"])
    out = {
        "marginal_nll": nll,
        "marginal_tail": tail,
        "residual_moments": resid,
        "matching": matching,
    }
    if need_pit_u is not None:
        out["pit"] = _pit_summary_raw(ev["pit_raw"], C.B_PIT_ILLEGAL_TOL)
    return out


# ---------------------------------------------------------------------------
# Covariance / lag
# ---------------------------------------------------------------------------
def _cov_grid(vecs):
    X = np.asarray(vecs, dtype=np.float64).reshape(-1, np.asarray(vecs).shape[-1])
    Xc = X - np.mean(X, axis=0, keepdims=True)
    return (Xc.T @ Xc) / float(X.shape[0])


def _corr_from_cov(cov):
    M = np.asarray(cov, dtype=np.float64)
    info = {"ok": False, "reason": None, "min_diag": None}
    if not np.all(np.isfinite(M)):
        info["reason"] = "nonfinite_cov"
        return None, info
    d = np.diag(M)
    info["min_diag"] = C.safe_float(np.min(d)) if d.size else None
    if d.size == 0 or np.min(d) <= 0.0:
        info["reason"] = "nonpositive_diag"
        return None, info
    sd = np.sqrt(d)
    out = M / np.outer(sd, sd)
    np.fill_diagonal(out, 1.0)
    if not np.all(np.isfinite(out)):
        info["reason"] = "nonfinite_corr"
        return None, info
    info["ok"] = True
    return out, info


def _rel_frob(X, Y, eps=1e-12):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    den = max(float(np.linalg.norm(Y, ord="fro")), eps)
    return float(np.linalg.norm(X - Y, ord="fro") / den)


def _cov_metrics(pred, emp):
    pred = np.asarray(pred, dtype=np.float64)
    emp = np.asarray(emp, dtype=np.float64)
    cov_rel = _rel_frob(pred, emp)
    cp, ip = _corr_from_cov(pred)
    ce, ie = _corr_from_cov(emp)
    corr_rel = _rel_frob(cp, ce) if (cp is not None and ce is not None) else None
    tp = float(np.trace(pred))
    te = float(np.trace(emp))
    symp = 0.5 * (pred + pred.T)
    syme = 0.5 * (emp + emp.T)
    return {
        "cov_rel_frob": C.safe_float(cov_rel),
        "corr_rel_frob": C.safe_float(corr_rel),
        "corr_pred_ok": bool(ip["ok"]),
        "corr_emp_ok": bool(ie["ok"]),
        "corr_pred_reason": ip["reason"],
        "corr_emp_reason": ie["reason"],
        "trace_pred": C.safe_float(tp),
        "trace_emp": C.safe_float(te),
        "trace_ratio": C.safe_float(tp / te) if te > 0 else None,
        "eig_pred": _list_safe(np.linalg.eigvalsh(symp)),
        "eig_emp": _list_safe(np.linalg.eigvalsh(syme)),
    }


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    sx = float(np.dot(xc, xc))
    sy = float(np.dot(yc, yc))
    if not (sx > 0.0 and sy > 0.0):
        return None
    val = float(np.dot(xc, yc) / math.sqrt(sx * sy))
    return C.safe_float(val)


def _fresh_covariance_lag(obs, mean_model, var_model, lags=C.LAGS_A):
    obs = np.asarray(obs, dtype=np.float64)
    mean_model = np.asarray(mean_model, dtype=np.float64)
    var_model = np.asarray(var_model, dtype=np.float64)
    M = obs.shape[-1]
    S_cond = np.diag(np.mean(var_model, axis=(0, 1)))
    C_mu = _cov_grid(mean_model)
    S_pooled = S_cond + C_mu
    emp_cov = _cov_grid(obs)
    lag_by_probe = []
    for ui in range(M):
        mo = mean_model[:, :, ui].reshape(-1)
        ob = obs[:, :, ui].reshape(-1)
        mrow, orow, drow = [], [], []
        for k in lags:
            cm = _pearson(mo[:-k], mo[k:])
            co = _pearson(ob[:-k], ob[k:])
            mrow.append(cm)
            orow.append(co)
            drow.append(C.safe_float(abs(cm - co)) if (cm is not None and co is not None) else None)
        lag_by_probe.append({
            "probe": int(C.PROBES[ui]),
            "model_mean": mrow,
            "obs": orow,
            "abs_diff": drow,
        })
    lag_summary = {}
    for li, k in enumerate(lags):
        mvals = [row["model_mean"][li] for row in lag_by_probe]
        ovals = [row["obs"][li] for row in lag_by_probe]
        dvals = [row["abs_diff"][li] for row in lag_by_probe]
        lag_summary[str(int(k))] = {
            "model_mean_mean": C.safe_float(np.mean([x for x in mvals if x is not None]))
            if any(x is not None for x in mvals) else None,
            "obs_mean": C.safe_float(np.mean([x for x in ovals if x is not None]))
            if any(x is not None for x in ovals) else None,
            "abs_diff_mean": C.safe_float(np.mean([x for x in dvals if x is not None]))
            if any(x is not None for x in dvals) else None,
            "abs_diff_max": C.safe_float(np.max([x for x in dvals if x is not None]))
            if any(x is not None for x in dvals) else None,
        }
    return {
        "definition": {
            "grid": "48 origins x 8 horizons treated as 384 vectors of dimension 12",
            "S_cond": "diag(mean_grid(pred_var))",
            "C_mu": "cov_grid(mean_model, ddof=0)",
            "S_pooled": "S_cond + C_mu",
            "emp_cov": "cov_grid(obs, ddof=0)",
            "lag": "probe series grid[:,:,probe].reshape(-1); demeaning + Pearson/ddof=1",
        },
        "lags": [int(x) for x in lags],
        "S_cond": _mat_safe(S_cond),
        "C_mu": _mat_safe(C_mu),
        "S_pooled": _mat_safe(S_pooled),
        "emp_cov": _mat_safe(emp_cov),
        "metrics_pooled_vs_emp": _cov_metrics(S_pooled, emp_cov),
        "metrics_conditional_vs_emp": _cov_metrics(S_cond, emp_cov),
        "metrics_cmu_vs_emp": _cov_metrics(C_mu, emp_cov),
        "lag_summary": lag_summary,
        "lag_by_probe": lag_by_probe,
        "all_finite": bool(
            np.all(np.isfinite(S_cond)) and np.all(np.isfinite(C_mu))
            and np.all(np.isfinite(S_pooled)) and np.all(np.isfinite(emp_cov))),
    }


# ---------------------------------------------------------------------------
# Archive reproduction comparison
# ---------------------------------------------------------------------------
def _is_count_path(path: str) -> bool:
    key = path.split(".")[-1]
    return (key.endswith("_count") or key in {
        "n_cells", "n_points", "iterations", "order", "max_iter",
        "total_cells", "n", "thresholds", "n_bracketed",
    })


def _compare_values(path, ours, ref, mismatches):
    if isinstance(ref, dict):
        if not isinstance(ours, dict):
            mismatches.append({"path": path, "reason": "expected_dict",
                               "ours": _native(ours), "ref": _native(ref)})
            return
        for k, rv in ref.items():
            cp = f"{path}.{k}" if path else k
            if k not in ours:
                mismatches.append({"path": cp, "reason": "missing_key"})
                continue
            _compare_values(cp, ours[k], rv, mismatches)
        return
    if isinstance(ref, list):
        if not isinstance(ours, list) or len(ours) != len(ref):
            mismatches.append({"path": path, "reason": "list_shape",
                               "ours": _native(ours), "ref": _native(ref)})
            return
        for i, (ov, rv) in enumerate(zip(ours, ref)):
            _compare_values(f"{path}[{i}]", ov, rv, mismatches)
        return
    if ref is None:
        if ours is not None:
            mismatches.append({"path": path, "reason": "expected_none",
                               "ours": _native(ours), "ref": None})
        return
    if isinstance(ref, bool):
        if not isinstance(ours, bool) or ours != ref:
            mismatches.append({"path": path, "reason": "bool_mismatch",
                               "ours": _native(ours), "ref": ref})
        return
    if isinstance(ref, str):
        if not isinstance(ours, str) or not ours:
            mismatches.append({"path": path, "reason": "string_mismatch",
                               "ours": _native(ours), "ref": ref})
        return
    if isinstance(ref, (int, float)):
        if ours is None:
            mismatches.append({"path": path, "reason": "nonfinite_or_none",
                               "ours": None, "ref": ref})
            return
        if _is_count_path(path) and not isinstance(ref, float) or (
                _is_count_path(path) and isinstance(ref, (int, np.integer))):
            if int(round(float(ours))) != int(ref) or float(ours) != float(int(ref)):
                mismatches.append({"path": path, "reason": "count_mismatch",
                                   "ours": ours, "ref": ref})
            return
        diff = abs(float(ours) - float(ref))
        tol = C.B_ARCHIVE_ABS_TOL + C.B_ARCHIVE_REL_TOL * abs(float(ref))
        if not math.isfinite(diff) or diff > tol:
            mismatches.append({"path": path, "reason": "numeric_tolerance",
                               "ours": C.safe_float(ours), "ref": ref,
                               "abs_diff": C.safe_float(diff),
                               "tol": C.safe_float(tol)})
        return
    mismatches.append({"path": path, "reason": "unsupported_ref_type",
                       "ref": _native(ref)})


def _compare_archive(archive_animal, animal_rep):
    mismatches = []
    for model in REPRO_MODELS:
        ref_m = archive_animal["models"][model]
        our_m = animal_rep["models"][model]
        for field in ("marginal_nll", "marginal_tail", "residual_moments", "matching"):
            _compare_values(f"{model}.{field}", our_m[field], ref_m[field], mismatches)
    ref_shared = archive_animal["shared_matching"]
    our_shared = animal_rep["shared_matching"]
    for field in ("T2_r", "T4_a4", "T4_r4", "T4_moments"):
        _compare_values(f"shared_matching.{field}", our_shared[field],
                        ref_shared[field], mismatches)
    return mismatches


# ---------------------------------------------------------------------------
# Reproduction per animal
# ---------------------------------------------------------------------------
def _build_reproduction_animal(animal_data):
    animal = animal_data["animal"]
    grid = _grid_raw(animal_data["eval"], C.B_ARCHIVE_ORDER)
    T2 = grid["T2"]
    T4 = grid["T4"]
    obs = grid["obs"]
    mu = grid["mu"]
    v = grid["v"]
    var_target = grid["var_target"]
    # T2 direct NB (Poisson limit branch)
    ev2 = _model_eval("T2", grid, C.B_ARCHIVE_ORDER)
    met2 = _model_metrics("T2", grid, ev2)
    t2_matching = {
        "T2_r_poisson_limit_count": T2["summary"]["poisson_limit_count"],
        "T3_a3_matching": None,
        "T4_a4_matching": None,
        "T4_r4": None,
        "T5_s_zero_probe_count": None,
        **met2["matching"],
        "all_finite": bool(met2["matching"]["all_finite"]
                           and np.all(np.isfinite(ev2["var_model"]))),
    }
    # identity order of keys doesn't matter
    t2_matching["all_finite"] = bool(
        met2["matching"]["all_finite"]
        and np.all(np.isfinite(ev2["mean_model"]))
        and np.all(np.isfinite(ev2["var_model"]))
        and np.all(np.isfinite(ev2["logpmf"]))
        and met2["marginal_nll"]["all_finite"]
        and met2["marginal_tail"]["all_finite"]
        and met2["residual_moments"]["all_finite"])
    T2_doc = {
        "model": "T2",
        "marginal_nll": met2["marginal_nll"],
        "marginal_tail": met2["marginal_tail"],
        "residual_moments": met2["residual_moments"],
        "matching": t2_matching,
        "all_finite": t2_matching["all_finite"],
    }
    # T4 GH mixture at archive order 512
    ev4 = _model_eval("T4", grid, C.B_ARCHIVE_ORDER)
    met4 = _model_metrics("T4", grid, ev4)
    t4_matching = {
        "T2_r_poisson_limit_count": None,
        "T3_a3_matching": None,
        "T4_a4_matching": T4["a4_summary"],
        "T4_r4": T4["summary"],
        "T5_s_zero_probe_count": None,
        **met4["matching"],
        "all_finite": bool(
            met4["matching"]["all_finite"]
            and np.all(np.isfinite(ev4["mean_model"]))
            and np.all(np.isfinite(ev4["var_model"]))
            and np.all(np.isfinite(ev4["logpmf"]))
            and met4["marginal_nll"]["all_finite"]
            and met4["marginal_tail"]["all_finite"]
            and met4["residual_moments"]["all_finite"]),
    }
    T4_doc = {
        "model": "T4",
        "marginal_nll": met4["marginal_nll"],
        "marginal_tail": met4["marginal_tail"],
        "residual_moments": met4["residual_moments"],
        "matching": t4_matching,
        "all_finite": t4_matching["all_finite"],
    }
    mean_lam = T4["moments"]["mean_lam"]
    t4_mom = {
        "mean_lam_max_abs_err": C.safe_float(np.max(np.abs(mean_lam - mu))),
        "mean_lam_max_rel_err": C.safe_float(
            np.max(np.abs(mean_lam - mu) / np.maximum(np.abs(mu), 1e-300))),
        "negative_raw_var_count": int(T4["moments"]["negative_raw_var_count"]),
    }
    shared = {
        "T2_r": T2["summary"],
        "T4_a4": T4["a4_summary"],
        "T4_moments": t4_mom,
        "T4_r4": T4["summary"],
        "all_finite": bool(
            T2_doc["all_finite"] and T4_doc["all_finite"]
            and T4["a4_summary"]["all_finite"] and T4["summary"]["all_finite"]),
    }
    fresh = {
        "T2": _fresh_covariance_lag(obs, ev2["mean_model"], ev2["var_model"]),
        "T4": _fresh_covariance_lag(obs, ev4["mean_model"], ev4["var_model"]),
    }
    # order-256 sensitivity evaluation (T4 mixture; T2 identical analytic)
    sens = {}
    if C.B_EVAL_ORDER_REPRO != C.B_ARCHIVE_ORDER:
        grid256 = _grid_raw(animal_data["eval"], C.B_EVAL_ORDER_REPRO)
        ev2_256 = _model_eval("T2", grid256, C.B_EVAL_ORDER_REPRO)
        met2_256 = _model_metrics("T2", grid256, ev2_256)
        ev4_256 = _model_eval("T4", grid256, C.B_EVAL_ORDER_REPRO)
        met4_256 = _model_metrics("T4", grid256, ev4_256)
        sens = {
            "order": int(C.B_EVAL_ORDER_REPRO),
            "T2": {"marginal_nll": met2_256["marginal_nll"],
                   "marginal_tail": met2_256["marginal_tail"]},
            "T4": {"marginal_nll": met4_256["marginal_nll"],
                   "marginal_tail": met4_256["marginal_tail"]},
            "all_finite": bool(met2_256["marginal_nll"]["all_finite"]
                               and met4_256["marginal_nll"]["all_finite"]),
        }
    return {
        "animal": animal,
        "models": {"T2": T2_doc, "T4": T4_doc},
        "shared_matching": shared,
        "fresh": fresh,
        "sensitivity_order_256": sens,
        "all_finite": bool(T2_doc["all_finite"] and T4_doc["all_finite"]),
    }


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def _r_for_scan(model, raw, mode, rmin):
    if model == "T2":
        raw_r = raw["T2"]["r_raw"]
        poisson = raw["T2"]["poisson_limit"]
    else:
        raw_r = raw["T4"]["r_raw"]
        poisson = raw["T4"]["poisson_limit"]
    if mode == "clamp_floor":
        r = np.maximum(raw_r, float(rmin))
        hits = np.isfinite(raw_r) & (raw_r < float(rmin))
    else:
        r = np.full(raw_r.shape, float(rmin), dtype=np.float64)
        hits = np.ones(raw_r.shape, dtype=bool)
    return r, hits, poisson


def _scan_eval_for_animal(animal_data, u_train, u_eval,
                          raw_train=None, raw_eval=None):
    animal = animal_data["animal"]
    order = C.B_EVAL_ORDER_SCAN
    if raw_train is None:
        raw_train = _grid_raw(animal_data["train"], order)
    if raw_eval is None:
        raw_eval = _grid_raw(animal_data["eval"], order)
    out = {"animal": animal, "order": int(order), "models": {}}
    for model in REPRO_MODELS:
        out["models"][model] = {"modes": {m: {} for m in MODES}}
        for mode in MODES:
            for rmin in C.RMIN_GRID_B:
                rk = _rmin_key(rmin)
                rec = {}
                for label, raw, u in (("train", raw_train, u_train),
                                      ("eval", raw_eval, u_eval)):
                    r, hits, poisson = _r_for_scan(model, raw, mode, rmin)
                    raw_tmp = dict(raw)
                    if model == "T2":
                        raw_tmp["T2"] = dict(raw["T2"])
                        raw_tmp["T2"]["r_eval"] = r
                    else:
                        raw_tmp["T4"] = dict(raw["T4"])
                        raw_tmp["T4"]["r_eval"] = r
                    ev = _model_eval(model, raw_tmp, order, need_pit_u=u)
                    met = _model_metrics(model, raw_tmp, ev, need_pit_u=u)
                    rf = np.asarray(r, dtype=np.float64)
                    rec[label] = {
                        "marginal_nll": met["marginal_nll"],
                        "marginal_tail": met["marginal_tail"],
                        "pit": met["pit"],
                        "matching": met["matching"],
                        "clamp_hit_count": int(np.sum(hits)),
                        "clamp_hit_fraction": C.safe_float(
                            np.mean(hits) if hits.size else 0.0),
                        "total_cells": int(hits.size),
                        "raw_poisson_limit_count": int(np.sum(poisson)),
                        "effective_poisson_limit_count": int(np.sum(~np.isfinite(rf))),
                        "all_finite": bool(
                            met["marginal_nll"]["all_finite"]
                            and met["marginal_tail"]["all_finite"]
                            and met["pit"]["all_finite"]
                            and met["matching"]["all_finite"]
                            and np.all(np.isfinite(ev["mean_model"]))
                            and np.all(np.isfinite(ev["var_model"]))),
                    }
                out["models"][model]["modes"][mode][rk] = rec
    # fresh covariance/lag for each model/mode at selected rmin is added later
    return out


def _best_rmin_from_scan(animal_scans):
    """Aggregate train NLL across animals and choose minimum per model/mode."""
    selection = {}
    aggregate = {}
    for model in REPRO_MODELS:
        aggregate[model] = {}
        selection[model] = {}
        for mode in MODES:
            aggregate[model][mode] = {}
            best_r = None
            best_val = None
            best_idx = None
            rows = []
            for ri, rmin in enumerate(C.RMIN_GRID_B):
                rk = _rmin_key(rmin)
                total_nll = 0.0
                total_n = 0
                all_fin = True
                for ad in animal_scans:
                    cell = ad["models"][model]["modes"][mode][rk]["train"]
                    nll = cell["marginal_nll"]["overall"]
                    npts = cell["marginal_nll"]["n_points"]
                    if nll is None or not np.all(np.isfinite(nll)):
                        all_fin = False
                        total_nll = float("nan")
                        break
                    total_nll += float(nll) * int(npts)
                    total_n += int(npts)
                    all_fin = all_fin and bool(cell["all_finite"])
                mean_nll = (total_nll / total_n) if (all_fin and total_n > 0) else None
                rows.append({
                    "rmin": float(rmin),
                    "train_nll_mean": C.safe_float(mean_nll),
                    "train_cells": int(total_n),
                    "all_finite": bool(all_fin),
                })
                aggregate[model][mode][rk] = {
                    "rmin": float(rmin),
                    "train_nll_mean": C.safe_float(mean_nll),
                    "train_cells": int(total_n),
                    "all_finite": bool(all_fin),
                }
                if mean_nll is not None and np.isfinite(mean_nll):
                    if best_val is None or mean_nll < best_val:
                        best_val = mean_nll
                        best_r = float(rmin)
                        best_idx = ri
            selection[model][mode] = {
                "selected_rmin": best_r,
                "selected_grid_index": best_idx,
                "selected_train_nll_mean": C.safe_float(best_val),
                "tie_break": "first grid position",
            }
    return selection, aggregate



# ---------------------------------------------------------------------------
# Formal driver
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


def _blocked_document(pctx, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False, "blocked_by_a_gate": True}
    doc.update({
        "stage": "B",
        "status": "blocked",
        "blocked_by_a_gate": True,
        "blocked_by": ["A"],
        "blocked_reasons": list(reasons),
        "archive_path": str(ARCHIVE_PATH),
        "archive_sha256": None,
        "archive_sha_expected": C.STCA_SCORE_SHA,
        "archive_sha_ok": False,
        "archive_order": int(C.B_ARCHIVE_ORDER),
        "eval_order_repro": int(C.B_EVAL_ORDER_REPRO),
        "eval_order_scan": int(C.B_EVAL_ORDER_SCAN),
        "match_order": int(C.B_MATCH_ORDER),
        "match_tol": float(C.B_MATCH_TOL),
        "match_max_iter": int(C.B_MATCH_MAX_ITER),
        "r4_bounds": [float(x) for x in C.R4_BOUNDS],
        "r_poisson_limit": float(C.B_R_POISSON_LIMIT),
        "pit_seed_prefix": C.B_PIT_SEED_PREFIX,
        "reproduction": {
            "animals": {}, "archive_comparison_ok": False,
            "mismatch_count": None, "mismatches": [],
            "not_reproduced": ["joint (MC trajectory simulation; excluded by design)"],
        },
        "scan": {
            "animals": [], "selection": {}, "train_aggregate": {},
            "selected_fresh_covariance_lag": {},
            "pit_illegal_count_total": None,
            "pit_clipped_count_total": None,
            "selection_rule": ("minimum unweighted train-grid mean NLL across 6 animals; "
                               "tie-break by grid order"),
        },
        "gates": gates,
        "b_gate": {
            "pass": False, "gates": gates, "blocked_by": ["A"],
            "requirements": [
                "upstream A gate passed before B",
                "archive reproduction fields complete, finite, tolerance and exact counts",
                "scan complete and finite",
                "pit illegal count zero at B_PIT_ILLEGAL_TOL",
                "fresh analytical covariance/lag finite",
                "clamp attribution explicit",
            ],
        },
        "runtime_seconds": 0.0,
        "seed_prefixes": {"pit": C.B_PIT_SEED_PREFIX},
        "all_finite": True,
    })
    return _native(doc)


def build_document(protocol_ctx=None):
    t0 = time.time()
    pctx = C.protocol_context() if protocol_ctx is None else protocol_ctx
    if not pctx["checks"]["all_ok"]:
        raise RuntimeError("ETGI protocol/design frozen checks failed")
    a_doc, a_err = _load_json_if_exists(C.A_PATH)
    if a_err is not None or not _gate_ok(a_doc):
        reasons = []
        if a_err is not None:
            reasons.append(a_err)
        if a_doc is not None:
            reasons.append("a_gate_not_passed")
        if not reasons:
            reasons.append("a_gate_missing_or_invalid")
        return _blocked_document(pctx, reasons)
    archive = C.load_json(ARCHIVE_PATH)
    archive_sha = C.sha_file(ARCHIVE_PATH)
    archive_sha_ok = bool(archive_sha == C.STCA_SCORE_SHA)
    animals_out = {}
    animal_scans = []
    all_finite_raw = True
    mismatch_all = []
    repro_all_ok = True
    sens_all_ok = True
    fresh_all_ok = True
    for animal in C.ANIMALS:
        data = _load_animal(animal)
        rep = _build_reproduction_animal(data)
        archive_animal = archive["sections"]["P0-A"]["animals"][animal]
        mismatches = _compare_archive(archive_animal, rep)
        rep["archive_mismatches"] = _native(mismatches)
        rep["archive_compare_ok"] = bool(len(mismatches) == 0)
        repro_all_ok = repro_all_ok and rep["archive_compare_ok"]
        mismatch_all.extend(
            [{"animal": animal, **m} for m in mismatches])
        sens_all_ok = sens_all_ok and bool(rep["sensitivity_order_256"].get("all_finite", True))
        rep["fresh_all_finite"] = bool(
            rep["fresh"]["T2"]["all_finite"] and rep["fresh"]["T4"]["all_finite"])
        fresh_all_ok = fresh_all_ok and rep["fresh_all_finite"]
        animals_out[animal] = rep
        all_finite_raw = all_finite_raw and bool(rep["all_finite"])
        # scan grids at frozen scan order
        raw_train = _grid_raw(data["train"], C.B_EVAL_ORDER_SCAN)
        raw_eval = _grid_raw(data["eval"], C.B_EVAL_ORDER_SCAN)
        u_train = _draw_u(C.B_PIT_SEED_PREFIX, animal, "train", raw_train["obs"].shape)
        u_eval = _draw_u(C.B_PIT_SEED_PREFIX, animal, "eval", raw_eval["obs"].shape)
        scan = _scan_eval_for_animal(data, u_train, u_eval, raw_train, raw_eval)
        scan["_raw_eval"] = raw_eval
        animal_scans.append(scan)
    selection, aggregate = _best_rmin_from_scan(animal_scans)
    for scan, sel in zip(animal_scans, selection):
        sel_fresh = {}
        raw_eval = scan.get("_raw_eval")
        for model in REPRO_MODELS:
            sel_fresh[model] = {}
            for mode in MODES:
                rmin = sel[model][mode]["selected_rmin"]
                if rmin is None or raw_eval is None:
                    sel_fresh[model][mode] = None
                    continue
                r, _, _ = _r_for_scan(model, raw_eval, mode, rmin)
                raw_tmp = dict(raw_eval)
                if model == "T2":
                    raw_tmp["T2"] = dict(raw_eval["T2"])
                    raw_tmp["T2"]["r_eval"] = r
                else:
                    raw_tmp["T4"] = dict(raw_eval["T4"])
                    raw_tmp["T4"]["r_eval"] = r
                ev = _model_eval(model, raw_tmp, C.B_EVAL_ORDER_SCAN,
                                 need_pit_u=None)
                sel_fresh[model][mode] = _fresh_covariance_lag(
                    raw_eval["obs"], ev["mean_model"], ev["var_model"])
        scan["selected_fresh"] = sel_fresh
        scan.pop("_raw_eval", None)
        all_finite_raw = all_finite_raw and bool(scan.get("all_finite", True))
    # Evaluate per-animal scan all_finite aggregate
    scan_all_finite = True
    for scan in animal_scans:
        for model in REPRO_MODELS:
            for mode in MODES:
                for rmin in C.RMIN_GRID_B:
                    cell = scan["models"][model]["modes"][mode][_rmin_key(rmin)]
                    for split in GRID_LABELS:
                        scan_all_finite = scan_all_finite and bool(cell[split]["all_finite"])
        for model in REPRO_MODELS:
            for mode in MODES:
                sf = scan["selected_fresh"][model][mode]
                if sf is not None:
                    scan_all_finite = scan_all_finite and bool(sf["all_finite"])
    all_finite_raw = all_finite_raw and scan_all_finite
    # PIT legality across all scan candidates: must be 0 illegal for B gate?
    pit_illegal_total = 0
    pit_clipped_total = 0
    for scan in animal_scans:
        for model in REPRO_MODELS:
            for mode in MODES:
                for rmin in C.RMIN_GRID_B:
                    cell = scan["models"][model]["modes"][mode][_rmin_key(rmin)]
                    for split in GRID_LABELS:
                        pit = cell[split]["pit"]
                        pit_illegal_total += int(pit["pit_illegal_count"])
                        pit_clipped_total += int(pit["pit_clipped_count"])
    scan_structure_ok = bool(
        len(animal_scans) == len(C.ANIMALS)
        and set(selection.keys()) == set(REPRO_MODELS)
        and all(
            selection[m][mode]["selected_rmin"] is not None
            for m in REPRO_MODELS for mode in MODES))
    fresh_gate_ok = bool(fresh_all_ok and all(
        scan["selected_fresh"][m][mode] is not None
        and bool(scan["selected_fresh"][m][mode]["all_finite"])
        for scan in animal_scans for m in REPRO_MODELS for mode in MODES))
    gates = {
        "protocol_frozen": True,
        "archive_sha_ok": bool(archive_sha_ok),
        "reproduction_fields_complete_tol": bool(repro_all_ok),
        "reproduction_counts_exact": bool(repro_all_ok),
        "reproduction_all_finite": bool(
            all(animals_out[a]["all_finite"] for a in C.ANIMALS)),
        "sensitivity_order_repro_finite": bool(sens_all_ok),
        "scan_complete": bool(scan_structure_ok),
        "scan_all_finite": bool(scan_all_finite),
        "pit_illegal_zero": bool(pit_illegal_total == 0),
        "fresh_covariance_lag_finite": bool(fresh_gate_ok),
        "clamp_attribution_reported": True,
        "all_finite": bool(all_finite_raw),
    }
    gate_pass = bool(
        gates["protocol_frozen"] and gates["archive_sha_ok"]
        and gates["reproduction_fields_complete_tol"]
        and gates["reproduction_counts_exact"]
        and gates["reproduction_all_finite"]
        and gates["sensitivity_order_repro_finite"]
        and gates["scan_complete"] and gates["scan_all_finite"]
        and gates["pit_illegal_zero"]
        and gates["fresh_covariance_lag_finite"]
        and gates["clamp_attribution_reported"]
        and gates["all_finite"])
    gates["all_ok"] = bool(gate_pass)
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    doc.update({
        "blocked_by_a_gate": False,
        "blocked_by": [],
        "blocked_reasons": [],
        "stage": "B",
        "status": "completed" if gate_pass else "failed",
        "archive_path": str(ARCHIVE_PATH),
        "archive_sha256": archive_sha,
        "archive_sha_expected": C.STCA_SCORE_SHA,
        "archive_sha_ok": bool(archive_sha_ok),
        "archive_order": int(C.B_ARCHIVE_ORDER),
        "eval_order_repro": int(C.B_EVAL_ORDER_REPRO),
        "eval_order_scan": int(C.B_EVAL_ORDER_SCAN),
        "match_order": int(C.B_MATCH_ORDER),
        "match_tol": float(C.B_MATCH_TOL),
        "match_max_iter": int(C.B_MATCH_MAX_ITER),
        "r4_bounds": [float(x) for x in C.R4_BOUNDS],
        "r_poisson_limit": float(C.B_R_POISSON_LIMIT),
        "pit_seed_prefix": C.B_PIT_SEED_PREFIX,
        "pit_seed_parts": "etgi_seed(prefix, animal, grid_label, oi, hi+1, ui); single uniform per cell",
        "pit_illegal_tol": float(C.B_PIT_ILLEGAL_TOL),
        "reproduction": {
            "animals": _native(animals_out),
            "archive_comparison_ok": bool(repro_all_ok),
            "mismatch_count": int(len(mismatch_all)),
            "mismatches": _native(mismatch_all),
            "not_reproduced": ["joint (MC trajectory simulation; excluded by design)"],
        },
        "scan": {
            "animals": _native(animal_scans),
            "selection": _native(selection),
            "train_aggregate": _native(aggregate),
            "selected_fresh_covariance_lag": {
                ad["animal"]: _native(ad["selected_fresh"]) for ad in animal_scans
            },
            "pit_illegal_count_total": int(pit_illegal_total),
            "pit_clipped_count_total": int(pit_clipped_total),
            "selection_rule": "minimum unweighted train-grid mean NLL across 6 animals; tie-break by grid order",
        },
        "gates": gates,
        "b_gate": {
            "blocked_by": [],
            "gates": gates,
            "pass": bool(gate_pass),
            "requirements": [
                "archive reproduction fields complete, finite, tolerance and exact counts",
                "scan complete and finite",
                "pit illegal count zero at B_PIT_ILLEGAL_TOL",
                "fresh analytical covariance/lag finite",
                "clamp attribution explicit",
            ],
        },
        "runtime_seconds": C.safe_float(time.time() - t0),
        "seed_prefixes": {"pit": C.B_PIT_SEED_PREFIX},
        "all_finite": bool(all_finite_raw),
    })
    doc["all_finite"] = bool(doc["all_finite"] and C.all_finite_obj(doc))
    return doc


def cmd_formal():
    doc = build_document()
    C.write_json(C.B_PATH, doc)
    print(f"wrote {C.B_PATH}")
    print(f"b_gate={doc['b_gate']['pass']} all_finite={doc['all_finite']} "
          f"repro_ok={doc['reproduction']['archive_comparison_ok']} "
          f"mismatches={doc['reproduction']['mismatch_count']}")
    print(f"selection={doc['scan']['selection']}")
    return 0 if doc["b_gate"]["pass"] else 1


def main(argv=None):
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != "formal":
        print("usage: python -m experiments.magi_hg_round.etgi_v1_b_clamp formal")
        return 2
    return cmd_formal()


if __name__ == "__main__":
    raise SystemExit(main())

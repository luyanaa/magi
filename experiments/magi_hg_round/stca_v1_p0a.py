"""STCA v1 P0-A: same-mean tail ablation T0-T5 (new code only).

Read-only reuse is limited to Bridge filter/decoder reconstruction, counts
loading, old P0-B cells, and STCA v1 independent common helpers.  No old
ablation/metric implementation is imported or called.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import betainc, gammainc, gammaln, logsumexp

from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_common as R
from experiments.magi_hg_round import stca_v1_p0m as M

JOINT_SEED_TAG = "joint"
T3_T4_MODELS = ("T3", "T4")


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return R.sf(obj)
    return obj


def _softplus(x):
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def _poisson_logpmf_array(y, lam):
    y_b, lam_b = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64), np.asarray(lam, dtype=np.float64))
    safe_lam = np.where(lam_b > 0.0, lam_b, 1.0)
    loglam = np.where(lam_b > 0.0, np.log(safe_lam), -np.inf)
    term = np.where(y_b > 0.0, y_b * loglam, 0.0)
    val = term - lam_b - gammaln(y_b + 1.0)
    return np.where((lam_b <= 0.0) & (y_b > 0.0), -np.inf, val)


def _poisson_tail_array(k, lam):
    kk, ll = np.broadcast_arrays(
        np.asarray(k, dtype=np.float64), np.asarray(lam, dtype=np.float64))
    out = gammainc(kk, np.maximum(ll, 0.0))
    out = np.where(ll > 0.0, out, 0.0)
    return np.clip(out, 0.0, 1.0)


def _nb_logpmf_array(y, lam, r):
    y_b, lam_b, r_b = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64), np.asarray(lam, dtype=np.float64),
        np.asarray(r, dtype=np.float64))
    finite = np.isfinite(r_b) & (r_b <= 1e7) & (r_b > 0.0)
    out = _poisson_logpmf_array(y_b, lam_b)
    if np.any(finite):
        yf = y_b[finite]
        lf = np.maximum(lam_b[finite], 0.0)
        rf = r_b[finite]
        safe_l = np.where(lf > 0.0, lf, 1.0)
        loglam = np.where(lf > 0.0, np.log(safe_l), -np.inf)
        logden = np.log(rf + lf)
        term_y = np.where(yf > 0.0, yf * (loglam - logden), 0.0)
        logp = (gammaln(yf + rf) - gammaln(rf) - gammaln(yf + 1.0)
                + rf * (np.log(rf) - logden) + term_y)
        logp = np.where((lf <= 0.0) & (yf > 0.0), -np.inf, logp)
        out[finite] = logp
    return out


def _nb_tail_array(k, lam, r):
    kk, ll, rr = np.broadcast_arrays(
        np.asarray(k, dtype=np.float64), np.asarray(lam, dtype=np.float64),
        np.asarray(r, dtype=np.float64))
    finite = np.isfinite(rr) & (rr <= 1e7) & (rr > 0.0)
    out = _poisson_tail_array(kk, ll)
    if np.any(finite):
        lf = np.maximum(ll[finite], 0.0)
        rf = rr[finite]
        denom = rf + lf
        p = np.where(denom > 0.0, lf / np.maximum(denom, 1e-300), 0.0)
        p = np.clip(p, 0.0, 1.0)
        kf = kk[finite]
        tail = betainc(kf, rf, p)
        tail = np.where(lf > 0.0, tail, 0.0)
        out[finite] = np.clip(tail, 0.0, 1.0)
    return out


def _gh_softplus_mean_second(a_flat, v_flat, z, w, dt, need_second=False,
                             chunk=256):
    a_flat = np.asarray(a_flat, dtype=np.float64).reshape(-1)
    v_flat = np.maximum(np.asarray(v_flat, dtype=np.float64).reshape(-1), 0.0)
    n = int(a_flat.size)
    m1 = np.empty(n, dtype=np.float64)
    m2 = np.empty(n, dtype=np.float64) if need_second else None
    sqrt_v = np.sqrt(v_flat)
    for s in range(0, n, int(chunk)):
        e = min(n, s + int(chunk))
        x = a_flat[s:e, None] + sqrt_v[s:e, None] * z[None, :]
        lam = float(dt) * np.logaddexp(0.0, x)
        m1[s:e] = lam @ w
        if need_second:
            m2[s:e] = (lam * lam) @ w
    return m1, m2


def _softplus_moments(a, v, dt, order):
    z, w, _ = R.gh_nodes(int(order))
    shape = np.broadcast(a, v).shape
    a_f, v_f = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64), np.asarray(v, dtype=np.float64))
    m1, m2 = _gh_softplus_mean_second(
        a_f.reshape(-1), v_f.reshape(-1), z, w, dt, need_second=True)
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


def _solve_softplus_intercepts(mu, v, dt, order, tol, max_iter):
    mu_arr = np.asarray(mu, dtype=np.float64)
    v_arr = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    shape = np.broadcast(mu_arr, v_arr).shape
    m = np.broadcast_to(mu_arr, shape).reshape(-1).copy()
    vv = np.broadcast_to(v_arr, shape).reshape(-1).copy()
    n = int(m.size)
    z, w, _ = R.gh_nodes(int(order))
    zero_target = m <= 0.0
    active = ~zero_target
    lo = np.full(n, -80.0, dtype=np.float64)
    hi = np.full(n, 80.0, dtype=np.float64)
    expanded = 0
    flo = np.full(n, np.nan, dtype=np.float64)
    fhi = np.full(n, np.nan, dtype=np.float64)
    for _ in range(16):
        flo = _gh_softplus_mean_second(lo, vv, z, w, dt)[0] - m
        fhi = _gh_softplus_mean_second(hi, vv, z, w, dt)[0] - m
        need_lo = active & (flo > 0.0)
        need_hi = active & (fhi < 0.0)
        if not (np.any(need_lo) or np.any(need_hi)):
            break
        lo = np.where(need_lo, lo * 2.0, lo)
        hi = np.where(need_hi, hi * 2.0, hi)
        expanded += 1
    flo = _gh_softplus_mean_second(lo, vv, z, w, dt)[0] - m
    fhi = _gh_softplus_mean_second(hi, vv, z, w, dt)[0] - m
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
        fm = _gh_softplus_mean_second(mid, vv, z, w, dt)[0] - m
        pos = fm > 0.0
        hi_w = np.where(todo & pos, mid, hi_w)
        lo_w = np.where(todo & (~pos), mid, lo_w)
    a = np.full(n, np.nan, dtype=np.float64)
    a[zero_target] = -80.0
    a[work] = 0.5 * (lo_w[work] + hi_w[work])
    bad = active & ~work
    if np.any(bad):
        a[bad] = np.where(flo[bad] > 0.0, lo[bad], hi[bad])
    residual = _gh_softplus_mean_second(a, vv, z, w, dt)[0] - m
    width_final = np.where(work, hi_w - lo_w, np.inf)
    converged = work & (width_final <= float(tol) * 2.0 + 1e-15)
    rel = np.abs(residual) / np.maximum(np.abs(m), 1e-300)
    bracket_width_max = float(np.max(width_final[work])) if np.any(work) else None
    return a.reshape(shape), {
        "order": int(order),
        "bisection_tol": float(tol),
        "max_iter": int(max_iter),
        "iterations": int(iters),
        "bracket_expanded_count": int(expanded),
        "bracketed_count": int(np.sum(bracketed)),
        "not_bracketed_count": int(np.sum(active & ~bracketed)),
        "zero_target_count": int(np.sum(zero_target)),
        "converged_count": int(np.sum(converged)),
        "converged_all": bool(np.all(converged | zero_target)),
        "max_abs_residual": R.sf(np.max(np.abs(residual))) if n else None,
        "max_rel_residual": R.sf(np.max(rel)) if n else None,
        "max_bracket_width": R.sf(bracket_width_max),
        "intercept_min": R.sf(np.min(a)) if n else None,
        "intercept_max": R.sf(np.max(a)) if n else None,
        "all_finite": bool(np.all(np.isfinite(a)) and np.all(np.isfinite(residual))),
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
    poisson_limit = denom <= 0.0
    safe_denom = np.where(poisson_limit, 1.0, denom)
    r_raw = np.where(poisson_limit, np.inf, second_lam / safe_denom)
    finite_raw = np.isfinite(r_raw) & ~poisson_limit
    r_clamped = np.where(poisson_limit, np.inf,
                         np.clip(r_raw, lo, hi))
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
        "poisson_limit_count": int(np.sum(poisson_limit)),
        "clamp_low_count": int(np.sum(clamp_low)),
        "clamp_high_count": int(np.sum(clamp_high)),
        "in_bounds_count": int(np.sum(in_bounds)),
        "clamp_total_count": int(np.sum(clamp_low) + np.sum(clamp_high)),
        "raw_finite_count": int(np.sum(fin)),
        "raw_finite_min": R.sf(np.min(r_raw[fin])) if np.any(fin) else None,
        "raw_finite_max": R.sf(np.max(r_raw[fin])) if np.any(fin) else None,
        "r_finite_min": R.sf(np.min(r_clamped[fin])) if np.any(fin) else None,
        "r_finite_max": R.sf(np.max(r_clamped[fin])) if np.any(fin) else None,
        "target_extra_sum": R.sf(np.sum(extra_target)),
        "var_lam_sum": R.sf(np.sum(var_lam)),
        "pred_var_over_target_mean_abs_err": R.sf(np.mean(np.abs(pred_var - var_target))),
        "pred_var_over_target_max_abs_err": R.sf(np.max(np.abs(pred_var - var_target))),
        "pred_var_over_target_max_rel_err": R.sf(
            np.max(np.abs(pred_var - var_target) / np.maximum(np.abs(var_target), 1e-300))),
        "all_finite": bool(np.all(np.isfinite(r_clamped))
                           and np.all(np.isfinite(pred_var))
                           and np.all(np.isfinite(extra_target))),
    }
    return r_clamped, pred_var, extra_target, summary


def _softplus_mix_logpmf(a, v, y, r, dt, order, family):
    a0 = np.asarray(a, dtype=np.float64)
    orig_shape = a0.shape
    a = a0.reshape(-1)
    v = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    rr_arr = None if r is None else np.asarray(r, dtype=np.float64).reshape(-1)
    shape = orig_shape
    z, _, logw = R.gh_nodes(int(order))
    out = np.empty(a.size, dtype=np.float64)
    sqrt_v = np.sqrt(v)
    for s in range(0, a.size, 256):
        e = min(a.size, s + 256)
        x = a[s:e, None] + sqrt_v[s:e, None] * z[None, :]
        lam = float(dt) * np.logaddexp(0.0, x)
        yy = np.broadcast_to(y[s:e, None], lam.shape)
        if family == "poisson":
            safe_l = np.where(lam > 0.0, lam, 1.0)
            loglam = np.where(lam > 0.0, np.log(safe_l), -np.inf)
            term = np.where(yy > 0.0, yy * loglam, 0.0)
            cond = term - lam - gammaln(yy + 1.0)
            cond = np.where((yy <= 0.0) & (lam <= 0.0), 0.0, cond)
        elif family == "nb":
            if rr_arr is None:
                raise ValueError("T4 mixture requires r")
            rmat = np.broadcast_to(rr_arr[s:e, None], lam.shape)
            cond = _nb_logpmf_array(yy, lam, rmat)
        else:
            raise ValueError(f"unsupported family: {family}")
        vals = logw[None, :] + cond
        vals = np.where(np.isfinite(vals), vals, -np.inf)
        out[s:e] = logsumexp(vals, axis=1)
    return out.reshape(shape)


def _softplus_mix_tail(a, v, r, thresholds, dt, order, family):
    a0 = np.asarray(a, dtype=np.float64)
    orig_shape = a0.shape
    a = a0.reshape(-1)
    v = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    rr_arr = None if r is None else np.asarray(r, dtype=np.float64).reshape(-1)
    shape = orig_shape
    z, _, logw = R.gh_nodes(int(order))
    sqrt_v = np.sqrt(v)
    outs = []
    for k in thresholds:
        kkv = float(k)
        out = np.empty(a.size, dtype=np.float64)
        for s in range(0, a.size, 256):
            e = min(a.size, s + 256)
            x = a[s:e, None] + sqrt_v[s:e, None] * z[None, :]
            lam = float(dt) * np.logaddexp(0.0, x)
            if family == "poisson":
                tc = _poisson_tail_array(kkv, lam)
            elif family == "nb":
                if rr_arr is None:
                    raise ValueError("T4 mixture requires r")
                rmat = np.broadcast_to(rr_arr[s:e, None], lam.shape)
                tc = _nb_tail_array(kkv, lam, rmat)
            else:
                raise ValueError(f"unsupported family: {family}")
            good = np.isfinite(tc) & (tc > 0.0)
            logtc = np.where(good, np.log(np.where(good, tc, 1.0)), -np.inf)
            vals = np.where(good, logw[None, :] + logtc, -np.inf)
            lse = logsumexp(vals, axis=1)
            out[s:e] = np.where(np.isfinite(lse), np.exp(np.clip(lse, -745.0, 0.0)), 0.0)
        outs.append(out.reshape(shape))
    return outs


def _nll_summary(logpmf, nll_floor=1e-300):
    logpmf = np.asarray(logpmf, dtype=np.float64)
    raw_nll = -logpmf
    floor_log = math.log(1e300)
    floor_hits = int(np.sum((~np.isfinite(raw_nll)) | (raw_nll > floor_log)))
    nonfinite_raw = int(np.sum(~np.isfinite(raw_nll)))
    nll = np.where(np.isfinite(raw_nll), raw_nll, floor_log)
    nll = np.minimum(nll, floor_log)
    O, H, n = nll.shape
    return {
        "overall": float(np.mean(nll)),
        "h4": float(np.mean(nll[:, 3, :])),
        "h8": float(np.mean(nll[:, 7, :])),
        "by_horizon": [float(np.mean(nll[:, hi, :])) for hi in range(H)],
        "by_probe": [float(np.mean(nll[:, :, ui])) for ui in range(n)],
        "n_points": int(nll.size),
        "pmf_floor": float(nll_floor),
        "nll_floor_log": float(floor_log),
        "floor_hit_count": floor_hits,
        "raw_nonfinite_count": nonfinite_raw,
        "all_finite": bool(np.all(np.isfinite(nll))),
    }


def _tail_summary(pred_tails, obs, thresholds):
    obs = np.asarray(obs, dtype=np.float64)
    pred_mean = []
    emp_mean = []
    abs_diff = []
    pred_by_probe = []
    emp_by_probe = []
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
    return {
        "thresholds": [int(k) for k in thresholds],
        "definition": (
            "pred_tail_mean_by_threshold=mean over grid of P(Y>=k); "
            "emp_tail_mean_by_threshold=mean over grid of 1(y>=k); "
            "pred/emp means are unweighted over the 48x8x12 grid"
        ),
        "pred_tail_mean_by_threshold": pred_mean,
        "emp_tail_mean_by_threshold": emp_mean,
        "abs_diff_by_threshold": abs_diff,
        "max_abs_diff": float(np.max(abs_diff)) if abs_diff else None,
        "pred_tail_mean_by_probe_by_threshold": pred_by_probe,
        "emp_tail_mean_by_probe_by_threshold": emp_by_probe,
        "all_finite": bool(R.all_finite([pred_mean, emp_mean, abs_diff,
                                         pred_by_probe, emp_by_probe])),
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
        by_probe.append({
            "probe": int(B.PROBES[ui]),
            "mean": mpr,
            "var": float(np.mean((rp - mpr) ** 2)),
            "skew": float(np.mean(rp ** 3)),
            "fourth_moment": float(np.mean(rp ** 4)),
            "pooled_var": pvar,
            "pooled_fano": pvar / float(np.mean(mp)) if float(np.mean(mp)) > 0.0 else None,
            "mean_mu": float(np.mean(mp)),
        })
    return {
        "definition": (
            "r=(y-mean_model)/sqrt(var_model); mean=mean(r); var=mean((r-mean)^2); "
            "skew=mean(r^3); fourth_moment=mean(r^4); "
            "pooled_var=mean(var_model)+var(mean_model,ddof=1); "
            "pooled_fano=pooled_var/mean(mean_model); empirical stats use ddof=0"
        ),
        "overall": {
            "n": int(r.size),
            "mean": mean_r,
            "var": var_r,
            "skew": skew,
            "fourth_moment": fourth,
            "mean_mu": mean_mu,
            "mean_var": mean_var,
            "var_mu_ddof1": var_mu,
            "pooled_var": pooled_var,
            "pooled_fano": pooled_fano,
            "empirical_mean": emp_mean,
            "empirical_var_ddof0": emp_var,
            "empirical_fano": emp_fano,
        },
        "by_probe": by_probe,
        "all_finite": bool(np.all(np.isfinite(r))
                           and all(math.isfinite(float(x)) for x in
                                   [mean_r, var_r, skew, fourth, mean_mu, mean_var,
                                    pooled_var, emp_mean, emp_var])),
    }


def _draw_nb_rng(rng, mean, r, max_clip):
    mean_a, r_a = np.broadcast_arrays(
        np.asarray(mean, dtype=np.float64), np.asarray(r, dtype=np.float64))
    shape = mean_a.shape
    y = np.empty(shape, dtype=np.float64)
    pois_lim = (~np.isfinite(r_a)) | (r_a > 1e7) | (r_a <= 0.0)
    if np.any(pois_lim):
        y[pois_lim] = rng.poisson(np.maximum(mean_a[pois_lim], 0.0)).astype(np.float64)
    fin = ~pois_lim
    nb_latent_clip = 0
    if np.any(fin):
        mf = np.maximum(mean_a[fin], 0.0)
        rf = r_a[fin]
        gam = np.zeros_like(mf)
        pos = mf > 0.0
        if np.any(pos):
            gam[pos] = rng.gamma(shape=rf[pos], scale=mf[pos] / rf[pos])
        over = gam > float(max_clip)
        if np.any(over):
            nb_latent_clip = int(np.sum(over))
            gam = np.minimum(gam, float(max_clip))
        y[fin] = rng.poisson(gam).astype(np.float64)
    return y, nb_latent_clip, int(np.sum(pois_lim))


def _simulate_joint_ablation(animal, label, rec, data, grid, model_arrays,
                             obs, protocol, order, joint_draws, energy_draws):
    common = protocol["common"]
    abl = protocol["ablation"]
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    dt = float(common["dt"])
    eta_clip = float(common["eta_clip"])
    H = int(common["horizon"])
    m = len(probes)
    S = int(joint_draws)
    S_energy = int(energy_draws)
    max_clip = float(abl["max_count_clip"])
    seed_prefix = str(abl["free_seed_prefix"])
    coex_thr = [int(x) for x in common["coexceed_thresholds"]]
    var_p = float(abl["variogram_p"])
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    Ps = np.asarray(rec["Ps"], dtype=np.float64)
    k = int(A.shape[0])
    LQ, info_lq = R.safe_cholesky(R.symmetric(Q), "Q_calc")
    eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)[:, :H, :]
    v_eval = np.asarray(data["v_eval"], dtype=np.float64)[:, :H, :]
    s_vec = np.asarray(data["s_vec"], dtype=np.float64)
    mu = np.asarray(grid["mu"], dtype=np.float64)
    v_base = np.asarray(grid["v"], dtype=np.float64)
    obs_h = np.asarray(obs, dtype=np.float64)[:, :H, :]
    obs_vectors = obs_h.sum(axis=1)
    emp_cov = np.cov(obs_vectors, rowvar=False, ddof=0)
    emp_co_by_thr = []
    for c in coex_thr:
        ind = (obs_vectors >= float(c)).astype(np.float64)
        mat = ind.T @ ind / float(len(origins))
        emp_co_by_thr.append(float((mat.sum() - np.trace(mat)) / (m * (m - 1))))
    base = {
        "model": label,
        "H": H,
        "draws": S,
        "energy_draws": S_energy,
        "n_origins_expected": len(origins),
        "n_probes": m,
        "seed_prefix": seed_prefix,
        "seed_rule": (
            f"stca_seed({seed_prefix!r}, {JOINT_SEED_TAG!r}, animal, model, origin) "
            "per origin; energy_ind uses a separate deterministic tag"
        ),
        "empirical_vector_definition": "sum_{h=1..8} y_{origin,h,probe} cumulative counts",
        "energy_score_definition": (
            "per origin mean Euclidean distance of first energy_draws cumulative "
            "vectors to observed cumulative vector minus 0.5*mean pairwise Euclidean "
            "distance among those draws; average over origins"
        ),
        "variogram_score_definition": (
            f"per origin mean over all probe pairs i<j of "
            f"(|y_i-y_j|^{var_p}-mean_draws|Y_i-Y_j|^{var_p})^2; average over origins; "
            "equal weight all probe pairs"
        ),
        "coexceed_definition": (
            "per threshold c: mean over origins and ordered off-diagonal probe pairs "
            "of 1(Y_i>=c)*1(Y_j>=c), normalized by m*(m-1); scalar values mean over thresholds"
        ),
        "covariance_definition": (
            "S_cond=mean over origins of np.cov(cum_draws,ddof=0); "
            "C_mu=np.cov(sum_h mean_model,ddoff=0 across origins); "
            "S_pooled=S_cond+C_mu; empirical S_emp=np.cov(obs_cum,ddof=0); "
            "spectra are descending eigenvalues; Frobenius relative error vs S_emp"
        ),
        "LQ_cholesky": info_lq,
    }
    if LQ is None:
        return {**base, "all_origins_ok": False, "n_origins_success": 0,
                "all_finite": False, "error": "LQ_cholesky_failed"}
    cov_cond_sum = np.zeros((m, m), dtype=np.float64)
    co_pred_sum = np.zeros(len(coex_thr), dtype=np.float64)
    energy_sum = 0.0
    energy_ind_sum = 0.0
    variogram_sum = 0.0
    n_success = 0
    l0_failures = []
    l0_max_recon = 0.0
    l0_min_diag = math.inf
    eta_clip_low = 0
    eta_clip_high = 0
    lam_clip_count = 0
    nb_latent_clip_count = 0
    count_clip_count = 0
    max_lam_raw = 0.0
    max_count_raw = 0.0
    nonfinite_draws = 0
    # mean arrays used to compute pooled model covariance
    mean_model_grid = np.asarray(model_arrays[label]["mean_model"], dtype=np.float64)[:, :H, :]
    means_model_origin = mean_model_grid.sum(axis=1)
    for oi, origin in enumerate(origins):
        seed = R.stca_seed(seed_prefix, JOINT_SEED_TAG, animal, label, int(origin))
        rng = np.random.default_rng(seed)
        if label in ("T0", "T2"):
            if label == "T0":
                cum_rate = mu[oi].sum(axis=0)
                lam_b = np.broadcast_to(np.maximum(cum_rate, 0.0)[None, :], (S, m))
                raw = rng.poisson(lam_b).astype(np.float64)
                max_count_raw = max(max_count_raw, float(np.max(raw)))
                over_c = raw > max_clip
                if np.any(over_c):
                    count_clip_count += int(np.sum(over_c))
                    raw = np.minimum(raw, max_clip)
                cum = raw
            else:
                cum = np.zeros((S, m), dtype=np.float64)
                for hi in range(H):
                    mean_h = mu[oi, hi][None, :]
                    r_h = model_arrays["r2"][oi, hi][None, :]
                    yh, nbl, _ = _draw_nb_rng(
                        rng, np.broadcast_to(mean_h, (S, m)),
                        np.broadcast_to(r_h, (S, m)), max_clip)
                    nb_latent_clip_count += int(nbl)
                    max_count_raw = max(max_count_raw, float(np.max(yh)))
                    over_c = yh > max_clip
                    if np.any(over_c):
                        count_clip_count += int(np.sum(over_c))
                        yh = np.minimum(yh, max_clip)
                    cum += yh
            if not np.all(np.isfinite(cum)):
                nonfinite_draws += 1
        else:
            P0 = R.symmetric(Ps[origin - 1])
            L0, info0 = R.safe_cholesky(P0, f"P0[{animal}][{origin}]")
            if L0 is None:
                l0_failures.append({"origin": int(origin), "info": info0})
                continue
            l0_max_recon = max(l0_max_recon, float(info0["reconstruction_max_abs"]))
            l0_min_diag = min(l0_min_diag, float(info0["min_diag"]))
            delta = rng.standard_normal((S, k)) @ L0.T
            cum = np.zeros((S, m), dtype=np.float64)
            sqrt_s = np.sqrt(np.maximum(s_vec, 0.0))
            for hi in range(H):
                delta = delta @ A.T + rng.standard_normal((S, k)) @ LQ.T
                proj = delta @ W.T
                if label == "T1":
                    eta_eff = eta_eval[oi, hi][None, :] + proj
                    lo_m = eta_eff < -eta_clip
                    hi_m = eta_eff > eta_clip
                    eta_clip_low += int(np.sum(lo_m))
                    eta_clip_high += int(np.sum(hi_m))
                    lam = dt * np.exp(np.clip(eta_eff, -eta_clip, eta_clip))
                    max_lam_raw = max(max_lam_raw, float(np.max(lam)))
                    over_l = lam > max_clip
                    if np.any(over_l):
                        lam_clip_count += int(np.sum(over_l))
                        lam = np.minimum(lam, max_clip)
                    yh = rng.poisson(lam).astype(np.float64)
                elif label == "T5":
                    eta_eff = (eta_eval[oi, hi][None, :]
                               - 0.5 * (s_vec[None, :] - 1.0) * v_eval[oi, hi][None, :]
                               + sqrt_s[None, :] * proj)
                    lo_m = eta_eff < -eta_clip
                    hi_m = eta_eff > eta_clip
                    eta_clip_low += int(np.sum(lo_m))
                    eta_clip_high += int(np.sum(hi_m))
                    lam = dt * np.exp(np.clip(eta_eff, -eta_clip, eta_clip))
                    max_lam_raw = max(max_lam_raw, float(np.max(lam)))
                    over_l = lam > max_clip
                    if np.any(over_l):
                        lam_clip_count += int(np.sum(over_l))
                        lam = np.minimum(lam, max_clip)
                    yh = rng.poisson(lam).astype(np.float64)
                elif label in ("T3", "T4"):
                    a_use = model_arrays["a3"] if label == "T3" else model_arrays["a4"]
                    eta_sp = a_use[oi, hi][None, :] + proj
                    lam = dt * np.logaddexp(0.0, eta_sp)
                    max_lam_raw = max(max_lam_raw, float(np.max(lam)))
                    over_l = lam > max_clip
                    if np.any(over_l):
                        lam_clip_count += int(np.sum(over_l))
                        lam = np.minimum(lam, max_clip)
                    if label == "T3":
                        yh = rng.poisson(lam).astype(np.float64)
                    else:
                        r4_o = model_arrays["r4"][oi, hi][None, :]
                        yh, nbl, _ = _draw_nb_rng(
                            rng, lam, np.broadcast_to(r4_o, lam.shape), max_clip)
                        nb_latent_clip_count += int(nbl)
                else:
                    raise ValueError(f"unknown ablation model: {label}")
                max_count_raw = max(max_count_raw, float(np.max(yh)))
                over_c = yh > max_clip
                if np.any(over_c):
                    count_clip_count += int(np.sum(over_c))
                    yh = np.minimum(yh, max_clip)
                cum += yh
            if not np.all(np.isfinite(cum)):
                nonfinite_draws += 1
        n_success += 1
        cov_cond_sum += np.cov(cum, rowvar=False, ddof=0)
        for ti, c in enumerate(coex_thr):
            ind = (cum >= float(c)).astype(np.float64)
            mat = ind.T @ ind / float(S)
            co_pred_sum[ti] += float((mat.sum() - np.trace(mat)) / (m * (m - 1)))
        draws_e = cum[:S_energy]
        obs_vec = obs_vectors[oi]
        es_joint = float(
            np.linalg.norm(draws_e - obs_vec[None, :], axis=1).mean()
            - 0.5 * pdist(draws_e, metric="euclidean").mean())
        energy_sum += es_joint
        rng_ind = np.random.default_rng(R.stca_seed(
            seed_prefix, "joint_ind", animal, label, int(origin)))
        ind_draws = draws_e.copy()
        for j in range(m):
            ind_draws[:, j] = draws_e[rng_ind.permutation(S_energy), j]
        es_ind = float(
            np.linalg.norm(ind_draws - obs_vec[None, :], axis=1).mean()
            - 0.5 * pdist(ind_draws, metric="euclidean").mean())
        energy_ind_sum += es_ind
        vs_o = 0.0
        npairs = 0
        for i in range(m):
            for j in range(i + 1, m):
                d_obs = abs(float(obs_vec[i]) - float(obs_vec[j])) ** var_p
                d_dr = np.abs(cum[:, i] - cum[:, j]) ** var_p
                vs_o += (d_obs - float(np.mean(d_dr))) ** 2
                npairs += 1
        variogram_sum += vs_o / float(npairs)
    all_origins_ok = bool(n_success == len(origins) and not l0_failures)
    base["all_origins_ok"] = all_origins_ok
    base["n_origins_success"] = int(n_success)
    base["L0_cholesky"] = {
        "n_success": int(n_success),
        "failures": l0_failures,
        "max_reconstruction_abs": R.sf(l0_max_recon) if n_success else None,
        "min_diag": R.sf(l0_min_diag) if n_success else None,
    }
    if n_success < 1:
        base.update({"all_finite": False, "error": "no_successful_origins"})
        return base
    S_cond = cov_cond_sum / float(n_success)
    C_mu = np.cov(means_model_origin, rowvar=False, ddof=0) if len(origins) > 1 else np.zeros((m, m))
    S_pooled = S_cond + C_mu
    covm = R.covariance_metrics(S_pooled, emp_cov)
    eig_p = np.sort(np.asarray(covm["eig_pred"], dtype=np.float64))[::-1]
    eig_e = np.sort(np.asarray(covm["eig_emp"], dtype=np.float64))[::-1]
    spec_abs = np.abs(eig_p - eig_e)
    spectrum_rel = float(np.linalg.norm(eig_p - eig_e)
                         / max(float(np.linalg.norm(eig_e)), 1e-12))
    coexceed_pred = [float(x / float(n_success)) for x in co_pred_sum]
    coexceed_abs = [abs(p - e) for p, e in zip(coexceed_pred, emp_co_by_thr)]
    coexceed = {
        "thresholds": coex_thr,
        "n_probe_pairs_unordered": int(m * (m - 1) // 2),
        "n_probe_pairs_ordered_denominator": int(m * (m - 1)),
        "pred_mean_over_pairs_by_threshold": coexceed_pred,
        "emp_mean_over_pairs_by_threshold": [float(x) for x in emp_co_by_thr],
        "abs_diff_by_threshold": [float(x) for x in coexceed_abs],
        "pred_mean": float(np.mean(coexceed_pred)),
        "emp_mean": float(np.mean(emp_co_by_thr)),
        "abs_diff_mean": float(np.mean(coexceed_abs)),
    }
    joint = {
        **base,
        "energy_score": float(energy_sum / float(n_success)),
        "energy_score_ind": float(energy_ind_sum / float(n_success)),
        "variogram_score": float(variogram_sum / float(n_success)),
        "variogram_p": var_p,
        "coexceed": coexceed,
        "covariance": {
            "cov_rel_frob": covm["cov_rel_frob"],
            "corr_rel_frob": covm["corr_rel_frob"],
            "trace_ratio": covm["trace_ratio"],
            "trace_pred_pooled": covm["trace_pred"],
            "trace_emp": covm["trace_emp"],
            "spectrum_pred_desc": [float(x) for x in eig_p],
            "spectrum_emp_desc": [float(x) for x in eig_e],
            "spectrum_max_abs_err": float(np.max(spec_abs)),
            "spectrum_rel_frob": spectrum_rel,
            "s_cond_trace": float(np.trace(S_cond)),
            "c_mu_trace": float(np.trace(C_mu)),
            "s_pooled_trace": float(np.trace(S_pooled)),
            "s_cond_min_eig": float(np.min(np.linalg.eigvalsh(R.symmetric(S_cond)))),
            "s_pooled_min_eig": float(np.min(np.linalg.eigvalsh(R.symmetric(S_pooled)))),
            "emp_min_eig": float(np.min(np.linalg.eigvalsh(R.symmetric(emp_cov)))),
            "corr_pred_ok": bool(covm["corr_pred_ok"]),
            "corr_emp_ok": bool(covm["corr_emp_ok"]),
            "all_finite": bool(R.all_finite([covm["cov_rel_frob"],
                                             covm["corr_rel_frob"],
                                             covm["trace_ratio"],
                                             eig_p, eig_e, spec_abs,
                                             S_cond, C_mu, S_pooled, emp_cov])),
        },
        "clip_counts": {
            "eta_clip_low": int(eta_clip_low),
            "eta_clip_high": int(eta_clip_high),
            "eta_clip_total": int(eta_clip_low + eta_clip_high),
            "lam_clip_count": int(lam_clip_count),
            "nb_latent_clip_count": int(nb_latent_clip_count),
            "count_clip_count": int(count_clip_count),
            "max_lam_raw": R.sf(max_lam_raw),
            "max_count_raw": R.sf(max_count_raw),
            "max_clip": max_clip,
            "eta_clip": eta_clip,
        },
        "nonfinite_draws_origins": int(nonfinite_draws),
        "all_finite": bool(
            n_success == len(origins)
            and not l0_failures
            and nonfinite_draws == 0
            and all(math.isfinite(x) for x in
                    [energy_sum, energy_ind_sum, variogram_sum,
                     coexceed["pred_mean"], coexceed["emp_mean"],
                     coexceed_abs and max(coexceed_abs) or 0.0])
            and bool(covm["corr_pred_ok"]) and bool(covm["corr_emp_ok"])
            and R.all_finite([covm["cov_rel_frob"], covm["corr_rel_frob"],
                              eig_p, eig_e, S_pooled, emp_cov])),
    }
    return joint


def _free_stationary_setup(rec, common, abl, order, tol, max_iter):
    dt = float(common["dt"])
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    a = np.asarray(rec["plugin_a"], dtype=np.float64)
    Pinf_raw = R.symmetric(R.solve_discrete_lyapunov(A, Q))
    v_stat = np.maximum(np.sum((W @ Pinf_raw) * W, axis=1), 0.0)
    mu_stat = dt * np.exp(np.clip(a + 0.5 * v_stat, -745.0, 700.0))
    a3_stat, a3_info = _solve_softplus_intercepts(
        mu_stat, v_stat, dt, order, tol, max_iter)
    a4_stat, a4_info = _solve_softplus_intercepts(
        mu_stat, v_stat, dt, order, tol, max_iter)
    mom_stat = _softplus_moments(a3_stat, v_stat, dt, order)
    mom_stat4 = _softplus_moments(a4_stat, v_stat, dt, order)
    r4_stat, pred_var4_stat, extra_stat, r4_stat_info = _r4_solution(
        mu_stat, v_stat, mom_stat4["mean_lam"], mom_stat4["second_lam"],
        mom_stat4["var_lam"], abl["r4_bounds"])
    var_target_stat = mu_stat + mu_stat * mu_stat * np.maximum(np.expm1(v_stat), 0.0)
    r2_stat = np.where(v_stat > 0.0,
                       1.0 / np.maximum(np.expm1(v_stat), 1e-300), np.inf)
    return {
        "Pinf": Pinf_raw,
        "v_stat": v_stat,
        "mu_stat": mu_stat,
        "a3_stat": a3_stat,
        "a4_stat": a4_stat,
        "a3_info": a3_info,
        "a4_info": a4_info,
        "r4_stat": r4_stat,
        "r4_stat_info": r4_stat_info,
        "linear_r2_stat": r2_stat,
        "var_target_stat": var_target_stat,
        "mom_stat": mom_stat,
        "mom_stat4": mom_stat4,
        "a4_minus_a3_max_abs": float(np.max(np.abs(a3_stat - a4_stat))),
        "mean_match_max_abs_err": float(np.max(np.abs(mom_stat["mean_lam"] - mu_stat))),
        "mean_match_max_rel_err": float(np.max(
            np.abs(mom_stat["mean_lam"] - mu_stat) / np.maximum(mu_stat, 1e-300))),
        "all_finite": bool(R.all_finite([Pinf_raw, v_stat, mu_stat, a3_stat,
                                         a4_stat, r4_stat, pred_var4_stat,
                                         extra_stat, r2_stat, var_target_stat])),
    }


def _simulate_free_ablation(animal, label, rec, common, abl, free_setup,
                            protocol):
    dt = float(common["dt"])
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    a = np.asarray(rec["plugin_a"], dtype=np.float64)
    s_vec = np.asarray(rec["s_vec"], dtype=np.float64) if "s_vec" in rec else None
    if s_vec is None:
        raise ValueError("rec missing s_vec")
    draws = int(abl["free_draws"])
    steps = int(abl["free_steps"])
    seed_prefix = str(abl["free_seed_prefix"])
    max_clip = float(abl["max_count_clip"])
    free_steps_protocol = int(abl["free_steps"])
    emp = np.asarray(rec["hist_full"], dtype=np.float64)[
        int(common["fit_bins"]):, list(B.PROBES)]
    if emp.shape != (free_steps_protocol, len(B.PROBES)):
        return {
            "model": label,
            "all_finite": False,
            "error": f"empirical free window shape {emp.shape} != ({free_steps_protocol}, {len(B.PROBES)})",
        }
    mu_stat = free_setup["mu_stat"]
    v_stat = free_setup["v_stat"]
    if label == "T0":
        gen, info = R.simulate_free_counts_generic(
            A, Q, W, a, animal, f"{label}_free", link="softplus",
            family="poisson", r_vec=None, draws=draws, steps=steps,
            seed_prefix=seed_prefix, counts_mode="independent",
            fixed_mean=mu_stat, max_clip=max_clip)
    elif label == "T2":
        gen, info = R.simulate_free_counts_generic(
            A, Q, W, a, animal, f"{label}_free", link="softplus",
            family="nb", r_vec=free_setup["linear_r2_stat"], draws=draws,
            steps=steps, seed_prefix=seed_prefix, counts_mode="independent",
            fixed_mean=mu_stat, max_clip=max_clip)
    elif label == "T1":
        gen, info = R.simulate_free_counts_generic(
            A, Q, W, a, animal, f"{label}_free", link="exp",
            family="poisson", r_vec=None, draws=draws, steps=steps,
            seed_prefix=seed_prefix, counts_mode="trajectory",
            max_clip=max_clip)
    elif label == "T3":
        gen, info = R.simulate_free_counts_generic(
            A, Q, W, free_setup["a3_stat"], animal, f"{label}_free",
            link="softplus", family="poisson", r_vec=None, draws=draws,
            steps=steps, seed_prefix=seed_prefix, counts_mode="trajectory",
            max_clip=max_clip)
    elif label == "T4":
        gen, info = R.simulate_free_counts_generic(
            A, Q, W, free_setup["a4_stat"], animal, f"{label}_free",
            link="softplus", family="nb", r_vec=free_setup["r4_stat"],
            draws=draws, steps=steps, seed_prefix=seed_prefix,
            counts_mode="trajectory", max_clip=max_clip)
    elif label == "T5":
        s = s_vec
        sqrt_s = np.sqrt(np.maximum(s, 0.0))
        Cm5 = sqrt_s[:, None] * W
        b5 = a - 0.5 * (s - 1.0) * v_stat
        gen, info = R.simulate_free_counts_generic(
            A, Q, Cm5, b5, animal, f"{label}_free", link="exp",
            family="poisson", r_vec=None, draws=draws, steps=steps,
            seed_prefix=seed_prefix, counts_mode="trajectory",
            max_clip=max_clip)
    else:
        raise ValueError(f"unknown ablation model: {label}")
    if gen is None:
        return {
            "model": label,
            "helper_info": _json_safe(info),
            "all_finite": False,
            "error": "free_generation_none",
        }
    metrics = R.free_generation_metrics(
        gen, emp, dt=dt, psd_floor=float(abl["psd_floor"]))
    station = {
        "definition": (
            "Pinf=solve_discrete_lyapunov(A,Q_calc); v_stat=diag(plugin_W Pinf plugin_W^T); "
            "mu_stat=DT*exp(plugin_a+0.5*v_stat); T3/T4 stationary intercepts solve "
            "GH matching E[DT*softplus(a+sqrt(v_stat)Z)]=mu_stat; T5 uses "
            "v5=s_vec*v_stat, b5=plugin_a-0.5*(s_vec-1)*v_stat, Cm5=sqrt(s_vec)*plugin_W"
        ),
        "v_stat_min": float(np.min(v_stat)),
        "v_stat_max": float(np.max(v_stat)),
        "mu_stat_min": float(np.min(mu_stat)),
        "mu_stat_max": float(np.max(mu_stat)),
        "a3_stat": [float(x) for x in free_setup["a3_stat"]],
        "a4_stat": [float(x) for x in free_setup["a4_stat"]],
        "a4_minus_a3_max_abs": free_setup["a4_minus_a3_max_abs"],
        "a3_matching": _json_safe(free_setup["a3_info"]),
        "a4_matching": _json_safe(free_setup["a4_info"]),
        "mean_match_max_abs_err": free_setup["mean_match_max_abs_err"],
        "mean_match_max_rel_err": free_setup["mean_match_max_rel_err"],
        "r4": free_setup["r4_stat_info"],
        "linear_r2_min": R.sf(np.min(free_setup["linear_r2_stat"])),
        "linear_r2_max": R.sf(np.max(free_setup["linear_r2_stat"])),
        "poisson_limit_r2_count": int(np.sum(~np.isfinite(free_setup["linear_r2_stat"]))),
    }
    return {
        "model": label,
        "draws": draws,
        "steps": steps,
        "empirical_window": {
            "shape": list(emp.shape),
            "source": f"rec['hist_full'][{int(common['fit_bins'])}:, PROBES]",
            "mean_by_probe": [float(x) for x in np.mean(emp, axis=0)],
            "fano_by_probe": [float(x) for x in
                              np.divide(np.var(emp, axis=0, ddof=0),
                                        np.maximum(np.mean(emp, axis=0), 1e-300))],
        },
        "helper_info": _json_safe(info),
        "stationary": _json_safe(station),
        "metrics": _json_safe(metrics),
        "all_finite": bool(info.get("ok", False) and info.get("all_finite", False)
                           and metrics.get("all_finite", False)),
    }


def _model_definition(label):
    return {
        "T0": "Poisson(mu), independent probes and horizons; mean=mu",
        "T1": "Poisson-lognormal S2 shared latent trajectory: log lam=logDT+eta+proj, "
              "lm=logDT+eta, v=v_base, proj=delta@P.W.T; marginal mean=mu, variance=var_target",
        "T2": "mean/variance-matched NB: mean=mu, r=1/expm1(v), Poisson limit at v=0, "
              "independent probes",
        "T3": "Softplus-Poisson shared latent proj: lam=DT*softplus(a3+proj), "
              "a3 solves E[DT*softplus(a3+sqrt(v)Z)]=mu by GH bisection",
        "T4": "Softplus-NB shared latent proj: a4 matches mean via same GH bisection; "
              "r4 matches T1 total variance mu+mu^2*expm1(v); clamp to r4_bounds or Poisson limit",
        "T5": "training-calibrated S3 scaling: v5=s*v, lm5=logDT+eta-0.5*(s-1)*v, "
              "shared proj scaled by sqrt(s), Poisson; s=0 degenerates to Poisson(mu)",
    }[label]


def run_p0_ablation(protocol, quick=False):
    t0 = time.time()
    common = protocol["common"]
    abl = protocol["ablation"]
    animals = list(common["animals"])
    if quick:
        animals = animals[:1]
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    dt = float(common["dt"])
    logdt = math.log(dt)
    H = int(common["horizon"])
    models = [str(x) for x in abl["models"]]
    if models != ["T0", "T1", "T2", "T3", "T4", "T5"]:
        raise ValueError(f"unexpected ablation models: {models}")
    tail_thresholds = [int(x) for x in abl["tail_thresholds"]]
    gh_match_order = int(abl["gh_matching_order"])
    match_tol = float(abl["matching_bisection_tol"])
    match_max_iter = int(abl["matching_max_iter"])
    gh_order = int(common["moment_orders"][-1]) if "moment_orders" in common else 512
    gh_order = max(int(common["gh_orders"][-1]), 512)
    # marginal exact/analytic evaluations use 512 as in P0-T/P0-M references
    gh_nll_order = 512
    joint_draws = int(abl["joint_draws"])
    energy_draws = int(abl["energy_draws"])
    r4_bounds = [float(x) for x in abl["r4_bounds"]]
    seed_prefix = str(abl["free_seed_prefix"])
    out = {
        "section": "P0-A",
        "schema": "magi_hg.stca_v1.p0a.v1",
        "definition": (
            "Same-mean tail ablation T0-T5 on baseline S2 grid; base target "
            "mu=exp(logDT+eta+0.5*v), var_target=mu+mu^2*max(expm1(v),0); "
            "T5 uses frozen training s_vec; no single-NLL model selection"
        ),
        "config": {
            "animals": animals,
            "models": models,
            "base_arm": str(abl["base_arm"]),
            "joint_draws": joint_draws,
            "energy_draws": energy_draws,
            "free_draws": int(abl["free_draws"]),
            "free_steps": int(abl["free_steps"]),
            "free_seed_prefix": seed_prefix,
            "gh_matching_order": gh_match_order,
            "gh_nll_order": gh_nll_order,
            "matching_bisection_tol": match_tol,
            "matching_max_iter": match_max_iter,
            "r4_bounds": r4_bounds,
            "tail_thresholds": tail_thresholds,
            "variogram_p": float(abl["variogram_p"]),
            "max_count_clip": float(abl["max_count_clip"]),
            "psd_floor": float(abl["psd_floor"]),
            "quick": bool(quick),
        },
        "animals": {},
        "gate_checks": {},
        "gate": "STCA-ABLATION",
        "gate_requirement": protocol["gates"]["STCA-ABLATION"],
    }
    naive_gate_fail = []
    for animal in animals:
        ta = time.time()
        old, old_path, rec, data, eta_eval, v_eval, obs, s_vec, grids = M._load_arm_grid(
            animal, ["S2"], dt)
        g = grids["S2"]
        lm = np.asarray(g["lm"], dtype=np.float64)
        v = np.asarray(g["v"], dtype=np.float64)
        mu = np.asarray(g["mu"], dtype=np.float64)
        var_target = np.asarray(g["var"], dtype=np.float64)
        obs = np.asarray(obs, dtype=np.float64)
        eta_base = np.asarray(eta_eval, dtype=np.float64)
        # T3 and T4 intercepts both solve the same mean equation; solve separately
        a3, a3_info = _solve_softplus_intercepts(
            mu, v, dt, gh_match_order, match_tol, match_max_iter)
        a4, a4_info = _solve_softplus_intercepts(
            mu, v, dt, gh_match_order, match_tol, match_max_iter)
        mom3 = _softplus_moments(a3, v, dt, gh_match_order)
        mom4 = _softplus_moments(a4, v, dt, gh_match_order)
        r4, pred_var4, extra_target, r4_info = _r4_solution(
            mu, v, mom4["mean_lam"], mom4["second_lam"], mom4["var_lam"],
            r4_bounds)
        r2 = np.where(v > 0.0,
                      1.0 / np.maximum(np.expm1(v), 1e-300), np.inf)
        r2_poisson_limit_count = int(np.sum((~np.isfinite(r2)) | (r2 > 1e7)))
        r2_finite = np.isfinite(r2) & (r2 <= 1e7)
        # T5
        s_b = np.asarray(s_vec, dtype=np.float64)[None, None, :]
        v5 = s_b * v
        lm5 = lm - 0.5 * (s_b - 1.0) * v
        mu5, var5 = R.analytic_moments(lm5, v5)
        model_arrays = {
            "T0": {"mean_model": mu, "var_model": mu},
            "T1": {"mean_model": mu, "var_model": var_target},
            "T2": {"mean_model": mu, "var_model": var_target},
            "T3": {"mean_model": mom3["mean_lam"],
                   "var_model": mom3["mean_lam"] + mom3["var_lam"]},
            "T4": {"mean_model": mom4["mean_lam"], "var_model": pred_var4},
            "T5": {"mean_model": mu5, "var_model": var5},
            "a3": a3, "a4": a4, "r4": r4, "r2": r2,
        }
        animal_rec = {
            "animal": animal,
            "old_p0b_cell_path": old_path,
            "grid_shape": list(obs.shape),
            "n_origins": len(origins),
            "n_probes": len(probes),
            "horizon": H,
            "s_vec": [float(x) for x in s_vec],
            "baseline_target": {
                "formula": "mu=exp(clip(logDT+eta+0.5*v,-745,700)); var_target=mu+mu^2*max(expm1(v),0)",
                "mu_min": float(np.min(mu)),
                "mu_max": float(np.max(mu)),
                "v_min": float(np.min(v)),
                "v_max": float(np.max(v)),
                "var_target_max": float(np.max(var_target)),
                "target_sum_mu": float(np.sum(mu)),
                "target_sum_var": float(np.sum(var_target)),
                "all_finite": bool(R.all_finite([mu, v, var_target, obs])),
            },
            "shared_matching": {
                "T3_a3": _json_safe(a3_info),
                "T4_a4": _json_safe(a4_info),
                "a4_minus_a3_max_abs": float(np.max(np.abs(a4 - a3))),
                "T3_moments": {
                    "mean_lam_max_abs_err": float(np.max(np.abs(mom3["mean_lam"] - mu))),
                    "mean_lam_max_rel_err": float(np.max(
                        np.abs(mom3["mean_lam"] - mu) / np.maximum(mu, 1e-300))),
                    "var_lam_max": float(np.max(mom3["var_lam"])),
                    "negative_raw_var_count": int(mom3["negative_raw_var_count"]),
                    "pred_var_vs_target_mean_abs_err": float(
                        np.mean(np.abs(model_arrays["T3"]["var_model"] - var_target))),
                },
                "T4_moments": {
                    "mean_lam_max_abs_err": float(np.max(np.abs(mom4["mean_lam"] - mu))),
                    "mean_lam_max_rel_err": float(np.max(
                        np.abs(mom4["mean_lam"] - mu) / np.maximum(mu, 1e-300))),
                    "negative_raw_var_count": int(mom4["negative_raw_var_count"]),
                },
                "T4_r4": _json_safe(r4_info),
                "T2_r": {
                    "definition": "r2=1/expm1(v); v<=0 -> Poisson limit (inf)",
                    "finite_min": R.sf(np.min(r2[r2_finite])) if np.any(r2_finite) else None,
                    "finite_max": R.sf(np.max(r2[r2_finite])) if np.any(r2_finite) else None,
                    "poisson_limit_count": int(r2_poisson_limit_count),
                    "total_cells": int(r2.size),
                },
                "T5_scaling": {
                    "s_vec": [float(x) for x in s_vec],
                    "s_min": float(np.min(s_vec)),
                    "s_max": float(np.max(s_vec)),
                    "v5_max": float(np.max(v5)),
                    "mean_vs_target_max_abs_err": float(np.max(np.abs(mu5 - mu))),
                    "mean_vs_target_max_rel_err": float(np.max(
                        np.abs(mu5 - mu) / np.maximum(mu, 1e-300))),
                    "s_zero_probe_count": int(np.sum(s_vec <= 0.0)),
                },
                "all_finite": bool(R.all_finite(
                    [a3, a4, r4, pred_var4, mom3["mean_lam"], mom3["var_lam"],
                     mom4["mean_lam"], mom4["var_lam"], r2_finite, mu5, var5])
                    and a3_info["converged_all"] and a4_info["converged_all"]),
            },
            "models": {},
        }
        for label in models:
            tm = time.time()
            mean_model = np.asarray(model_arrays[label]["mean_model"], dtype=np.float64)
            var_model = np.asarray(model_arrays[label]["var_model"], dtype=np.float64)
            # marginal NLL and tail probabilities
            if label == "T0":
                logpmf = _poisson_logpmf_array(obs, mu)
                tails = [_poisson_tail_array(k, mu) for k in tail_thresholds]
            elif label == "T1":
                logpmf = np.asarray(
                    R.gh_logpmf(lm, v, obs, order=gh_nll_order)).reshape(obs.shape)
                tails = [np.asarray(R.gh_tail_array(
                    lm, v, np.full(lm.shape, float(k)),
                    order=gh_nll_order)).reshape(obs.shape)
                    for k in tail_thresholds]
            elif label == "T2":
                logpmf = _nb_logpmf_array(obs, mu, r2)
                tails = [_nb_tail_array(k, mu, r2) for k in tail_thresholds]
            elif label == "T3":
                logpmf = _softplus_mix_logpmf(
                    a3, v, obs, None, dt, gh_nll_order, "poisson")
                tails = _softplus_mix_tail(
                    a3, v, None, tail_thresholds, dt, gh_nll_order, "poisson")
            elif label == "T4":
                logpmf = _softplus_mix_logpmf(
                    a4, v, obs, r4, dt, gh_nll_order, "nb")
                tails = _softplus_mix_tail(
                    a4, v, r4, tail_thresholds, dt, gh_nll_order, "nb")
            elif label == "T5":
                logpmf = np.asarray(
                    R.gh_logpmf(lm5, v5, obs, order=gh_nll_order)).reshape(obs.shape)
                tails = [np.asarray(R.gh_tail_array(
                    lm5, v5, np.full(lm5.shape, float(k)),
                    order=gh_nll_order)).reshape(obs.shape)
                    for k in tail_thresholds]
            else:
                raise ValueError(label)
            nll = _nll_summary(logpmf)
            tail = _tail_summary(tails, obs, tail_thresholds)
            resid = _residual_moment_summary(obs, mean_model, var_model)
            joint = _simulate_joint_ablation(
                animal, label, rec, data, g, model_arrays, obs, protocol,
                gh_nll_order, joint_draws, energy_draws)
            # free generation needs animal-level stationary setup; computed once below
            model_rec = {
                "model": label,
                "definition": _model_definition(label),
                "marginal_nll": _json_safe(nll),
                "marginal_tail": _json_safe(tail),
                "residual_moments": _json_safe(resid),
                "joint": _json_safe(joint),
                "matching": _json_safe({
                    "target_mean": "mu=exp(clip(logDT+eta+0.5*v,-745,700))",
                    "target_variance": "mu+mu^2*max(expm1(v),0)",
                    "mean_max_abs_err": float(np.max(np.abs(mean_model - mu))),
                    "mean_max_rel_err": float(np.max(
                        np.abs(mean_model - mu) / np.maximum(mu, 1e-300))),
                    "mean_abs_err_mean": float(np.mean(np.abs(mean_model - mu))),
                    "variance_max_abs_err_vs_S2_target": float(
                        np.max(np.abs(var_model - var_target))),
                    "variance_max_rel_err_vs_S2_target": float(np.max(
                        np.abs(var_model - var_target) / np.maximum(var_target, 1e-300))),
                    "variance_abs_err_mean_vs_S2_target": float(
                        np.mean(np.abs(var_model - var_target))),
                    "T2_r_poisson_limit_count": int(r2_poisson_limit_count) if label == "T2" else None,
                    "T4_r4": _json_safe(r4_info) if label == "T4" else None,
                    "T3_a3_matching": _json_safe(a3_info) if label == "T3" else None,
                    "T4_a4_matching": _json_safe(a4_info) if label == "T4" else None,
                    "T5_s_zero_probe_count": int(np.sum(s_vec <= 0.0)) if label == "T5" else None,
                    "all_finite": bool(R.all_finite(
                        [mean_model, var_model, nll["overall"], nll["h4"],
                         nll["h8"], tail["pred_tail_mean_by_threshold"],
                         tail["emp_tail_mean_by_threshold"],
                         resid["overall"]["mean"], resid["overall"]["var"],
                         resid["overall"]["skew"], resid["overall"]["fourth_moment"]])),
                }),
                "all_finite": bool(nll["all_finite"] and tail["all_finite"]
                                   and resid["all_finite"]
                                   and bool(joint.get("all_finite", False))),
                "seconds": 0.0,
            }
            animal_rec["models"][label] = model_rec
            # store free generation later (needs stationary setup computed once)
            model_rec["_timing_start"] = None
            model_rec["_free_pending"] = True
            model_rec["_seconds_local"] = time.time() - tm
        # free generation for all models once per animal
        tfree = time.time()
        free_setup = _free_stationary_setup(
            {**rec, "s_vec": s_vec}, common, abl, gh_match_order,
            match_tol, match_max_iter)
        animal_rec["free_stationary_setup"] = _json_safe({
            "v_stat_min": float(np.min(free_setup["v_stat"])),
            "v_stat_max": float(np.max(free_setup["v_stat"])),
            "mu_stat_min": float(np.min(free_setup["mu_stat"])),
            "mu_stat_max": float(np.max(free_setup["mu_stat"])),
            "a3_stat": [float(x) for x in free_setup["a3_stat"]],
            "a4_stat": [float(x) for x in free_setup["a4_stat"]],
            "a4_minus_a3_max_abs": free_setup["a4_minus_a3_max_abs"],
            "a3_matching": free_setup["a3_info"],
            "a4_matching": free_setup["a4_info"],
            "r4_stat": free_setup["r4_stat_info"],
            "linear_r2_min": R.sf(np.min(free_setup["linear_r2_stat"])),
            "linear_r2_max": R.sf(np.max(free_setup["linear_r2_stat"])),
            "mean_match_max_abs_err": free_setup["mean_match_max_abs_err"],
            "mean_match_max_rel_err": free_setup["mean_match_max_rel_err"],
            "all_finite": free_setup["all_finite"],
            "definition": (
                "Pinf=solve_discrete_lyapunov(A,Q_calc); "
                "v_stat=diag(plugin_W Pinf plugin_W^T); "
                "mu_stat=DT*exp(plugin_a+0.5*v_stat); T3/T4 stationary GH matching; "
                "T5 stationary s_vec scaling"
            ),
        })
        for label in models:
            free = _simulate_free_ablation(
                animal, label, {**rec, "s_vec": s_vec}, common, abl,
                free_setup, protocol)
            model_rec = animal_rec["models"][label]
            model_rec["free_generation"] = _json_safe(free)
            model_rec["all_finite"] = bool(
                model_rec["all_finite"] and bool(free.get("all_finite", False)))
            model_rec["matching"]["all_finite"] = bool(
                model_rec["matching"]["all_finite"]
                and bool(free.get("all_finite", False)))
            model_rec["seconds"] = float(model_rec["_seconds_local"]
                                         + (time.time() - tfree) / max(len(models), 1))
            del model_rec["_timing_start"]
            del model_rec["_free_pending"]
            del model_rec["_seconds_local"]
        animal_rec["free_generation_seconds"] = float(time.time() - tfree)
        animal_rec["seconds"] = float(time.time() - ta)
        animal_rec["all_finite"] = bool(
            animal_rec["baseline_target"]["all_finite"]
            and animal_rec["shared_matching"]["all_finite"]
            and all(bool(animal_rec["models"][m]["all_finite"]) for m in models))
        out["animals"][animal] = animal_rec
    # gate checks
    expected_animals = animals
    all_present = all(a in out["animals"] for a in expected_animals)
    models_complete = all(
        all(m in out["animals"][a]["models"] for m in models)
        for a in expected_animals) if all_present else False
    matching_recorded = False
    clamps_recorded = False
    all_metrics_finite = False
    if all_present and models_complete:
        matching_recorded = all(
            "matching" in out["animals"][a]["models"][m]
            and out["animals"][a]["models"][m]["matching"].get("mean_max_abs_err") is not None
            and out["animals"][a]["models"][m]["matching"].get("variance_max_abs_err_vs_S2_target") is not None
            and "free_generation" in out["animals"][a]["models"][m]
            and out["animals"][a]["models"][m]["free_generation"].get("stationary") is not None
            for a in expected_animals for m in models)
        clamps_recorded = all(
            out["animals"][a]["shared_matching"]["T4_r4"].get("clamp_total_count") is not None
            and out["animals"][a]["shared_matching"]["T2_r"].get("poisson_limit_count") is not None
            and out["animals"][a]["models"]["T3"]["matching"]["T3_a3_matching"].get("max_abs_residual") is not None
            and out["animals"][a]["models"]["T4"]["matching"]["T4_a4_matching"].get("max_abs_residual") is not None
            for a in expected_animals) if (all_present and models_complete) else False
        all_metrics_finite = all(
            bool(out["animals"][a]["models"][m]["all_finite"])
            and bool(out["animals"][a]["models"][m]["joint"].get("all_finite", False))
            and bool(out["animals"][a]["models"][m]["free_generation"].get("all_finite", False))
            for a in expected_animals for m in models) if (all_present and models_complete) else False
    out["gate_checks"] = {
        "all_animals_present": bool(all_present),
        "models_complete": bool(models_complete),
        "matching_errors_and_clamps_recorded": bool(matching_recorded and clamps_recorded),
        "all_metrics_finite": bool(all_metrics_finite),
        "matching_recorded": bool(matching_recorded),
        "clamps_recorded": bool(clamps_recorded),
    }
    out["gate_pass"] = bool(all_present and models_complete
                            and matching_recorded and clamps_recorded
                            and all_metrics_finite)
    out["all_finite"] = bool(
        out["gate_checks"]["all_animals_present"]
        and all(bool(out["animals"][a].get("all_finite", False)) for a in expected_animals)
        and R.all_finite([out["gate_checks"]]))
    out["seconds"] = float(time.time() - t0)
    return out

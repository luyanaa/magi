#!/usr/bin/env python3
"""ETGI v1 stage C: emission candidates, profile likelihood, consistency, J3, and C2.

Independent profile/consistency implementation.  No legacy AMEI/P0 metric or
fitting function is used as a correctness oracle.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.special import gammainc, gammaln, logsumexp

from experiments.magi_hg_round import etgi_v1_b_clamp as B
from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import nrc_bridge_common as N
from experiments.magi_hg_round import stca_v1_p0 as P0

SCHEMA = "magi_hg.etgi_v1.c_emission.v1"
CELL_SCHEMA = "magi_hg.etgi_v1.c2_cell.v1"
C2_CELLS_DIR = Path("results/magi_hg/etgi_v1_c2_cells")
SF = math.sqrt(2.0 * math.pi)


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


def _as_params_native(p):
    out = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            out[k] = _native(v)
        elif isinstance(v, (np.floating, float, np.integer, int, np.bool_, bool)):
            out[k] = _native(v)
        else:
            out[k] = _native(v)
    return out


def _lam_loglam(x, link, gain, tau):
    """Stable lambda=g(x)*DT and log(lambda) without clipping finite values."""
    with np.errstate(all="ignore"):
        if link == "exp":
            g = np.exp(x)
            logg = x
        elif link == "softplus":
            g = np.logaddexp(0.0, x)
            logg = np.log(g)
        elif link == "gain_softplus":
            sp = np.logaddexp(0.0, x)
            g = float(gain) * sp
            logg = math.log(float(gain)) + np.log(sp)
        elif link == "exp_linear":
            tt = float(tau)
            et = math.exp(tt)
            hi = np.maximum(1.0 + x - tt, 1e-150)
            low = x <= tt
            g = np.where(low, np.exp(np.minimum(x, tt)), et * hi)
            logg = np.where(low, np.minimum(x, tt), tt + np.log(hi))
        else:
            raise ValueError(f"unknown link {link}")
        lam = C.DT * g
        lam_safe = np.maximum(lam, 1e-300)
        loglam_safe = np.log(lam_safe)
    return lam, lam_safe, loglam_safe, logg


def _pmf_node_const(y, family, r):
    y = np.asarray(y, dtype=np.float64)
    if family == "poisson":
        const = -gammaln(y + 1.0)
        if r is not None:
            raise ValueError("Poisson profile does not take r")
        return const, None
    if r is None or not np.isfinite(r) or r <= 0:
        raise ValueError("NB profile requires positive finite r")
    r = float(r)
    const = gammaln(y + r) - gammaln(r) - gammaln(y + 1.0) + r * math.log(r)
    return const, r


def _mixture_nll(delta, x0, y, lw, link, gain, tau, family, const, r):
    with np.errstate(all="ignore"):
        x = float(delta) + x0
        lam, lam_safe, loglam_safe, _ = _lam_loglam(x, link, gain, tau)
        if family == "poisson":
            lp = y[:, None] * loglam_safe - lam_safe + const[:, None]
        else:
            lp = (const[:, None] + y[:, None] * loglam_safe
                  - (r + y[:, None]) * np.log(r + lam_safe))
        lse = logsumexp(lp + lw[None, :], axis=1)
        nll = -float(np.mean(lse))
        ok = (bool(np.all(np.isfinite(lam)))
              and bool(np.all(np.isfinite(lp)))
              and bool(np.all(np.isfinite(lse)))
              and np.isfinite(nll))
    return nll, ok


def _golden_profile(eta, v, y, link, gain, tau, family, r, order, bounds, tol, maxiter):
    z, w, lw = C.gh_nodes(int(order))
    sqrtv = np.sqrt(np.maximum(np.asarray(v, dtype=np.float64), 0.0))
    x0 = np.asarray(eta, dtype=np.float64)[:, None] + sqrtv[:, None] * z[None, :]
    yy = np.asarray(y, dtype=np.float64)
    const, rr = _pmf_node_const(yy, family, r)
    checks = {"probes": 0, "probe_nonfinite": 0}

    def func(delta):
        val, ok = _mixture_nll(delta, x0, yy, lw, link, gain, tau, family, const, rr)
        checks["probes"] += 1
        if not ok:
            checks["probe_nonfinite"] += 1
        return (val if ok else float("inf")), ok

    a, b = float(bounds[0]), float(bounds[1])
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - golden * (b - a)
    d = a + golden * (b - a)
    fc, okc = func(c)
    fd, okd = func(d)
    nit = 0
    while (b - a) > tol and nit < int(maxiter):
        nit += 1
        if fc <= fd:
            b = d
            d = c
            fd, okd = fc, okc
            c = b - golden * (b - a)
            fc, okc = func(c)
        else:
            a = c
            c = d
            fc, okc = fd, okd
            d = a + golden * (b - a)
            fd, okd = func(d)
    delta = 0.5 * (a + b)
    fend, okend = func(delta)
    ok = (checks["probe_nonfinite"] == 0) and (not math.isinf(fend)) and np.isfinite(fend)
    # Recompute at evaluation order is handled by caller.
    return {
        "delta": float(delta), "nll_fit": path_float(fend), "iterations": int(nit),
        "bracket": [float(a), float(b)], "ok": bool(ok),
        "probe_nonfinite": int(checks["probe_nonfinite"]),
        "n_probes": int(checks["probes"]), "gh_order": int(order),
    }


def path_float(x):
    return float(x) if np.isfinite(x) else None


def _eval_profile_nll(delta, eta, v, y, link, gain, tau, family, r, order):
    z, w, lw = C.gh_nodes(int(order))
    sqrtv = np.sqrt(np.maximum(np.asarray(v, dtype=np.float64), 0.0))
    x0 = np.asarray(eta, dtype=np.float64)[:, None] + sqrtv[:, None] * z[None, :]
    yy = np.asarray(y, dtype=np.float64)
    const, rr = _pmf_node_const(yy, family, r)
    val, ok = _mixture_nll(delta, x0, yy, lw, link, gain, tau, family, const, rr)
    return path_float(val), bool(ok)


def _ref_phi(z):
    return np.exp(-0.5 * z * z) / SF


def _link_scalar(z, eta, v, link, gain, tau):
    x = eta + math.sqrt(max(float(v), 0.0)) * z
    if link == "exp":
        return C.DT * math.exp(min(x, 700.0)) if x < 700.0 else float("inf")
    if link == "softplus":
        return C.DT * (max(x, 0.0) + math.log1p(math.exp(-abs(x))))
    if link == "gain_softplus":
        return C.DT * float(gain) * (max(x, 0.0) + math.log1p(math.exp(-abs(x))))
    if link == "exp_linear":
        tt = float(tau)
        if x <= tt:
            return C.DT * math.exp(min(x, tt))
        return C.DT * math.exp(tt) * max(1.0 + x - tt, 1e-150)
    raise ValueError(link)


def _quad_lam_moment(eta, v, delta, link, gain, tau, power):
    def f(z):
        lam = _link_scalar(z, eta + float(delta), v, link, gain, tau)
        return _ref_phi(z) * (lam ** power)

    lo, hi = -C.C_CONSISTENCY_ZBOUND, C.C_CONSISTENCY_ZBOUND
    breaks = [lo] + _kink_break(eta, v, delta, link, tau) + [hi]
    total = 0.0
    err_total = 0.0
    for i in range(len(breaks) - 1):
        a, b = breaks[i], breaks[i + 1]
        if b <= a:
            continue
        val, err = quad(f, a, b, epsabs=1e-11, epsrel=1e-11, limit=200)
        total += float(val)
        err_total += float(err)
    return float(total), float(err_total)


def _kink_break(eta, v, delta, link, tau):
    if link != "exp_linear":
        return []
    sv = math.sqrt(max(float(v), 0.0))
    if sv <= 0.0:
        return []
    zk = (float(tau) - float(delta) - float(eta)) / sv
    if -C.C_CONSISTENCY_ZBOUND < zk < C.C_CONSISTENCY_ZBOUND:
        return [zk]
    return []


def _dblquad_ref(a1, v1, a2, v2, delta, link, gain, tau):
    lo, hi = -C.C_CONSISTENCY_ZBOUND, C.C_CONSISTENCY_ZBOUND
    b1 = [lo] + _kink_break(a1, v1, delta, link, tau) + [hi]
    b2 = [lo] + _kink_break(a2, v2, delta, link, tau) + [hi]

    def lam1(z):
        return _link_scalar(z, a1 + delta, v1, link, gain, tau)

    def lam2(z):
        return _link_scalar(z, a2 + delta, v2, link, gain, tau)

    total = 0.0
    for i in range(len(b1) - 1):
        x0, x1 = b1[i], b1[i + 1]
        if x1 <= x0:
            continue
        for j in range(len(b2) - 1):
            y0, y1 = b2[j], b2[j + 1]
            if y1 <= y0:
                continue
            val, err = dblquad(
                lambda z2, z1: _ref_phi(z1) * _ref_phi(z2) * lam1(z1) * lam2(z2),
                x0, x1, lambda _z1: y0, lambda _z1: y1,
                epsabs=1e-11, epsrel=1e-11,
            )
            total += float(val)
    return total


def _mix_node_values(loc, v, yvals, link, gain, tau, family, r, order):
    z, w, lw = C.gh_nodes(int(order))
    lam = np.asarray([
        _link_scalar(float(zi), float(loc), float(v), link, gain, tau)
        for zi in z
    ], dtype=np.float64)
    lam = np.where(np.isfinite(lam), lam, np.inf)
    lam_safe = np.maximum(lam, 1e-300)
    yv = np.asarray(yvals, dtype=np.float64)
    max_y = int(np.max(yv)) if yv.size else 0
    ks = np.arange(0, max_y + 1, dtype=np.float64)
    with np.errstate(all="ignore"):
        if family == "poisson":
            lp = ks[:, None] * np.log(lam_safe)[None, :] - lam_safe[None, :] - gammaln(ks + 1.0)[:, None]
        else:
            rr = float(r)
            const = gammaln(ks + rr) - gammaln(rr) - gammaln(ks + 1.0) + rr * math.log(rr)
            lp = const[:, None] + ks[:, None] * np.log(lam_safe)[None, :] - (rr + ks[:, None]) * np.log(rr + lam_safe)[None, :]
        pmf = np.exp(lp)
        pmf_mix = np.sum(pmf * w[None, :], axis=1)
    cdf = np.cumsum(pmf_mix)
    idx = yv.astype(int)
    return pmf_mix[idx], cdf[idx], pmf_mix, cdf


def _error_pair(a, b):
    a = float(a)
    b = float(b)
    finite = bool(np.isfinite(a) and np.isfinite(b))
    if not finite:
        return {"abs": None, "rel": None, "finite": False, "ok": False}
    ab = abs(a - b)
    den = max(abs(b), 1e-12)
    rel = ab / den
    ok = (ab <= C.C_CONSISTENCY_ABS_TOL) and (rel <= C.C_CONSISTENCY_REL_TOL)
    return {"abs": float(ab), "rel": float(rel), "finite": True, "ok": bool(ok)}


def _upd_max(d, key, val):
    if val is None:
        return
    if d.get(key) is None or val > d[key]:
        d[key] = float(val)


def _run_c1(pctx):
    t0 = time.time()
    configs = list(C.LINK_CONFIGS_C)
    rgrid = tuple(float(x) for x in C.R_PROFILE_GRID_C)
    consistency_pts = (0, 1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000)
    cell_samples = ((0, 0), (0, 3), (59, 0), (59, 3))

    # Preload train grids per animal.
    grids = {}
    for animal in C.ANIMALS:
        g = B._load_animal(animal)
        tr = g["train"]
        grids[animal] = {
            "eta": np.asarray(tr["eta"], dtype=np.float64),
            "v": np.asarray(tr["v"], dtype=np.float64),
            "obs": np.asarray(tr["obs"], dtype=np.float64),
        }

    candidate_results = []
    all_profiles = {}
    for ci, (link, gain_raw) in enumerate(configs):
        if link == "gain_softplus":
            gain = float(gain_raw)
            tau = 0.0
        elif link == "exp_linear":
            gain = 1.0
            tau = float(gain_raw)
        else:
            gain = 1.0
            tau = 0.0
        for family in C.C_FAMILIES:
            key = (ci, link, gain, tau, family)
            units = []
            n_units = 0
            sum_fit = 0.0
            sum_eval = 0.0
            profile_failures = 0
            for animal in C.ANIMALS:
                g = grids[animal]
                for ui in range(C.N_OBS):
                    n_units += 1
                    eta = g["eta"][:, :, ui].reshape(-1)
                    v = g["v"][:, :, ui].reshape(-1)
                    obs = g["obs"][:, :, ui].reshape(-1)
                    if family == "poisson":
                        rgrid_use = [None]
                    else:
                        rgrid_use = list(rgrid)
                    best = None
                    unit_profiles = []
                    for r_val in rgrid_use:
                        r_label = "poisson" if r_val is None else repr(float(r_val))
                        prof = _golden_profile(
                            eta, v, obs, link, gain, tau, family, r_val,
                            C.C_FIT_GH_ORDER, C.C_PROFILE_INTERCEPT_BOUNDS,
                            C.C_PROFILE_INTERCEPT_TOL, C.C_PROFILE_GOLDEN_MAXITER,
                        )
                        ev_nll, ev_ok = _eval_profile_nll(
                            prof["delta"], eta, v, obs, link, gain, tau,
                            family, r_val, C.C_EVAL_GH_ORDER,
                        )
                        rec = {
                            "r": None if r_val is None else float(r_val),
                            "r_label": r_label,
                            "profile": prof,
                            "nll_fit": prof["nll_fit"],
                            "nll_eval": ev_nll,
                            "eval_ok": bool(ev_ok),
                        }
                        unit_profiles.append(rec)
                        if not prof["ok"] or not ev_ok:
                            profile_failures += 1
                        fit_val = prof["nll_fit"]
                        if fit_val is None:
                            fit_val = float("inf")
                        if best is None:
                            best = rec
                        elif fit_val < (best["nll_fit"] if best["nll_fit"] is not None else float("inf")) - C.C_PROFILE_R_TIE_TOL:
                            best = rec
                    fit_val = best["nll_fit"]
                    eval_val = best["nll_eval"]
                    ok_unit = bool(best["profile"]["ok"] and best["eval_ok"]
                                   and fit_val is not None and eval_val is not None)
                    if not ok_unit:
                        profile_failures += 0  # counted above
                    if fit_val is not None:
                        sum_fit += float(fit_val)
                    else:
                        sum_fit += float("nan")
                    if eval_val is not None:
                        sum_eval += float(eval_val)
                    else:
                        sum_eval += float("nan")
                    units.append({
                        "animal": animal, "probe_index": int(ui),
                        "probe": int(C.PROBES[ui]),
                        "r": best["r"], "r_label": best["r_label"],
                        "delta": best["profile"]["delta"],
                        "nll_fit": fit_val if np.isfinite(fit_val) else None,
                        "nll_eval": eval_val if (eval_val is not None and np.isfinite(eval_val)) else None,
                        "golden_iterations": best["profile"]["iterations"],
                        "profile_ok": bool(ok_unit),
                        "r_grid_profiles": [
                            {
                                "r": u["r"], "nll_fit": u["nll_fit"],
                                "nll_eval": u["nll_eval"],
                                "profile_ok": bool(u["profile"]["ok"] and u["eval_ok"]),
                                "iterations": u["profile"]["iterations"],
                                "delta": u["profile"]["delta"],
                            } for u in unit_profiles
                        ] if len(unit_profiles) > 1 else None,
                    })
            mean_fit = sum_fit / n_units if n_units else None
            mean_eval = sum_eval / n_units if n_units else None
            candidate_results.append({
                "config_index": int(ci), "link": link,
                "gain": gain if link == "gain_softplus" else None,
                "tau": tau if link == "exp_linear" else None,
                "family": family, "n_units": int(n_units),
                "mean_nll_fit64": path_float(mean_fit),
                "mean_nll_eval128": path_float(mean_eval),
                "profile_failures": int(profile_failures),
                "units": units,
            })
            all_profiles[key] = units

    # Select candidate: equal-weight mean fit64; strict improvement preserves order.
    best_cand = None
    best_mean = float("inf")
    for cand in candidate_results:
        val = cand["mean_nll_fit64"]
        if val is not None and val < best_mean:
            best_mean = val
            best_cand = cand
    selected = best_cand

    # Output profile summary without huge r-grid detail for nonselected candidates.
    profile_summary = []
    for cand in candidate_results:
        units_slim = []
        for u in cand["units"]:
            units_slim.append({
                "animal": u["animal"], "probe_index": u["probe_index"],
                "probe": u["probe"], "r": u["r"], "r_label": u["r_label"],
                "delta": u["delta"], "nll_fit": u["nll_fit"],
                "nll_eval": u["nll_eval"],
                "golden_iterations": u["golden_iterations"],
                "profile_ok": u["profile_ok"],
            })
        profile_summary.append({
            "config_index": cand["config_index"], "link": cand["link"],
            "gain": cand["gain"], "tau": cand["tau"], "family": cand["family"],
            "n_units": cand["n_units"],
            "mean_nll_fit64": cand["mean_nll_fit64"],
            "mean_nll_eval128": cand["mean_nll_eval128"],
            "profile_failures": cand["profile_failures"],
            "units": units_slim if cand is selected else None,
        })
    if selected is None:
        raise RuntimeError("C1 no finite candidate")

    # Conditional mean vs obs_train errors for selected candidate (eval order).
    link = selected["link"]
    gain = 1.0 if selected["gain"] is None else float(selected["gain"])
    tau = 0.0 if selected["tau"] is None else float(selected["tau"])
    family = selected["family"]
    sel_units = selected["units"]
    abs_errs = []
    rel_errs = []
    cm_fail = 0
    for animal in C.ANIMALS:
        g = grids[animal]
        ua = [u for u in sel_units if u["animal"] == animal]
        for ui, u in enumerate(ua):
            eta = g["eta"][:, :, ui].reshape(-1)
            v = g["v"][:, :, ui].reshape(-1)
            obs = g["obs"][:, :, ui].reshape(-1)
            if u["delta"] is None or u["nll_fit"] is None:
                cm_fail += 1
                continue
            loc = float(u["delta"]) + eta
            mm = C.link_moments_1d(loc, v, link, order=C.C_EVAL_GH_ORDER, dt=C.DT,
                                   gain=gain, tau=tau)
            mean_cond = np.asarray(mm["mean"], dtype=np.float64)
            if not np.all(np.isfinite(mean_cond)):
                cm_fail += 1
                continue
            ae = np.abs(mean_cond - obs)
            re = ae / np.maximum(np.abs(obs), 1e-12)
            abs_errs.extend(ae.tolist())
            rel_errs.extend(re.tolist())
    cond_err = {
        "n_cells": int(len(abs_errs)),
        "failed_units": int(cm_fail),
        "max_abs_err": path_float(max(abs_errs) if abs_errs else float("nan")),
        "mean_abs_err": path_float(float(np.mean(abs_errs)) if abs_errs else float("nan")),
        "max_rel_err": path_float(max(rel_errs) if rel_errs else float("nan")),
        "mean_rel_err": path_float(float(np.mean(rel_errs)) if rel_errs else float("nan")),
        "finite": bool(cm_fail == 0 and abs_errs and np.all(np.isfinite(abs_errs))),
    }

    # Consistency checks for every candidate on deterministic 4-cell sample.
    consistency_candidates = []
    consistency_all_ok = True
    for cand in candidate_results:
        link = cand["link"]
        gain = 1.0 if cand["gain"] is None else float(cand["gain"])
        tau = 0.0 if cand["tau"] is None else float(cand["tau"])
        family = cand["family"]
        check = {
            "config_index": cand["config_index"], "link": link,
            "gain": cand["gain"], "tau": cand["tau"], "family": family,
            "n_cell_checks": 0, "n_pair_checks": 0, "n_cdf_checks": 0,
            "n_pit_checks": 0, "pit_illegal_count": 0, "pit_clipped_count": 0,
            "n_dblquad_sentinels": 0, "dblquad_sentinel_max_abs_err": 0.0,
            "max_abs_err": 0.0, "max_rel_err": 0.0,
            "errors_finite": True,
            "failures": [], "all_ok": True,
        }
        failure_list = []
        failure_count = [0]

        def add_failure(rec):
            failure_count[0] += 1
            if len(failure_list) < 50:
                failure_list.append(rec)

        units = cand["units"]
        for animal in C.ANIMALS:
            g = grids[animal]
            for ui in range(C.N_OBS):
                u = next(x for x in units if x["animal"] == animal and x["probe_index"] == ui)
                delta = u["delta"]
                r_val = u["r"]
                if delta is None or not np.isfinite(delta):
                    add_failure({"animal": animal, "probe": int(ui), "reason": "missing_delta"})
                    continue
                cells = []
                for oi, hi in cell_samples:
                    eta_c = float(g["eta"][oi, hi, ui])
                    v_c = float(g["v"][oi, hi, ui])
                    y_c = float(g["obs"][oi, hi, ui])
                    cells.append((oi, hi, eta_c, v_c, y_c))
                # 1D moment checks (all 4 cells); save refs for the 2D pair.
                cell_refs = []
                for oi, hi, eta_c, v_c, y_c in cells:
                    check["n_cell_checks"] += 1
                    loc = delta + eta_c
                    mm = C.link_moments_1d(loc, v_c, link, order=C.C_CONSISTENCY_ORDER,
                                           dt=C.DT, gain=gain, tau=tau)
                    m_gh = float(mm["mean"])
                    s_gh = float(mm["second"])
                    eu_ref, _ = _quad_lam_moment(eta_c, v_c, delta, link, gain, tau, 1)
                    e2_ref, _ = _quad_lam_moment(eta_c, v_c, delta, link, gain, tau, 2)
                    cell_refs.append((eu_ref, e2_ref))
                    e_m = _error_pair(m_gh, eu_ref)
                    e_s = _error_pair(s_gh, e2_ref)
                    for err in (e_m, e_s):
                        if not err["finite"]:
                            check["errors_finite"] = False
                        check["max_abs_err"] = max(check["max_abs_err"], err["abs"] or 0.0)
                        check["max_rel_err"] = max(check["max_rel_err"], err["rel"] or 0.0)
                    if not (e_m["finite"] and e_s["finite"] and e_m["ok"] and e_s["ok"]):
                        add_failure({"animal": animal, "probe": int(ui), "cell": [oi, hi], "kind": "moment1d"})
                    # Observation moments consistency (Poisson/NB) from GH moments vs reference.
                    v_gh = (s_gh - m_gh * m_gh) + m_gh
                    v_ref = (e2_ref - eu_ref * eu_ref) + eu_ref
                    if family == "nb":
                        v_gh += s_gh / float(r_val)
                        v_ref += e2_ref / float(r_val)
                    ev = _error_pair(v_gh, v_ref)
                    if not ev["finite"]:
                        check["errors_finite"] = False
                    check["max_abs_err"] = max(check["max_abs_err"], ev["abs"] or 0.0)
                    check["max_rel_err"] = max(check["max_rel_err"], ev["rel"] or 0.0)
                    if not (ev["finite"] and ev["ok"]):
                        add_failure({"animal": animal, "probe": int(ui), "cell": [oi, hi], "kind": "var_obs"})
                # 2D pair check: separable independent quad factors; sentinel genuine dblquad.
                oi1, hi1, eta1, v1, _ = cells[0]
                oi2, hi2, eta2, v2, _ = cells[3]
                pair_gh, rho_clip = C.pair_softplus_expectation(
                    delta + eta1, v1, delta + eta2, v2, 0.0, link,
                    order=C.C_CONSISTENCY_ORDER, dt=C.DT, gain=gain, tau=tau,
                )
                pair_ref = cell_refs[0][0] * cell_refs[3][0]
                ep = _error_pair(float(pair_gh), pair_ref)
                check["n_pair_checks"] += 1
                if not ep["finite"]:
                    check["errors_finite"] = False
                check["max_abs_err"] = max(check["max_abs_err"], ep["abs"] or 0.0)
                check["max_rel_err"] = max(check["max_rel_err"], ep["rel"] or 0.0)
                if int(rho_clip) != 0:
                    add_failure({"animal": animal, "probe": int(ui), "kind": "rho_clip"})
                if not (ep["finite"] and ep["ok"]):
                    add_failure({"animal": animal, "probe": int(ui), "kind": "moment2d"})
                if animal == C.ANIMALS[0] and ui == 0:
                    sent = _dblquad_ref(eta1, v1, eta2, v2, delta, link, gain, tau)
                    es = _error_pair(pair_ref, sent)
                    check["n_dblquad_sentinels"] += 1
                    if not es["finite"]:
                        check["errors_finite"] = False
                    check["dblquad_sentinel_max_abs_err"] = max(
                        check["dblquad_sentinel_max_abs_err"], es["abs"] or 0.0)
                    if not (es["finite"] and es["ok"]):
                        add_failure({"animal": animal, "probe": int(ui), "kind": "dblquad_sentinel"})
                # CDF consistency for all 4 cells; retain predictions for PIT reuse.
                cell_preds = []
                for oi, hi, eta_c, v_c, y_c in cells:
                    loc = delta + eta_c
                    yv = sorted(set(list(consistency_pts) + [int(max(y_c, 0))]))
                    pred_y = C.predictive_mixture(
                        link, family, loc, v_c, np.asarray(yv, dtype=np.float64),
                        r=r_val, gain=gain, tau=tau, order=C.C_CONSISTENCY_ORDER,
                        dt=C.DT, need_tails=False,
                    )
                    pmf_direct, cdf_direct, _, _ = _mix_node_values(
                        loc, v_c, yv, link, gain, tau, family, r_val, C.C_CONSISTENCY_ORDER
                    )
                    cdf_mix = np.asarray(pred_y["cdf_prev"], dtype=np.float64) + np.asarray(pred_y["pmf"], dtype=np.float64)
                    pmf_mix = np.asarray(pred_y["pmf"], dtype=np.float64)
                    for yi, yint in enumerate(yv):
                        check["n_cdf_checks"] += 1
                        ecdf = _error_pair(float(cdf_mix[yi]), float(cdf_direct[yi]))
                        epmf = _error_pair(float(pmf_mix[yi]), float(pmf_direct[yi]))
                        for err in (ecdf, epmf):
                            if not err["finite"]:
                                check["errors_finite"] = False
                            check["max_abs_err"] = max(check["max_abs_err"], err["abs"] or 0.0)
                            check["max_rel_err"] = max(check["max_rel_err"], err["rel"] or 0.0)
                        if not (ecdf["finite"] and epmf["finite"] and ecdf["ok"] and epmf["ok"]):
                            add_failure({"animal": animal, "probe": int(ui), "cell": [oi, hi],
                                         "y": int(yint), "kind": "cdf"})
                    cell_preds.append((yv, pred_y))
                # PIT raw legality on each of the 4 cells, reusing exact predictive arrays.
                r_label = "poisson" if family == "poisson" else repr(float(r_val))
                if link == "gain_softplus":
                    link_label = f"gain_softplus:{gain:.4g}"
                elif link == "exp_linear":
                    link_label = f"exp_linear:{tau:.4g}"
                else:
                    link_label = str(link)
                for ci_cell, (oi, hi, eta_c, v_c, y_c) in enumerate(cells):
                    yv, pred_y = cell_preds[ci_cell]
                    yi = yv.index(int(max(y_c, 0)))
                    pmf_v = float(np.asarray(pred_y["pmf"])[yi])
                    cdf_v = float(np.asarray(pred_y["cdf_prev"])[yi])
                    rng = np.random.default_rng(C.etgi_seed(
                        C.C_PIT_SEED_PREFIX, animal, int(C.PROBES[ui]),
                        link_label, family, r_label, int(oi), int(hi) + 1,
                    ))
                    uu = rng.random()
                    raw = cdf_v + uu * pmf_v
                    check["n_pit_checks"] += 1
                    if not np.isfinite(raw):
                        check["pit_illegal_count"] += 1
                        add_failure({"animal": animal, "probe": int(ui), "cell": [oi, hi], "kind": "pit_nonfinite"})
                    else:
                        if raw < -C.C_PIT_ILLEGAL_TOL or raw > 1.0 + C.C_PIT_ILLEGAL_TOL:
                            check["pit_illegal_count"] += 1
                            add_failure({"animal": animal, "probe": int(ui), "cell": [oi, hi],
                                         "kind": "pit_illegal", "raw": float(raw)})
                        if raw < 0.0 or raw > 1.0:
                            check["pit_clipped_count"] += 1
        check["n_failures"] = int(failure_count[0])
        check["failures"] = failure_list
        check["all_ok"] = bool(failure_count[0] == 0 and check["pit_illegal_count"] == 0
                               and check["errors_finite"])
        if not check["all_ok"]:
            consistency_all_ok = False
        consistency_candidates.append(check)

    profile_complete = all(
        c["mean_nll_fit64"] is not None and c["mean_nll_eval128"] is not None
        and c["profile_failures"] == 0
        for c in candidate_results
    )
    return {
        "candidate_results": profile_summary,
        "selected_candidate": {
            "config_index": selected["config_index"], "link": selected["link"],
            "gain": selected["gain"], "tau": selected["tau"],
            "family": selected["family"],
            "mean_nll_fit64": selected["mean_nll_fit64"],
            "mean_nll_eval128": selected["mean_nll_eval128"],
            "units": [{
                "animal": u["animal"], "probe_index": u["probe_index"],
                "probe": u["probe"], "r": u["r"], "r_label": u["r_label"],
                "delta": u["delta"], "nll_fit": u["nll_fit"],
                "nll_eval": u["nll_eval"],
                "golden_iterations": u["golden_iterations"],
                "profile_ok": u["profile_ok"],
            } for u in selected["units"]],
        },
        "profile_complete": bool(profile_complete),
        "profile_failures_total": int(sum(c["profile_failures"] for c in candidate_results)),
        "conditional_mean_vs_obs": cond_err,
        "consistency": {
            "candidates": consistency_candidates,
            "all_ok": bool(consistency_all_ok),
            "n_candidates": len(consistency_candidates),
            "n_failures_total": int(sum(c["n_failures"] for c in consistency_candidates)),
            "max_abs_err": max(c["max_abs_err"] for c in consistency_candidates),
            "max_rel_err": max(c["max_rel_err"] for c in consistency_candidates),
        },
        "runtime_seconds": float(time.time() - t0),
    }


def _run_j3():
    a = np.asarray(C.C_J3_A, dtype=np.float64)
    v = np.asarray(C.C_J3_V, dtype=np.float64)
    k = np.asarray(C.C_J3_K, dtype=np.float64)
    rho = float(C.C_J3_RHO)
    n = int(C.C_J3_DRAWS)
    t_i = max(0.0, (math.log(k[0] / C.DT) - a[0]) / math.sqrt(v[0]))
    t_j = max(0.0, (math.log(k[1] / C.DT) - a[1]) / math.sqrt(v[1]))
    t = 0.5 * (t_i + t_j)
    Sigma = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
    Sinv = np.linalg.inv(Sigma)
    Lc = np.linalg.cholesky(Sigma)
    raw_mu = np.array([t, t], dtype=np.float64)
    q_raw = float(raw_mu @ Sinv @ raw_mu)
    ess_floor = float(C.C_J3_ESS_MIN_HISTORICAL)
    alpha = min(1.0, math.sqrt(max(math.log(n / (2.5 * ess_floor)), 0.0) / max(q_raw, 1e-300)))
    mu_prop = alpha * raw_mu
    rng = np.random.default_rng(int(C.C_J3_SEED))
    g = rng.standard_normal((n, 2))
    X = mu_prop + g @ Lc.T
    with np.errstate(all="ignore"):
        log_target = -0.5 * np.einsum("ni,ij,nj->n", X, Sinv, X)
        D = X - mu_prop
        log_prop = -0.5 * np.einsum("ni,ij,nj->n", D, Sinv, D)
        logw = log_target - log_prop
        logw = logw - np.max(logw)
        w = np.exp(logw)
        w = w / np.mean(w)
        li = C.DT * np.logaddexp(0.0, a[0] + math.sqrt(v[0]) * X[:, 0])
        lj = C.DT * np.logaddexp(0.0, a[1] + math.sqrt(v[1]) * X[:, 1])
        ti = gammainc(k[0], li)
        tj = gammainc(k[1], lj)
        est_i = float(np.mean(w * ti))
        est_j = float(np.mean(w * tj))
        est_joint = float(np.mean(w * ti * tj))
        sw = float(np.sum(w))
        sw2 = float(np.sum(w * w))
        ess = sw * sw / sw2 if sw2 > 0 else float("nan")
        ess_frac = ess / n
        se_i = float(math.sqrt(float(np.sum((w * (ti - est_i)) ** 2))) / sw) if sw > 0 else float("nan")
        se_j = float(math.sqrt(float(np.sum((w * (tj - est_j)) ** 2))) / sw) if sw > 0 else float("nan")
        se_joint = float(math.sqrt(float(np.sum((w * (ti * tj - est_joint)) ** 2))) / sw) if sw > 0 else float("nan")
    # Independent GH128 reference.
    z, ww, _ = C.gh_nodes(128)
    joint_w = ww[:, None] * ww[None, :]
    li_ref = C.DT * np.logaddexp(0.0, a[0] + math.sqrt(v[0]) * z)
    lj_ref = C.DT * np.logaddexp(
        0.0,
        a[1] + math.sqrt(v[1]) * (rho * z[:, None] + math.sqrt(max(1.0 - rho * rho, 0.0)) * z[None, :]),
    )
    ti_ref = gammainc(k[0], li_ref)
    tj_ref = gammainc(k[1], lj_ref)
    m_i = float(np.sum(ti_ref * ww))
    m_j = float(np.sum(tj_ref * joint_w))
    j_ref = float(np.sum((ti_ref * ww)[:, None] * tj_ref * ww[None, :]))
    rel_se = {
        "marg_i": (se_i / abs(est_i)) if est_i != 0 else None,
        "marg_j": (se_j / abs(est_j)) if est_j != 0 else None,
        "joint": (se_joint / abs(est_joint)) if est_joint != 0 else None,
    }
    required = [est_i, est_j, est_joint, m_i, m_j, j_ref, ess, ess_frac,
                se_i, se_j, se_joint, t_i, t_j, t, q_raw, alpha,
                float(mu_prop[0]), float(mu_prop[1]),
                est_i - m_i, est_j - m_j, est_joint - j_ref]
    finite = bool(all(x is not None and np.isfinite(x) for x in required)
                  and all(v is not None and np.isfinite(v) for v in rel_se.values())
                  and ess > 0)
    out = {
        "constants": {"a": list(C.C_J3_A), "v": list(C.C_J3_V), "rho": rho,
                      "k": list(C.C_J3_K), "dt": C.DT, "draws": n,
                      "seed": int(C.C_J3_SEED), "link": "softplus"},
        "proposal": {"t_i": t_i, "t_j": t_j, "t": t, "q_raw": q_raw,
                     "alpha": alpha, "mu_prop": mu_prop.tolist(), "ess_floor_historical": ess_floor},
        "estimates": {"marg_i": est_i, "marg_j": est_j, "joint": est_joint},
        "reference_gh128": {"marg_i": m_i, "marg_j": m_j, "joint": j_ref},
        "differences": {"marg_i": est_i - m_i, "marg_j": est_j - m_j, "joint": est_joint - j_ref},
        "se": {"marg_i": se_i, "marg_j": se_j, "joint": se_joint},
        "ess": float(ess), "ess_fraction": float(ess_frac),
        "ess_floor_historical": ess_floor,
        "ess_floor_historical_met": bool(np.isfinite(ess) and ess >= ess_floor),
        "relative_se": rel_se,
        "finite": finite,
        "complete": finite,
        "note": "wide MC CI is not high-precision evidence; historical ESS floor is diagnostic only",
    }
    return _native(out)


def _run_c2(selected, pctx):
    fits = []
    cell_records = []
    C2_CELLS_DIR.mkdir(parents=True, exist_ok=True)
    sel_link = selected["link"]
    sel_gain = 1.0 if selected["gain"] is None else float(selected["gain"])
    sel_tau = 0.0 if selected["tau"] is None else float(selected["tau"])
    sel_family = selected["family"]
    sel_units = selected["units"]
    for animal in C.ANIMALS:
        old, old_path = P0._load_old_cell(animal)
        op = old["params"]
        Y = N.load_counts(animal)["Yprobes"][:C.T_FIT]
        A = np.asarray(op["A"], dtype=np.float64)
        Q = np.asarray(op["Q_calc"], dtype=np.float64)
        V0 = np.asarray(op["V0"], dtype=np.float64)
        mu0 = np.asarray(op["mu0"], dtype=np.float64)
        W0 = np.asarray(op["decoder_W_plugin"], dtype=np.float64)
        a0 = np.asarray(op["decoder_a_plugin"], dtype=np.float64)
        if W0.shape == (C.N_OBS, C.K_DIM):
            pass
        elif W0.shape == (C.K_DIM, C.N_OBS):
            W0 = W0.T
        else:
            raise ValueError(f"unexpected archived decoder_W shape {W0.shape} for {animal}")
        if a0.shape != (C.N_OBS,):
            raise ValueError(f"unexpected archived decoder_a shape {a0.shape} for {animal}")
        # r vector from C1 selected per-probe values.
        r_init = None
        if sel_family == "nb":
            r_init = []
            for ui in range(C.N_OBS):
                u = next(x for x in sel_units if x["animal"] == animal and x["probe_index"] == ui)
                rv = u["r"]
                if rv is None or not np.isfinite(rv):
                    raise ValueError(f"missing C1 selected r for {animal} probe index {ui}")
                r_init.append(float(np.clip(rv, C.PARAM_R_BOUNDS[0], C.PARAM_R_BOUNDS[1])))
            r_init = np.asarray(r_init, dtype=np.float64)

        models = [
            ("selected", sel_link, sel_family, sel_gain, sel_tau, r_init),
            ("baseline_exp_poisson", "exp", "poisson", 1.0, 0.0, None),
        ]
        animal_cell = {
            "animal": animal, "old_cell_path": str(old_path),
            "Y_shape": [int(Y.shape[0]), int(Y.shape[1])],
            "models": {}, "all_finite": True,
        }
        for label, link, family, gain, tau, rvec in models:
            base = {
                "A": A, "Q": Q, "V0": V0, "mu0": mu0,
                "C": W0, "b": a0,
            }
            if rvec is not None:
                base["r"] = rvec.copy()
            if link == "gain_softplus":
                base["gain"] = float(gain)
            if link == "exp_linear":
                base["tau"] = float(tau)
            fit_flags = {
                "A": False, "Q": False, "V0": False, "mu0": False,
                "C": True, "b": True, "r": family == "nb",
                "gain": link == "gain_softplus", "tau": link == "exp_linear",
            }
            spec = L.spec_default(Y, base, family, link, fit_flags, d=C.K_DIM, gauge_mode="free")
            problem = L.LaplaceProblem(Y, spec)
            raw0 = problem.init_raw(base)
            t0 = time.time()
            res = L.fit_laplace(
                problem, raw0=raw0, maxiter=C.C2_FIT_MAXITER, ftol=0.0,
                gtol=C.C2_FIT_GTOL, memory=C.FIT_LBFGS_MEMORY,
                step_cap=C.FIT_STEP_CAP_RAW,
            )
            runtime = float(time.time() - t0)
            params = res.get("params")
            params_finite = bool(
                params is not None
                and all(np.all(np.isfinite(np.asarray(v, dtype=np.float64)))
                        for v in params.values())
            )
            cond_C = None
            rank_C = None
            if params is not None and "C" in params:
                mat = np.asarray(params["C"], dtype=np.float64)
                if np.all(np.isfinite(mat)):
                    cond_C = float(np.linalg.cond(mat))
                    rank_C = int(np.linalg.matrix_rank(mat))
            conv = bool(
                res.get("final_eval_ok") and res.get("mode_converged")
                and res.get("optimizer_gtol_reached")
                and res.get("projected_grad_inf") is not None
                and np.isfinite(res.get("projected_grad_inf", np.nan))
                and res["projected_grad_inf"] <= C.C2_KKT_TOL
                and res.get("all_finite")
                and params_finite
            )
            gauge_ok = bool(cond_C is not None and np.isfinite(cond_C) and rank_C == C.K_DIM)
            fit_ok = bool(conv and gauge_ok)
            if not fit_ok or params is None:
                animal_cell["all_finite"] = False
            fit_rec = {
                "label": label, "link": link, "family": family,
                "gain": float(gain) if link == "gain_softplus" else None,
                "tau": float(tau) if link == "exp_linear" else None,
                "r_init": None if rvec is None else _native(rvec),
                "fit_flags": fit_flags,
                "objective": path_float(res.get("objective_final")),
                "fun": path_float(res.get("fun")),
                "optimizer_status": res.get("optimizer_status"),
                "optimizer_message": res.get("optimizer_message"),
                "optimizer_reason": res.get("optimizer_reason"),
                "optimizer_nit": res.get("optimizer_nit"),
                "optimizer_nfev": res.get("optimizer_nfev"),
                "optimizer_gtol_reached": bool(res.get("optimizer_gtol_reached", False)),
                "final_eval_ok": bool(res.get("final_eval_ok", False)),
                "mode_converged": bool(res.get("mode_converged", False)),
                "mode_reason": res.get("mode_reason"),
                "mode_max_grad": path_float(res.get("mode_max_grad")),
                "projected_grad_inf": path_float(res.get("projected_grad_inf")),
                "grad_inf": path_float(res.get("grad_inf")),
                "all_finite_result": bool(res.get("all_finite", False)),
                "params_finite": bool(params_finite),
                "C_rank": rank_C,
                "C_condition_number": path_float(cond_C),
                "gauge_ok": bool(gauge_ok),
                "convergence_ok": bool(conv),
                "fit_ok": bool(fit_ok),
                "runtime_seconds": runtime,
                "failure_messages": res.get("failure_messages", [])[:20],
                "n_failure_messages": int(res.get("n_failure_messages", 0)),
            }
            if params is not None:
                fit_rec["params"] = _as_params_native(params)
            animal_cell["models"][label] = fit_rec
            fit_row = {
                "animal": animal, "label": label, "link": link, "family": family,
                "gain": fit_rec["gain"], "tau": fit_rec["tau"],
                "objective": fit_rec["objective"],
                "optimizer_status": fit_rec["optimizer_status"],
                "optimizer_message": fit_rec["optimizer_message"],
                "optimizer_reason": fit_rec["optimizer_reason"],
                "optimizer_nit": fit_rec["optimizer_nit"],
                "optimizer_nfev": fit_rec["optimizer_nfev"],
                "optimizer_gtol_reached": fit_rec["optimizer_gtol_reached"],
                "final_eval_ok": fit_rec["final_eval_ok"],
                "mode_converged": fit_rec["mode_converged"],
                "mode_reason": fit_rec["mode_reason"],
                "mode_max_grad": fit_rec["mode_max_grad"],
                "projected_grad_inf": fit_rec["projected_grad_inf"],
                "C_condition_number": fit_rec["C_condition_number"],
                "C_rank": fit_rec["C_rank"],
                "gauge_ok": fit_rec["gauge_ok"],
                "convergence_ok": fit_rec["convergence_ok"],
                "all_finite_result": fit_rec["all_finite_result"],
                "params_finite": fit_rec["params_finite"],
                "fit_ok": fit_rec["fit_ok"],
                "runtime_seconds": runtime,
                "n_failure_messages": fit_rec["n_failure_messages"],
                "failure_messages": fit_rec["failure_messages"],
            }
            fits.append(fit_row)
        cell_doc = C.base_doc(CELL_SCHEMA, protocol_ctx=pctx)
        cell_doc.update(animal_cell)
        cell_doc["all_finite"] = bool(
            animal_cell["all_finite"]
            and all(m["fit_ok"] and m["all_finite_result"] and m["params_finite"]
                    for m in animal_cell["models"].values())
        )
        cell_path = C2_CELLS_DIR / f"etgi_v1_c2_{animal}.json"
        C.write_json(cell_path, _native(cell_doc))
        cell_records.append({
            "animal": animal, "path": str(cell_path),
            "sha256": C.sha_file(cell_path),
            "all_finite": bool(cell_doc["all_finite"]),
            "models": {m: {"fit_ok": bool(rec["fit_ok"]),
                           "objective": rec["objective"]} for m, rec in animal_cell["models"].items()},
        })
    return {"fits": fits, "cells": cell_records}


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


def _blocked_document(pctx, blocked_a, blocked_b, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False}
    blocked_by = []
    if blocked_a:
        gates["blocked_by_a_gate"] = True
        blocked_by.append("A")
    if blocked_b:
        gates["blocked_by_b_gate"] = True
        blocked_by.append("B")
    doc.update({
        "blocked_by_a_gate": bool(blocked_a),
        "blocked_by_b_gate": bool(blocked_b),
        "blocked_by": blocked_by,
        "blocked_reasons": list(reasons),
        "c1": {}, "j3": {}, "c2": {},
        "gates": gates,
        "c_gate": {"pass": False, "gates": gates, "blocked_by": blocked_by},
        "runtime_seconds": 0.0,
        "seed_prefixes": {
            "c_pit": C.C_PIT_SEED_PREFIX,
            "j3_seed": int(C.C_J3_SEED),
        },
        "status_text": C.ETGI_STATUS_TEXT,
        "all_finite": True,
    })
    return _native(doc)


def build_document(protocol_ctx=None):
    pctx = C.protocol_context() if protocol_ctx is None else protocol_ctx
    if not pctx["checks"]["all_ok"]:
        raise RuntimeError(f"ETGI protocol not frozen/valid: {pctx['checks']}")
    a_doc, a_err = _load_json_if_exists(C.A_PATH)
    b_doc, b_err = _load_json_if_exists(C.B_PATH)
    a_ok = bool(a_err is None and _gate_ok(a_doc))
    b_ok = bool(b_err is None and _gate_ok(b_doc))
    if not (a_ok and b_ok):
        reasons = []
        if a_err is not None:
            reasons.append(a_err)
        if b_err is not None:
            reasons.append(b_err)
        if not a_ok:
            reasons.append("a_gate_not_passed")
        if not b_ok:
            reasons.append("b_gate_not_passed")
        return _blocked_document(pctx, not a_ok, not b_ok, reasons)
    t_all = time.time()
    c1 = _run_c1(pctx)
    j3 = _run_j3()
    c2 = _run_c2(c1["selected_candidate"], pctx)
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    c2_pass = bool(len(c2["fits"]) == 12 and all(f["fit_ok"] for f in c2["fits"]))
    c2_all_finite = bool(
        len(c2["cells"]) == len(C.ANIMALS)
        and all(c["all_finite"] for c in c2["cells"])
        and all(f["all_finite_result"] and f["params_finite"] for f in c2["fits"])
    )
    gates = {
        "c1_profile_complete": bool(c1["profile_complete"]),
        "c1_consistency_all_ok": bool(c1["consistency"]["all_ok"]),
        "c1_conditional_mean_finite": bool(c1["conditional_mean_vs_obs"]["finite"]),
        "j3_complete": bool(j3["complete"] and j3["finite"]),
        "c2_all_fits_converged_kkt": bool(c2_pass),
        "c2_all_finite": bool(c2_all_finite),
    }
    gates["all_ok"] = bool(all(gates.values()))
    doc.update({
        "blocked_by_a_gate": False,
        "blocked_by_b_gate": False,
        "blocked_by": [],
        "blocked_reasons": [],
        "c1": c1,
        "j3": j3,
        "c2": c2,
        "gates": gates,
        "c_gate": {"pass": bool(gates["all_ok"]), "gates": gates,
                   "blocked_by": []},
        "runtime_seconds": float(time.time() - t_all),
        "seed_prefixes": {
            "c_pit": C.C_PIT_SEED_PREFIX,
            "j3_seed": int(C.C_J3_SEED),
        },
        "status_text": C.ETGI_STATUS_TEXT,
        "all_finite": bool(gates["all_ok"] and c2_all_finite and j3["finite"]),
    })
    doc = _native(doc)
    doc["all_finite"] = bool(doc["all_finite"] and C.all_finite_obj(doc))
    return doc


def cmd_formal():
    doc = build_document()
    C.write_json(C.C_PATH, doc)
    print(f"WROTE {C.C_PATH} gates={doc['gates']} runtime={doc['runtime_seconds']:.2f}s")
    if not doc["gates"]["all_ok"]:
        print("C_GATE_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["formal"])
    args = ap.parse_args()
    if args.command == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()

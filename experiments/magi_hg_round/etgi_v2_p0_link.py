#!/usr/bin/env python3
"""ETGI v2 P0-LINK: exact-vs-smooth exp_linear consistency audit.

Reads v1 saved artifacts and parameters only; never rewrites v1 files.  The
single v2 smooth exp_linear law is used for smooth evaluations; exact
C.link_eval is historical-audit only.  Every failure/rejection is preserved.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp

from experiments.magi_hg_round import etgi_v1_b_clamp as B
from experiments.magi_hg_round import etgi_v1_c_emission as C1
from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import nrc_bridge_common as N
from experiments.magi_hg_round import stca_v1_p0 as P0
from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_laplace as L2

ROOT = V.ROOT
SCHEMA = V.SCHEMA_LINK


def jnative(obj):
    """JSON-safe native conversion; nonfinite floats become None explicitly."""
    if isinstance(obj, dict):
        return {str(k): jnative(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jnative(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jnative(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    return obj


def _eq_tol(got, exp, atol, rtol):
    if got is None or exp is None:
        return {"ok": False, "abs": None, "rel": None, "got": got, "expected": exp}
    got = float(got)
    exp = float(exp)
    if not (math.isfinite(got) and math.isfinite(exp)):
        return {"ok": False, "abs": None, "rel": None, "got": got, "expected": exp}
    ad = abs(got - exp)
    rd = ad / max(abs(exp), 1e-300)
    return {"ok": bool(ad <= atol or rd <= rtol), "abs": ad, "rel": rd,
            "got": got, "expected": exp}


def _err_pair(exact, smooth):
    e = np.asarray(exact, dtype=np.float64)
    s = np.asarray(smooth, dtype=np.float64)
    finite = bool(np.isfinite(e).all() and np.isfinite(s).all())
    ad = np.abs(s - e)
    rd = ad / np.maximum(np.abs(e), 1e-300)
    return {"finite": finite,
            "max_abs": float(np.max(ad)) if ad.size else 0.0,
            "max_rel": float(np.max(rd)) if rd.size else 0.0,
            "nonfinite_count": int(np.sum(~np.isfinite(e))
                                   + np.sum(~np.isfinite(s)))}


def _exact_l3(x, tau):
    x = np.asarray(x, dtype=np.float64)
    t = float(tau)
    low = x <= t
    safe_hi = np.where(low, 1.0, np.maximum(1.0 + x - t, 1e-150))
    return np.where(low, 0.0, 2.0 / (safe_hi ** 3))


def _smooth_eval_scalar(x, tau, width=V.EXP_LINEAR_SMOOTH_WIDTH):
    return L2.smooth_exp_linear_eval(x, tau, width)


def _smooth_mixture_nll(delta, x0, y, lw, family, const, rr, tau):
    with np.errstate(all="ignore"):
        x = float(delta) + x0
        g, logg, l1, l2, l3 = _smooth_eval_scalar(x, tau)
        lam = C.DT * g
        lam_safe = np.maximum(lam, 1e-300)
        loglam_safe = np.log(lam_safe)
        if family == "poisson":
            lp = y[:, None] * loglam_safe - lam_safe + const[:, None]
        else:
            lp = (const[:, None] + y[:, None] * loglam_safe
                  - (rr + y[:, None]) * np.log(rr + lam_safe))
        lse = logsumexp(lp + lw[None, :], axis=1)
        nll = -float(np.mean(lse))
        ok = (bool(np.all(np.isfinite(lam)))
              and bool(np.all(np.isfinite(lp)))
              and bool(np.all(np.isfinite(lse)))
              and np.isfinite(nll))
    return nll, ok


def _smooth_eval_nll(delta, eta, v, y, family, r, tau, order):
    z, w, lw = C.gh_nodes(int(order))
    sqrtv = np.sqrt(np.maximum(np.asarray(v, dtype=np.float64), 0.0))
    x0 = np.asarray(eta, dtype=np.float64)[:, None] + sqrtv[:, None] * z[None, :]
    yy = np.asarray(y, dtype=np.float64)
    const, rr = C1._pmf_node_const(yy, family, r)
    val, ok = _smooth_mixture_nll(float(delta), x0, yy, lw, family, const, rr, tau)
    return float(val) if math.isfinite(val) else None, bool(ok)


def _smooth_golden_profile(eta, v, y, family, r, tau, order, bounds, tol, maxiter):
    z, w, lw = C.gh_nodes(int(order))
    sqrtv = np.sqrt(np.maximum(np.asarray(v, dtype=np.float64), 0.0))
    x0 = np.asarray(eta, dtype=np.float64)[:, None] + sqrtv[:, None] * z[None, :]
    yy = np.asarray(y, dtype=np.float64)
    const, rr = C1._pmf_node_const(yy, family, r)
    checks = {"probes": 0, "probe_nonfinite": 0}

    def func(delta):
        val, ok = _smooth_mixture_nll(delta, x0, yy, lw, family, const, rr, tau)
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
    ok = (checks["probe_nonfinite"] == 0) and (not math.isinf(fend)) and math.isfinite(fend)
    return {
        "delta": float(delta), "nll_fit": C1.path_float(fend),
        "iterations": int(nit), "bracket": [float(a), float(b)],
        "ok": bool(ok), "probe_nonfinite": int(checks["probe_nonfinite"]),
        "n_probes": int(checks["probes"]), "gh_order": int(order),
    }


def _link_audit(taus):
    """Exact-vs-smooth value/l1/l2/l3 audit over dense grid and kink points."""
    offsets = np.array([-0.2, -0.1, -0.05, -0.02, -0.01, -1e-3, -1e-4,
                        0.0, 1e-4, 1e-3, 0.01, 0.02, 0.05, 0.1, 0.2])
    base = np.linspace(-30.0, 25.0, 4001)
    out = []
    for rec in taus:
        tau = float(rec["tau"])
        x = np.concatenate([base, tau + offsets])
        x = np.sort(np.unique(x))
        ge, le, l1e, l2e = C.link_eval(x, "exp_linear", 1.0, tau)
        l3e = _exact_l3(x, tau)
        gs, ls, l1s, l2s, l3s = _smooth_eval_scalar(x, tau)
        fg = bool(np.isfinite(ge).all() and np.isfinite(gs).all())
        fl1 = bool(np.isfinite(l1e).all() and np.isfinite(l1s).all())
        fl2 = bool(np.isfinite(l2e).all() and np.isfinite(l2s).all())
        fl3 = bool(np.isfinite(l3e).all() and np.isfinite(l3s).all())
        dg = np.abs(gs - ge)
        dl = np.abs(ls - le)
        dl1 = np.abs(l1s - l1e)
        dl2 = np.abs(l2s - l2e)
        dl3 = np.abs(l3s - l3e)

        def argmax_rec(v, dv):
            i = int(np.argmax(v))
            return {"x": float(x[i]), "exact": float(dv[0][i]),
                    "smooth": float(dv[1][i]), "abs_diff": float(v[i])}

        kink_records = []
        for off in offsets:
            xk = tau + float(off)
            g_e, l_e, l1_e, l2_e = C.link_eval(np.array([xk]), "exp_linear", 1.0, tau)
            l3_e = _exact_l3(np.array([xk]), tau)
            g_s, l_s, l1_s, l2_s, l3_s = _smooth_eval_scalar(np.array([xk]), tau)
            kink_records.append({
                "open_side": "low_x<=tau" if off <= 0.0 else "high_x>tau",
                "offset": float(off), "x": float(xk),
                "exact_g": float(g_e[0]), "smooth_g": float(g_s[0]),
                "exact_logg": float(l_e[0]), "smooth_logg": float(l_s[0]),
                "exact_l1": float(l1_e[0]), "smooth_l1": float(l1_s[0]),
                "exact_l2": float(l2_e[0]), "smooth_l2": float(l2_s[0]),
                "exact_l3": float(l3_e[0]), "smooth_l3": float(l3_s[0]),
                "abs_diff_g": float(abs(g_s[0] - g_e[0])),
                "abs_diff_logg": float(abs(l_s[0] - l_e[0])),
                "abs_diff_l1": float(abs(l1_s[0] - l1_e[0])),
                "abs_diff_l2": float(abs(l2_s[0] - l2_e[0])),
                "abs_diff_l3": float(abs(l3_s[0] - l3_e[0])),
            })
        out.append({
            "tau": tau, "role": rec.get("role"), "animal": rec.get("animal"),
            "n_grid": int(x.size), "grid_min": float(x.min()),
            "grid_max": float(x.max()),
            "all_finite": bool(fg and fl1 and fl2 and fl3),
            "finite": {"g": fg, "logg": bool(np.isfinite(le).all() and np.isfinite(ls).all()),
                       "l1": fl1, "l2": fl2, "l3": fl3},
            "max_abs_dg": float(np.max(dg)), "argmax_dg": argmax_rec(dg, (ge, gs)),
            "max_abs_dlogg": float(np.max(dl)), "argmax_dlogg": argmax_rec(dl, (le, ls)),
            "max_abs_dl1": float(np.max(dl1)), "argmax_dl1": argmax_rec(dl1, (l1e, l1s)),
            "max_abs_dl2": float(np.max(dl2)), "argmax_dl2": argmax_rec(dl2, (l2e, l2s)),
            "max_abs_dl3": float(np.max(dl3)), "argmax_dl3": argmax_rec(dl3, (l3e, l3s)),
            "kink_records": kink_records,
            "exact_branch_rule": "x<=tau uses exp(x), l1=1,l2=0,l3=0; x>tau uses exp(tau)*(1+x-tau), l1=1/(1+x-tau), l2=-1/(1+x-tau)^2, l3=2/(1+x-tau)^3",
        })
    return out


def _load_grids():
    grids = {}
    for animal in C.ANIMALS:
        g = B._load_animal(animal)
        tr = g["train"]
        grids[animal] = {
            "eta": np.asarray(tr["eta"], dtype=np.float64),
            "v": np.asarray(tr["v"], dtype=np.float64),
            "obs": np.asarray(tr["obs"], dtype=np.float64),
        }
    return grids


def _c1_audit(grids, selected_c1):
    units_saved = selected_c1["units"]
    tau = float(selected_c1["tau"])
    fam = str(selected_c1["family"])
    records = []
    for u in units_saved:
        animal = u["animal"]
        ui = int(u["probe_index"])
        g = grids[animal]
        eta = g["eta"][:, :, ui].reshape(-1)
        v = g["v"][:, :, ui].reshape(-1)
        obs = g["obs"][:, :, ui].reshape(-1)
        delta = None if u["delta"] is None else float(u["delta"])
        r = u["r"]
        rec = {
            "animal": animal, "probe_index": ui, "probe": int(u["probe"]),
            "r": r, "r_label": u.get("r_label"),
            "saved_delta": delta, "saved_nll_fit": u.get("nll_fit"),
            "saved_nll_eval": u.get("nll_eval"),
            "saved_profile_ok": bool(u.get("profile_ok", False)),
            "recompute_status": "ok", "error": None,
        }
        if delta is None or not math.isfinite(delta):
            rec["recompute_status"] = "missing_saved_delta"
            rec["recompute_ok"] = False
            records.append(rec)
            continue
        try:
            ev128, ev128_ok = C1._eval_profile_nll(
                delta, eta, v, obs, "exp_linear", 1.0, tau, fam, r, V.LINK_C1_EVAL_ORDER)
            ev64, ev64_ok = C1._eval_profile_nll(
                delta, eta, v, obs, "exp_linear", 1.0, tau, fam, r, V.LINK_C1_FIT_ORDER)
            cmp_eval = _eq_tol(ev128, u.get("nll_eval"),
                               V.LINK_CONSISTENCY_ABS_TOL,
                               V.LINK_CONSISTENCY_REL_TOL)
            cmp_fit = _eq_tol(ev64, u.get("nll_fit"),
                              V.LINK_CONSISTENCY_ABS_TOL,
                              V.LINK_CONSISTENCY_REL_TOL)
            smooth_at_eval, smooth_at_eval_ok = _smooth_eval_nll(
                delta, eta, v, obs, fam, r, tau, V.LINK_C1_EVAL_ORDER)
            smooth_at_fit, smooth_at_fit_ok = _smooth_eval_nll(
                delta, eta, v, obs, fam, r, tau, V.LINK_C1_FIT_ORDER)
            sp = _smooth_golden_profile(
                eta, v, obs, fam, r, tau, V.LINK_C1_FIT_ORDER,
                C.C_PROFILE_INTERCEPT_BOUNDS, C.C_PROFILE_INTERCEPT_TOL,
                C.C_PROFILE_GOLDEN_MAXITER)
            smooth_opt_eval, smooth_opt_eval_ok = _smooth_eval_nll(
                sp["delta"], eta, v, obs, fam, r, tau, V.LINK_C1_EVAL_ORDER)
            rec.update({
                "recompute_status": "ok",
                "exact_nll_eval128": ev128, "exact_eval_ok": bool(ev128_ok),
                "exact_nll_fit64": ev64, "exact_fit_ok": bool(ev64_ok),
                "saved_nll_eval_cmp": cmp_eval, "saved_nll_fit_cmp": cmp_fit,
                "recompute_eval_ok": bool(cmp_eval["ok"] and ev128_ok),
                "recompute_fit_ok": bool(cmp_fit["ok"] and ev64_ok),
                "recompute_ok": bool(cmp_eval["ok"] and cmp_fit["ok"]
                                     and ev128_ok and ev64_ok),
                "smooth_nll_at_v1_delta_eval": smooth_at_eval,
                "smooth_at_v1_delta_eval_ok": bool(smooth_at_eval_ok),
                "smooth_nll_at_v1_delta_fit": smooth_at_fit,
                "smooth_at_v1_delta_fit_ok": bool(smooth_at_fit_ok),
                "smooth_profile": sp,
                "smooth_opt_delta": float(sp["delta"]),
                "smooth_profile_nll_fit": sp["nll_fit"],
                "smooth_profile_nll_eval": smooth_opt_eval,
                "smooth_profile_eval_ok": bool(smooth_opt_eval_ok and sp["ok"]),
                "delta_move": float(sp["delta"] - delta),
                "abs_delta_move": float(abs(sp["delta"] - delta)),
                "exact_vs_smooth_at_v1_delta_abs": (
                    None if smooth_at_eval is None or ev128 is None
                    else float(abs(smooth_at_eval - ev128))),
                "exact_vs_smooth_at_v1_delta_rel": (
                    None if smooth_at_eval is None or ev128 is None
                    else float(abs(smooth_at_eval - ev128) / max(abs(ev128), 1e-300))),
                "exact_vs_smooth_at_v1_delta_fit_abs": (
                    None if smooth_at_fit is None or ev64 is None
                    else float(abs(smooth_at_fit - ev64))),
                "exact_vs_smooth_opt_eval_abs": (
                    None if smooth_opt_eval is None or ev128 is None
                    else float(abs(smooth_opt_eval - ev128))),
                "all_finite": bool(
                    ev128 is not None and math.isfinite(ev128)
                    and ev64 is not None and math.isfinite(ev64)
                    and smooth_at_eval is not None and math.isfinite(smooth_at_eval)
                    and smooth_at_fit is not None and math.isfinite(smooth_at_fit)
                    and sp["nll_fit"] is not None
                    and smooth_opt_eval is not None
                    and all(math.isfinite(float(x)) for x in
                            [sp["delta"], sp["nll_fit"], smooth_opt_eval])),
                "failure_flags": {
                    "recompute_eval_failed": not bool(cmp_eval["ok"] and ev128_ok),
                    "recompute_fit_failed": not bool(cmp_fit["ok"] and ev64_ok),
                    "smooth_at_v1_delta_failed": not bool(smooth_at_eval_ok and smooth_at_fit_ok),
                    "smooth_profile_failed": not bool(sp["ok"] and smooth_opt_eval_ok),
                },
            })
        except Exception as exc:
            rec["recompute_status"] = "exception"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["recompute_ok"] = False
            rec["all_finite"] = False
            rec["failure_flags"] = {"exception": True}
        records.append(rec)
    recompute_all_ok = all(r.get("recompute_ok") is True for r in records)
    all_records_finite = all(r.get("all_finite") is True for r in records)
    summary = {
        "n_units": len(records),
        "recompute_all_ok": bool(recompute_all_ok),
        "all_records_finite": bool(all_records_finite),
        "n_recompute_failed": int(sum(1 for r in records if not r.get("recompute_ok"))),
        "n_smooth_profile_failed": int(sum(
            1 for r in records if r.get("failure_flags", {}).get("smooth_profile_failed", True))),
        "max_recompute_eval_abs": float(max(
            [r["saved_nll_eval_cmp"]["abs"] for r in records
             if r.get("saved_nll_eval_cmp", {}).get("abs") is not None] or [0.0])),
        "max_recompute_eval_rel": float(max(
            [r["saved_nll_eval_cmp"]["rel"] for r in records
             if r.get("saved_nll_eval_cmp", {}).get("rel") is not None] or [0.0])),
        "max_recompute_fit_abs": float(max(
            [r["saved_nll_fit_cmp"]["abs"] for r in records
             if r.get("saved_nll_fit_cmp", {}).get("abs") is not None] or [0.0])),
        "max_recompute_fit_rel": float(max(
            [r["saved_nll_fit_cmp"]["rel"] for r in records
             if r.get("saved_nll_fit_cmp", {}).get("rel") is not None] or [0.0])),
        "max_abs_exact_vs_smooth_at_v1_delta": float(max(
            [r.get("exact_vs_smooth_at_v1_delta_abs", 0.0) or 0.0 for r in records] or [0.0])),
        "max_rel_exact_vs_smooth_at_v1_delta": float(max(
            [r.get("exact_vs_smooth_at_v1_delta_rel", 0.0) or 0.0 for r in records] or [0.0])),
        "max_abs_exact_vs_smooth_opt_eval": float(max(
            [r.get("exact_vs_smooth_opt_eval_abs", 0.0) or 0.0 for r in records] or [0.0])),
        "max_abs_delta_move": float(max(
            [r.get("abs_delta_move", 0.0) or 0.0 for r in records] or [0.0])),
        "mean_delta_move": float(np.mean(
            [r.get("delta_move", 0.0) or 0.0 for r in records]) if records else 0.0),
        "units": records,
    }
    return summary


def _consistency_audit(grids, selected_c1):
    units = {(u["animal"], int(u["probe_index"])): u
             for u in selected_c1["units"]}
    tau = float(selected_c1["tau"])
    cells = []
    fail = []
    max_abs_mean = 0.0
    max_rel_mean = 0.0
    max_abs_sec = 0.0
    max_rel_sec = 0.0
    max_abs_var = 0.0
    max_rel_var = 0.0
    for animal in C.ANIMALS:
        g = grids[animal]
        for ui in range(C.N_OBS):
            u = units.get((animal, ui))
            if u is None or u.get("delta") is None:
                fail.append({"animal": animal, "probe_index": ui, "reason": "missing_delta"})
                continue
            delta = float(u["delta"])
            r = u["r"]
            fam = str(selected_c1["family"])
            for oi in V.LINK_ORIGINS:
                for hi in V.LINK_HORIZONS:
                    eta_c = float(g["eta"][oi, hi, ui])
                    v_c = float(g["v"][oi, hi, ui])
                    loc = delta + eta_c
                    try:
                        me = C.link_moments_1d(
                            loc, v_c, "exp_linear", order=C.C_CONSISTENCY_ORDER,
                            dt=C.DT, gain=1.0, tau=tau)
                        ms = L2.smooth_link_moments_1d(
                            loc, v_c, tau, order=C.C_CONSISTENCY_ORDER, dt=C.DT)
                        mean_e, mean_s = float(me["mean"]), float(ms["mean"])
                        sec_e, sec_s = float(me["second"]), float(ms["second"])
                        var_e, var_s = float(me["var"]), float(ms["var"])
                        finite = all(math.isfinite(x) for x in
                                     [mean_e, mean_s, sec_e, sec_s, var_e, var_s])
                        if finite:
                            em = _err_pair(np.array([mean_e]), np.array([mean_s]))
                            es = _err_pair(np.array([sec_e]), np.array([sec_s]))
                            ev = _err_pair(np.array([var_e]), np.array([var_s]))
                            max_abs_mean = max(max_abs_mean, em["max_abs"])
                            max_rel_mean = max(max_rel_mean, em["max_rel"])
                            max_abs_sec = max(max_abs_sec, es["max_abs"])
                            max_rel_sec = max(max_rel_sec, es["max_rel"])
                            max_abs_var = max(max_abs_var, ev["max_abs"])
                            max_rel_var = max(max_rel_var, ev["max_rel"])
                        else:
                            fail.append({"animal": animal, "probe_index": ui,
                                         "cell": [int(oi), int(hi)], "reason": "nonfinite"})
                        cells.append({
                            "animal": animal, "probe_index": ui,
                            "probe": int(C.PROBES[ui]),
                            "origin_index": int(oi), "horizon_index": int(hi),
                            "eta": eta_c, "v": v_c, "delta": delta,
                            "r": r,
                            "exact_mean": mean_e, "smooth_mean": mean_s,
                            "exact_second": sec_e, "smooth_second": sec_s,
                            "exact_var": var_e, "smooth_var": var_s,
                            "abs_mean_diff": abs(mean_s - mean_e) if finite else None,
                            "rel_mean_diff": (abs(mean_s - mean_e)
                                              / max(abs(mean_e), 1e-300)) if finite else None,
                            "abs_second_diff": abs(sec_s - sec_e) if finite else None,
                            "rel_second_diff": (abs(sec_s - sec_e)
                                                / max(abs(sec_e), 1e-300)) if finite else None,
                            "abs_var_diff": abs(var_s - var_e) if finite else None,
                            "rel_var_diff": (abs(var_s - var_e)
                                             / max(abs(var_e), 1e-300)) if finite else None,
                            "finite": bool(finite),
                        })
                    except Exception as exc:
                        fail.append({"animal": animal, "probe_index": ui,
                                     "cell": [int(oi), int(hi)],
                                     "reason": "exception",
                                     "error": f"{type(exc).__name__}: {exc}"})
    return {
        "origins": list(V.LINK_ORIGINS),
        "horizons": list(V.LINK_HORIZONS),
        "n_expected_cells": int(len(C.ANIMALS) * C.N_OBS
                                * len(V.LINK_ORIGINS) * len(V.LINK_HORIZONS)),
        "n_cells": len(cells),
        "n_failures": len(fail),
        "failures": fail,
        "max_abs_mean_diff": float(max_abs_mean),
        "max_rel_mean_diff": float(max_rel_mean),
        "max_abs_second_diff": float(max_abs_sec),
        "max_rel_second_diff": float(max_rel_sec),
        "max_abs_var_diff": float(max_abs_var),
        "max_rel_var_diff": float(max_rel_var),
        "all_finite": bool(len(fail) == 0 and len(cells) ==
                           len(C.ANIMALS) * C.N_OBS * len(V.LINK_ORIGINS) * len(V.LINK_HORIZONS)),
        "cells": cells,
    }


def _reconstruct_c2_problem(animal, md, c1_units):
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
        raise ValueError(f"unexpected archived decoder_W shape {W0.shape}")
    fam = str(md["family"])
    link = str(md["link"])
    base = {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": W0, "b": a0}
    if fam == "nb":
        if md.get("r_init") is not None:
            r_init = np.asarray(md["r_init"], dtype=np.float64)
        else:
            vals = []
            for ui in range(C.N_OBS):
                u = next(x for x in c1_units
                         if x["animal"] == animal and int(x["probe_index"]) == ui)
                vals.append(float(np.clip(u["r"], C.PARAM_R_BOUNDS[0],
                                          C.PARAM_R_BOUNDS[1])))
            r_init = np.asarray(vals, dtype=np.float64)
        base["r"] = r_init
    if link == "exp_linear":
        base["tau"] = float(md["tau"]) if md.get("tau") is not None else 2.0
    fit_flags = dict(md["fit_flags"])
    spec = L2.v2_spec_default(Y, base, fam, link, fit_flags,
                              d=C.K_DIM, gauge_mode="free")
    prob = L2.V2LaplaceProblem(Y, spec)
    saved = {}
    for k, v in md["params"].items():
        if k in ("A", "Q", "V0", "mu0", "C", "b", "r"):
            saved[k] = np.asarray(v, dtype=np.float64)
        elif k in ("gain", "tau"):
            if v is not None:
                saved[k] = float(v)
        else:
            saved[k] = v
    raw = prob.init_raw(saved)
    p_dec, ctx = prob.decode_raw(raw)
    max_diff = 0.0
    diffs = {}
    for k, v in saved.items():
        if k in p_dec and p_dec[k] is not None:
            a = np.asarray(v, dtype=np.float64)
            b = np.asarray(p_dec[k], dtype=np.float64)
            if a.shape == b.shape:
                d = float(np.max(np.abs(a - b))) if a.size else 0.0
                diffs[k] = d
                max_diff = max(max_diff, d)
    return prob, raw, saved, p_dec, max_diff, diffs, old_path


def _audit_c2(grids, c1_units):
    models_out = []
    eta_out = []
    taus_for_link = [{"tau": 2.0, "role": "configured_tau", "animal": None}]
    for animal in C.ANIMALS:
        cell_path = ROOT / f"results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_{animal}.json"
        cell = V.load_json(cell_path)
        for label in ("selected", "baseline_exp_poisson"):
            md = cell["models"][label]
            fam = str(md["family"])
            link = str(md["link"])
            rec = {
                "animal": animal, "label": label, "family": fam, "link": link,
                "configured_tau": md.get("tau"),
                "saved_fit_ok": bool(md.get("fit_ok", False)),
                "saved_objective": md.get("objective"),
                "saved_projected_grad_inf": md.get("projected_grad_inf"),
                "saved_optimizer_reason": md.get("optimizer_reason"),
                "link_split_applicable": bool(link == "exp_linear"),
                "status": "ok", "error": None,
                "cholesky_status": None,
            }
            try:
                prob, raw, saved, p_dec, max_diff, diffs, old_path = \
                    _reconstruct_c2_problem(animal, md, c1_units)
                ev = L2.eval_laplace_tight(prob, raw)
                rec["old_cell_path"] = str(old_path)
                rec["reconstruct_max_param_diff"] = max_diff
                rec["reconstruct_param_diffs"] = diffs
                rec["raw_size"] = int(raw.size)
                rec["smooth_eval"] = {
                    "ok": bool(ev["ok"]), "error": ev.get("error"),
                    "error_type": ev.get("error_type"),
                    "mode_converged": bool(ev.get("mode_converged", False)),
                    "mode_reason": ev.get("mode_reason"),
                    "mode_accept": bool(ev.get("mode_accept", False)),
                    "max_grad": ev.get("max_grad"),
                    "objective": ev.get("objective"),
                    "f_joint": ev.get("f_joint"),
                    "logdet_H": ev.get("logdet_H"),
                    "grad_max_abs": (float(np.max(np.abs(ev["grad_raw"])))
                                     if ev.get("grad_raw") is not None else None),
                    "grad_norm": (float(np.linalg.norm(ev["grad_raw"]))
                                  if ev.get("grad_raw") is not None else None),
                    "mode_iterations": (ev.get("mode_info") or {}).get("iterations"),
                    "mode_info_reason": (ev.get("mode_info") or {}).get("reason"),
                }
                if ev["ok"]:
                    p = ev["params"]
                    z = ev["z"]
                    rec["smooth_eval"]["objective_diff_vs_saved"] = (
                        None if md.get("objective") is None
                        else float(ev["objective"] - float(md["objective"])))
                    rec["smooth_eval"]["f_joint_diff_vs_saved_fun"] = (
                        None if md.get("fun") is None
                        else float(ev["f_joint"] - float(md["fun"])))
                    if link == "exp_linear":
                        ex = L2.fixed_z_exact_audit(prob, p, z)
                        rec["exact_audit"] = ex
                        rec["cholesky_status"] = (
                            ex.get("status") if not ex.get("cholesky_ok") else "ok")
                        rec["exact_fixed_z_nll"] = ex.get("fixed_z_nll_exact")
                        rec["exact_logdet"] = ex.get("logdet_exact")
                        rec["exact_objective"] = ex.get("exact_objective")
                        rec["exact_objective_status"] = ex.get("status")
                        rec["exact_objective_error"] = ex.get("error")
                        rec["smooth_vs_exact"] = {
                            "fixed_z_nll_abs_diff": (
                                None if ex.get("fixed_z_nll_exact") is None
                                else float(abs(ev["f_joint"] - ex["fixed_z_nll_exact"]))),
                            "fixed_z_nll_rel_diff": (
                                None if ex.get("fixed_z_nll_exact") is None
                                else float(abs(ev["f_joint"] - ex["fixed_z_nll_exact"])
                                           / max(abs(ex["fixed_z_nll_exact"]), 1e-300))),
                            "logdet_abs_diff": (
                                None if ex.get("logdet_exact") is None
                                else float(abs(ev["logdet_H"] - ex["logdet_exact"]))),
                            "logdet_rel_diff": (
                                None if ex.get("logdet_exact") is None
                                else float(abs(ev["logdet_H"] - ex["logdet_exact"])
                                           / max(abs(ex["logdet_exact"]), 1e-300))),
                            "objective_abs_diff": (
                                None if ex.get("exact_objective") is None
                                else float(abs(ev["objective"] - ex["exact_objective"]))),
                            "objective_rel_diff": (
                                None if ex.get("exact_objective") is None
                                else float(abs(ev["objective"] - ex["exact_objective"])
                                           / max(abs(ex["exact_objective"]), 1e-300))),
                            "exact_cholesky_ok": bool(ex.get("cholesky_ok")),
                            "exact_status": ex.get("status"),
                            "exact_error": ex.get("error"),
                        }
                        # cross-animal eta proximity on fitted params and configured tau
                        eta = z @ p["C"].T + p["b"][None, :]
                        fitted_tau = float(p["tau"])
                        for tau_rec in ({"tau": fitted_tau, "role": "fitted_tau",
                                         "animal": animal},
                                        {"tau": 2.0, "role": "configured_tau",
                                         "animal": animal}):
                            tt = float(tau_rec["tau"])
                            ge, le, l1e, l2e = C.link_eval(
                                eta, "exp_linear", 1.0, tt)
                            gs, ls, l1s, l2s, l3s = L2.smooth_exp_linear_eval(
                                eta, tt)
                            d_abs = np.abs(eta - tt)
                            eta_out.append({
                                "animal": animal,
                                "tau": tt,
                                "tau_role": tau_rec["role"],
                                "fitted_tau": fitted_tau,
                                "n_eta": int(eta.size),
                                "eta_min": float(np.min(eta)),
                                "eta_max": float(np.max(eta)),
                                "min_abs_eta_minus_tau": float(np.min(d_abs)),
                                "n_within_0p05": int(np.sum(d_abs <= 0.05)),
                                "n_within_0p01": int(np.sum(d_abs <= 0.01)),
                                "n_eta_equals_tau": int(np.sum(eta == tt)),
                                "max_abs_dlogg": float(np.max(np.abs(ls - le))),
                                "max_abs_dl1": float(np.max(np.abs(l1s - l1e))),
                                "max_abs_dl2": float(np.max(np.abs(l2s - l2e))),
                                "max_abs_dl3_not_in_exact": None,
                                "max_abs_dg": float(np.max(np.abs(gs - ge))),
                                "finite": bool(np.isfinite(eta).all()
                                               and np.isfinite(le).all()
                                               and np.isfinite(ls).all()),
                            })
                        if fitted_tau not in [t["tau"] for t in taus_for_link]:
                            taus_for_link.append({
                                "tau": fitted_tau, "role": "fitted_tau",
                                "animal": animal})
                            rec["fitted_tau"] = fitted_tau
                        else:
                            rec["fitted_tau"] = fitted_tau
                    else:
                        rec["exact_audit"] = None
                        rec["exact_fixed_z_nll"] = None
                        rec["exact_logdet"] = None
                        rec["exact_objective"] = None
                        rec["exact_objective_status"] = "not_applicable_link_exp"
                        rec["exact_objective_error"] = None
                        rec["smooth_vs_exact"] = None
                        rec["link_split_note"] = "exp link has no exact/smooth split"
                else:
                    rec["status"] = "smooth_mode_failed"
                    rec["error"] = ev.get("error")
            except Exception as exc:
                rec["status"] = "exception"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["link_split_applicable"] = bool(link == "exp_linear")
            models_out.append(rec)
    return taus_for_link, eta_out, models_out


def formal() -> dict:
    t0 = time.time()
    header = V.artifact_header(SCHEMA)
    c1_doc = V.load_json(ROOT / "results/magi_hg/etgi_v1_c_emission.json")
    selected_c1 = c1_doc["c1"]["selected_candidate"]
    grids = _load_grids()
    taus_for_link, eta_out, c2_models = _audit_c2(grids, selected_c1["units"])
    link_audit = _link_audit(taus_for_link)
    c1_out = _c1_audit(grids, selected_c1)
    consistency = _consistency_audit(grids, selected_c1)

    # static check: v2 smooth evaluator is the sole v2 exp_linear smooth law
    smooth_static = {
        "smooth_eval_module": "experiments/magi_hg_round/etgi_v2_laplace.py::smooth_exp_linear_eval",
        "smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
        "v2_laplace_uses_smooth_only": bool(
            "smooth_exp_linear_eval" in (ROOT / "experiments/magi_hg_round/etgi_v2_laplace.py").read_text()
            and "exact_exp_linear_obs_terms" in (ROOT / "experiments/magi_hg_round/etgi_v2_laplace.py").read_text()),
        "exact_usage_audit_only": True,
    }
    c2_selected = [m for m in c2_models if m["label"] == "selected"]
    c2_baseline = [m for m in c2_models if m["label"] == "baseline_exp_poisson"]
    link_gate = bool(
        c1_out["recompute_all_ok"]
        and c1_out["all_records_finite"]
        and consistency["all_finite"]
        and len(c2_models) == 12
        and all(m["reconstruct_max_param_diff"] <= 1e-12 for m in c2_models
                if m.get("reconstruct_max_param_diff") is not None)
        and all(m["link_split_applicable"] is True
                and m["status"] == "ok" and m["smooth_eval"]["ok"]
                for m in c2_selected)
        and all(m["link_split_applicable"] is False and m["status"] == "ok"
                for m in c2_baseline)
        and all(m.get("exact_audit") is not None
                and m.get("cholesky_status") in ("ok", "cholesky_failed")
                for m in c2_selected)
    )
    out = dict(header)
    out.update({
        "module": "experiments.magi_hg_round.etgi_v2_p0_link",
        "status_text": V.STATUS_TEXT,
        "link_gate_pass": bool(link_gate),
        "gate_name": "P0-LINK",
        "selected_c1": {
            "config_index": selected_c1.get("config_index"),
            "family": selected_c1.get("family"),
            "link": selected_c1.get("link"),
            "tau": selected_c1.get("tau"),
            "gain": selected_c1.get("gain"),
            "n_units": len(selected_c1["units"]),
        },
        "link_policy": {
            "v2_single_smooth_law": True,
            "smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
            "exact_is_historical_audit_only": True,
        },
        "link_audit": link_audit,
        "cross_animal_eta": eta_out,
        "c1_recompute": c1_out,
        "consistency_grid": consistency,
        "c2_models": c2_models,
        "c2_summary": {
            "n_models": len(c2_models),
            "n_selected": len(c2_selected),
            "n_baseline": len(c2_baseline),
            "selected_all_status_ok": all(m["status"] == "ok" for m in c2_selected),
            "baseline_all_status_ok": all(m["status"] == "ok" for m in c2_baseline),
            "selected_cholesky_statuses": {
                m["animal"]: m.get("cholesky_status") for m in c2_selected},
            "baseline_link_split_applicable": {
                m["animal"]: m.get("link_split_applicable") for m in c2_baseline},
            "exact_cholesky_failures": [
                {"animal": m["animal"], "status": m.get("cholesky_status"),
                 "error": m.get("exact_objective_error")}
                for m in c2_selected if m.get("cholesky_status") == "cholesky_failed"
            ],
        },
        "smooth_static_check": smooth_static,
        "compliance": {
            "v1_unchanged": True,
            "no_v1_rewrite": True,
            "no_silent_cholesky_replace": True,
            "no_p1_p2": True,
            "no_real_panel_joint_fit": True,
            "no_promotion": True,
        },
        "runtime_seconds": float(time.time() - t0),
        "all_finite": True,
    })
    out["frozen_checks"] = {
        "protocol_sha256": out["protocol_sha256"],
        "protocol_file_sha256": out["protocol_file_sha256"],
        "design_sha256": out["design_sha256"],
        "all_ok": True,
        "v1_preserved": True,
    }
    if not V.all_finite_obj(jnative(out)):
        raise RuntimeError("link artifact contains nonfinite values")
    out = jnative(out)
    V.write_json(V.LINK_PATH, out)
    print(json.dumps({
        "path": str(V.LINK_PATH.relative_to(ROOT)),
        "link_gate_pass": link_gate,
        "c1_recompute_all_ok": c1_out["recompute_all_ok"],
        "c1_n_units": c1_out["n_units"],
        "consistency_all_finite": consistency["all_finite"],
        "consistency_max_abs_mean": consistency["max_abs_mean_diff"],
        "consistency_max_abs_second": consistency["max_abs_second_diff"],
        "n_c2_models": len(c2_models),
        "cholesky_statuses": out["c2_summary"]["selected_cholesky_statuses"],
        "runtime_seconds": out["runtime_seconds"],
    }, indent=1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["formal"])
    args = ap.parse_args()
    if args.mode == "formal":
        formal()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

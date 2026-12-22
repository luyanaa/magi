#!/usr/bin/env python3
"""ETGI v2 P0-GRAD: ZFM replay, tight-mode Hessian diagnostics, FD and torch validation.

This module is a numerical audit only.  It reconstructs the frozen v1 ZFM-02373
endpoint for replay, never refits v1, and validates the v2 smooth-link Laplace
gradient with an independent float64 torch implicit-function path.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import nrc_bridge_common as N
from experiments.magi_hg_round import stca_v1_p0 as P0
from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_laplace as L2

ROOT = V.ROOT
SCHEMA = V.SCHEMA_GRAD

ZFM_ANIMAL = "ZFM-02373"
ZFM_CELL_PATH = ROOT / "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_ZFM-02373.json"
ZFM_EXPECTED_OBJECTIVE = 5358.184918921465
ZFM_EXPECTED_PROJECTED_GRAD = 883376.4452610813
ZFM_EXPECTED_TAU = 0.6489244090527637
SYNTH_REQUIRED_FIT_BLOCKS = ("A", "Q", "V0", "mu0", "C", "b", "r", "tau")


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


def _finite(x):
    if x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


def _finite_arr(x):
    if x is None:
        return False
    a = np.asarray(x, dtype=np.float64)
    return bool(np.isfinite(a).all())


def _tol_ok(got, expected, atol, rtol):
    if not (_finite(got) and _finite(expected)):
        return {"ok": False, "got": None if got is None else float(got),
                "expected": None if expected is None else float(expected),
                "abs_diff": None, "rel_diff": None, "atol": float(atol),
                "rtol": float(rtol)}
    g = float(got)
    e = float(expected)
    ad = abs(g - e)
    rd = ad / max(abs(e), 1e-300)
    return {"ok": bool(ad <= atol and rd <= rtol), "got": g, "expected": e,
            "abs_diff": ad, "rel_diff": rd, "atol": float(atol),
            "rtol": float(rtol)}


def _mode_info_summary(info):
    info = info or {}
    keys = ("converged", "iterations", "max_grad", "max_step", "reason",
            "n_backtracks", "n_hessian_fail", "n_grad_fallback",
            "n_newton_line_fail", "n_obs_reject", "last_obs_error",
            "last_hessian_error", "last_step_kind")
    out = {}
    for k in keys:
        if k in info:
            v = info[k]
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                out[k] = None
                out[f"{k}_finite"] = False
            else:
                out[k] = v
    return out


def _dense_hessian_info(hess, T, d):
    """Eigenvalues/conditioning of the symmetric dense (T*d)x(T*d) Hessian."""
    out = {"status": "error", "error": None, "dense_size": int(T * d),
           "finite": False, "positive_definite": False,
           "symmetry_max_abs_diff": None, "min_eig": None, "max_eig": None,
           "condition_number": None}
    try:
        Hdiag = np.asarray(hess["Hdiag"], dtype=np.float64)
        off = np.asarray(hess["off"], dtype=np.float64)
        if Hdiag.shape != (T, d, d) or off.shape != (max(T - 1, 0), d, d):
            raise ValueError(f"unexpected Hessian shapes Hdiag={Hdiag.shape} off={off.shape}")
        H4 = np.zeros((T, d, T, d), dtype=np.float64)
        idx = np.arange(T)
        H4[idx, :, idx, :] = Hdiag
        if T > 1:
            H4[idx[1:], :, idx[:-1], :] = off
            H4[idx[:-1], :, idx[1:], :] = off.transpose(0, 2, 1)
        H = H4.reshape(T * d, T * d)
        Hs = 0.5 * (H + H.T)
        sym_diff = float(np.max(np.abs(H - H.T))) if H.size else 0.0
        if not np.isfinite(Hs).all():
            raise FloatingPointError("nonfinite dense Hessian")
        eigs = np.linalg.eigvalsh(Hs)
        mn = float(eigs[0]) if eigs.size else 0.0
        mx = float(eigs[-1]) if eigs.size else 0.0
        cond = float(mx / mn) if mn > 0.0 else None
        out.update({
            "status": "ok", "finite": True, "positive_definite": bool(mn > 0.0),
            "symmetry_max_abs_diff": sym_diff, "min_eig": mn, "max_eig": mx,
            "condition_number": cond,
            "eigenvalues": eigs.tolist(),
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _block_cholesky_info(prob, hess):
    """Minimum block-Cholesky factor diagonal without jitter; failures explicit."""
    out = {"ok": False, "error": None, "min_diag": None, "max_diag": None,
           "n_blocks": None, "n_positive_diags": None}
    try:
        Hdiag = np.asarray(hess["Hdiag"], dtype=np.float64)
        off = np.asarray(hess["off"], dtype=np.float64)
        rhs = np.zeros((prob.T, prob.d), dtype=np.float64)
        _sol, fac = prob._block_solve(Hdiag, off, rhs, need_factor=True)
        factors = fac["factors"]
        diags = [np.diag(np.asarray(c[0], dtype=np.float64)) for c in factors]
        all_diags = np.concatenate(diags) if diags else np.zeros(0)
        if not np.isfinite(all_diags).all():
            raise FloatingPointError("nonfinite block Cholesky diagonal")
        out.update({
            "ok": bool(all_diags.size > 0 and np.all(all_diags > 0.0)),
            "min_diag": float(np.min(all_diags)) if all_diags.size else None,
            "max_diag": float(np.max(all_diags)) if all_diags.size else None,
            "n_blocks": int(len(diags)),
            "n_positive_diags": int(np.sum(all_diags > 0.0)),
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _hessian_section(prob, hess, T, d):
    dense = _dense_hessian_info(hess, T, d)
    block = _block_cholesky_info(prob, hess)
    finite = bool(dense.get("finite") and block.get("ok")
                  and dense.get("symmetry_max_abs_diff") is not None
                  and _finite(dense.get("symmetry_max_abs_diff")))
    return {"dense": dense, "block_cholesky": block, "finite": finite,
            "positive_definite": bool(dense.get("positive_definite"))}


def _synthetic_problem():
    """Deterministic T=20,m=3,d=2 stable nb/exp_linear all-free problem."""
    rng = np.random.default_rng(V.TORCH_SYNTH_SEED)
    T, m, d = int(V.TORCH_SYNTH_T), int(V.TORCH_SYNTH_M), int(V.TORCH_SYNTH_D)
    A = np.array([[0.55, 0.08], [-0.04, 0.48]], dtype=np.float64)
    Q = np.array([[0.09, 0.015], [0.015, 0.07]], dtype=np.float64)
    V0 = np.array([[0.16, 0.02], [0.02, 0.13]], dtype=np.float64)
    mu0 = np.array([0.15, -0.10], dtype=np.float64)
    Cm = np.array([[0.45, 0.05], [0.05, 0.35], [-0.15, 0.25]], dtype=np.float64)
    b = np.array([0.55, -0.25, 0.35], dtype=np.float64)
    r = np.array([14.0, 11.0, 12.0], dtype=np.float64)
    tau = -3.0
    Q = 0.5 * (Q + Q.T)
    V0 = 0.5 * (V0 + V0.T)
    z = np.zeros((T, d), dtype=np.float64)
    z[0] = rng.multivariate_normal(mu0, V0)
    Lq = np.linalg.cholesky(Q)
    for t in range(1, T):
        z[t] = A @ z[t - 1] + Lq @ rng.standard_normal(d)
    eta = z @ Cm.T + b[None, :]
    g, logg, l1, l2, l3 = L2.smooth_exp_linear_eval(eta, tau)
    lam = float(C.DT) * g
    rr = np.broadcast_to(r[None, :], lam.shape)
    prob_nb = rr / (rr + lam)
    Y = rng.negative_binomial(rr, prob_nb)
    base = {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": Cm, "b": b,
            "r": r, "tau": tau, "gain": 1.0}
    fit_flags = {k: bool(k in SYNTH_REQUIRED_FIT_BLOCKS)
                 for k in ("A", "Q", "V0", "mu0", "C", "b", "r", "gain", "tau")}
    spec = L2.v2_spec_default(Y, base, "nb", "exp_linear", fit_flags,
                              d=d, gauge_mode="free")
    prob = L2.V2LaplaceProblem(Y, spec)
    raw = prob.init_raw()
    min_dist = float(np.min(np.abs(eta - tau)))
    gen = {
        "seed": int(V.TORCH_SYNTH_SEED),
        "T": T, "m": m, "d": d,
        "rng": "numpy.random.default_rng",
        "family": "nb", "link": "exp_linear",
        "smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
        "gauge_mode": "free",
        "fit_flags": fit_flags,
        "required_fit_blocks": list(SYNTH_REQUIRED_FIT_BLOCKS),
        "tau": float(tau),
        "eta_min": float(np.min(eta)), "eta_max": float(np.max(eta)),
        "min_abs_eta_minus_tau": min_dist,
        "tau_far_from_kink": bool(min_dist > 1.0),
        "y_min": float(np.min(Y)), "y_max": float(np.max(Y)),
        "y_mean": float(np.mean(Y)),
        "y_sum": float(np.sum(Y)),
        "raw_size": int(raw.size),
        "n_observations": int(Y.size),
        "all_free_blocks_covered": bool(all(fit_flags[k] for k in SYNTH_REQUIRED_FIT_BLOCKS)),
    }
    return prob, raw, Y, base, gen


def _torch_gate(tv, n_raw, label):
    if tv is None:
        return {"pass": False, "label": label, "status": "missing",
                "error": "torch summary missing", "thresholds": {
                    "g_z_max": float(V.TORCH_MODE_GRAD_MAX),
                    "hessian_abs": float(V.TORCH_H_ABS_TOL),
                    "logdet_rel": float(V.TORCH_LOGDET_REL_TOL),
                    "atol": float(V.TORCH_ATOL), "rtol": float(V.TORCH_RTOL)},
                "checks": {}}
    per = tv.get("per_coordinate") or []
    n_per = len(per)
    per_ok_list = []
    per_finite = True
    for x in per:
        if not isinstance(x, dict):
            per_finite = False
            continue
        vals = (x.get("g_v1"), x.get("g_torch"), x.get("abs_diff"),
                x.get("rel_diff"), x.get("tol"))
        fin = all(_finite(v) for v in vals)
        per_finite = bool(per_finite and fin)
        per_ok_list.append(bool(x.get("ok")) and fin)
    per_ok = bool(n_per == int(n_raw) and per_ok_list
                  and all(per_ok_list) and per_finite)
    status = str(tv.get("status"))
    available = bool(tv.get("available"))
    g_arr_ok = bool(_finite_arr(tv.get("g_v1")) and _finite_arr(tv.get("g_torch")))
    g_shape_ok = bool(np.asarray(tv.get("g_v1")).size == int(n_raw)
                      and np.asarray(tv.get("g_torch")).size == int(n_raw)) if g_arr_ok else False
    g_z_max = tv.get("g_z_max")
    g_z_ok = bool(_finite(g_z_max) and float(g_z_max) <= float(V.TORCH_MODE_GRAD_MAX))
    hd = tv.get("Hdiag_max_abs_diff")
    od = tv.get("off_max_abs_diff")
    h_ok_finite = bool(_finite(hd) and _finite(od))
    hess_diff = float(max(float(hd), float(od))) if h_ok_finite else None
    hess_ok = bool(h_ok_finite and hess_diff <= float(V.TORCH_H_ABS_TOL))
    ld = tv.get("logdet_rel_diff")
    logdet_ok = bool(_finite(ld) and float(ld) <= float(V.TORCH_LOGDET_REL_TOL))
    f_diff = tv.get("f_abs_diff")
    f_ok = _finite(f_diff)
    finite_flag = bool(tv.get("f_torch") is not None and _finite(tv.get("f_torch"))
                       and tv.get("f_v1") is not None and _finite(tv.get("f_v1"))
                       and g_arr_ok and g_shape_ok and per_finite
                       and _finite(tv.get("logdet_torch")) and _finite(tv.get("logdet_v1"))
                       and _finite(tv.get("ell_z_max")) and _finite(tv.get("u_max"))
                       and _finite(tv.get("grad_abs_diff_max"))
                       and _finite(tv.get("grad_rel_diff_max")))
    checks = {
        "available": available, "status_ok": bool(status == "ok"),
        "f_diff_finite": bool(f_ok), "gradient_arrays_finite": g_arr_ok,
        "gradient_shapes_ok": g_shape_ok, "per_coordinate_complete": bool(n_per == int(n_raw)),
        "per_coordinate_all_finite": bool(per_finite),
        "per_coordinate_all_ok": per_ok,
        "g_z_max_ok": g_z_ok,
        "hessian_abs_diff_ok": hess_ok,
        "logdet_rel_diff_ok": logdet_ok,
        "summary_finite": finite_flag,
    }
    gate = bool(available and status == "ok" and f_ok and g_arr_ok and g_shape_ok
                and per_ok and g_z_ok and hess_ok and logdet_ok and finite_flag)
    return {
        "pass": gate, "label": label, "status": status,
        "available": available, "error": tv.get("error"),
        "n_raw": int(n_raw), "n_per_coordinate": int(n_per),
        "f_abs_diff": f_diff, "f_finite": bool(f_ok),
        "g_z_max": g_z_max, "g_z_max_ok": g_z_ok,
        "Hdiag_max_abs_diff": hd, "off_max_abs_diff": od,
        "hessian_max_abs_diff": hess_diff, "hessian_abs_diff_ok": hess_ok,
        "logdet_rel_diff": ld, "logdet_rel_diff_ok": logdet_ok,
        "grad_abs_diff_max": tv.get("grad_abs_diff_max"),
        "grad_rel_diff_max": tv.get("grad_rel_diff_max"),
        "grad_max_abs_v1": tv.get("grad_max_abs_v1"),
        "grad_max_abs_torch": tv.get("grad_max_abs_torch"),
        "thresholds": {
            "g_z_max": float(V.TORCH_MODE_GRAD_MAX),
            "hessian_abs": float(V.TORCH_H_ABS_TOL),
            "logdet_rel": float(V.TORCH_LOGDET_REL_TOL),
            "atol": float(V.TORCH_ATOL), "rtol": float(V.TORCH_RTOL),
        },
        "checks": checks,
    }


def _component_raw_summary(comp, slices):
    out = {}
    for name, arr in comp.items():
        a = np.asarray(arr, dtype=np.float64)
        idx = int(np.argmax(np.abs(a))) if a.size else None
        out[name] = {
            "max_abs": float(np.max(np.abs(a))) if a.size else 0.0,
            "argmax_raw": idx, "l2_norm": float(np.linalg.norm(a)),
            "finite": bool(np.isfinite(a).all()),
            "blocks": {
                k: {"slice": [int(s), int(e)],
                    "max_abs": float(np.max(np.abs(a[s:e]))) if e > s else 0.0,
                    "l2_norm": float(np.linalg.norm(a[s:e]))}
                for k, (s, e) in slices.items()
            },
        }
    return out


def _synthetic_descent_check(prob, raw, ev, step_len=1.0e-6):
    out = {
        "status": "error", "ok": False, "error": None, "step_len": float(step_len),
        "direction": None, "objective_before": ev.get("objective"),
        "objective_after": None, "delta": None, "decreased": False,
        "mode_converged": None, "mode_reason": None, "max_grad_mode": None,
        "raw_step_max_abs": None, "raw_after_finite": None,
        "z_init": "tight_mode",
    }
    try:
        g = np.asarray(ev["grad_raw"], dtype=np.float64)
        raw = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(g).all():
            raise ValueError("nonfinite tight gradient in descent check")
        gnorm = float(np.linalg.norm(g))
        if not (math.isfinite(gnorm) and gnorm > 0.0):
            raise ValueError("zero or nonfinite gradient norm in descent check")
        direction = -g / gnorm
        step = float(step_len) * direction
        raw_after = raw + step
        out["direction"] = "minus_normalized_gradient"
        out["raw_step_max_abs"] = float(np.max(np.abs(step))) if step.size else 0.0
        out["raw_after_finite"] = bool(np.isfinite(raw_after).all())
        ev2 = L2.eval_laplace_tight(
            prob, raw_after, z_init=np.asarray(ev["z"], dtype=np.float64),
            warm=False, grad_tol=V.MODE_TIGHT_GRAD_TOL,
            step_tol=V.MODE_TIGHT_STEP_TOL,
            max_iter=V.MODE_TIGHT_MAX_ITER,
            accept_max_grad=V.MODE_ACCEPT_MAX_GRAD)
        after = ev2.get("objective")
        out["objective_after"] = after
        out["mode_converged"] = bool(ev2.get("mode_converged", False))
        out["mode_reason"] = ev2.get("mode_reason")
        out["max_grad_mode"] = ev2.get("max_grad")
        out["eval_ok"] = bool(ev2.get("ok"))
        out["eval_error"] = ev2.get("error")
        out["eval_error_type"] = ev2.get("error_type")
        before = ev.get("objective")
        if before is not None:
            if _finite(before) and _finite(after):
                delta = float(after) - float(before)
                out["delta"] = delta
                out["decreased"] = bool(delta < 0.0)
                out["status"] = "ok" if bool(ev2.get("ok") and out["decreased"]) else "failed"
                out["ok"] = bool(ev2.get("ok") and out["decreased"])
                if not out["ok"] and out["error"] is None:
                    out["error"] = "objective did not decrease" if not out["decreased"] else ev2.get("error")
            else:
                out["error"] = "nonfinite objective in descent check"
        else:
            out["error"] = "missing objective_before"
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["status"] = "exception"
    return out


def _synthetic_audit():
    out = {"status": "error", "error": None, "error_type": None}
    try:
        prob, raw, Y, base, gen = _synthetic_problem()
        ev = L2.eval_laplace_tight(
            prob, raw, z_init=None, warm=False,
            grad_tol=V.MODE_TIGHT_GRAD_TOL, step_tol=V.MODE_TIGHT_STEP_TOL,
            max_iter=V.MODE_TIGHT_MAX_ITER,
            accept_max_grad=V.MODE_ACCEPT_MAX_GRAD)
        out["generation"] = gen
        out["raw_size"] = int(raw.size)
        out["fit_order"] = list(prob.fit_order)
        out["slices"] = {k: [int(v[0]), int(v[1])] for k, v in prob.slices.items()}
        out["tight"] = {
            "ok": bool(ev.get("ok")), "error": ev.get("error"),
            "error_type": ev.get("error_type"),
            "mode_converged": bool(ev.get("mode_converged", False)),
            "mode_reason": ev.get("mode_reason"),
            "mode_accept": bool(ev.get("mode_accept", False)),
            "accepted_reason": ev.get("accepted_reason"),
            "mode_info": _mode_info_summary(ev.get("mode_info")),
            "max_grad": ev.get("max_grad"),
            "mode_max_grad_reported": (ev.get("mode_info") or {}).get("max_grad"),
            "objective": ev.get("objective"), "f_joint": ev.get("f_joint"),
            "logdet_H": ev.get("logdet_H"), "constant": ev.get("constant"),
            "newton_decrement": ev.get("newton_decrement"),
            "grad_max_abs": (float(np.max(np.abs(ev["grad_raw"])))
                             if ev.get("grad_raw") is not None else None),
            "grad_norm": (float(np.linalg.norm(ev["grad_raw"]))
                          if ev.get("grad_raw") is not None else None),
            "grad_raw": ev.get("grad_raw"),
            "grad_blocks": ev.get("grad_blocks"),
            "components_raw": ev.get("components_raw"),
            "components_param": ev.get("components_param"),
            "partial_param": ev.get("partial_param"),
            "ld_param": ev.get("ld_param"),
            "imp_param": ev.get("imp_param"),
            "z": ev.get("z"),
        }
        out["hessian"] = (_hessian_section(prob, ev["hessian"], prob.T, prob.d)
                          if ev.get("hessian") is not None
                          else {"error": "missing tight Hessian", "finite": False})
        out["descent"] = _synthetic_descent_check(prob, raw, ev) if ev.get("ok") else {
            "status": "skipped", "ok": False, "error": "tight evaluation failed"}
        tv = L2.torch_implicit_gradient_summary(prob, raw, ev["z"], ev) if ev.get("ok") else {
            "available": False, "status": "not_run", "error": "tight evaluation failed",
            "per_coordinate": None}
        out["torch"] = tv
        out["torch_gate"] = _torch_gate(tv, raw.size, "P0-GRAD-SYNTH")
        mode_ok = bool(ev.get("ok") and ev.get("mode_accept")
                       and _finite(ev.get("max_grad"))
                       and float(ev["max_grad"]) <= float(V.MODE_ACCEPT_MAX_GRAD))
        hess_ok = bool(out["hessian"].get("finite")
                       and out["hessian"].get("positive_definite"))
        gen_ok = bool(gen["all_free_blocks_covered"] and gen["gauge_mode"] == "free"
                      and gen["tau_far_from_kink"])
        gate = bool(mode_ok and out["descent"].get("ok")
                    and out["torch_gate"].get("pass") and hess_ok and gen_ok)
        out.update({
            "status": "ok" if ev.get("ok") else "failed",
            "error": ev.get("error"), "error_type": ev.get("error_type"),
            "mode_max_grad_ok": mode_ok, "hessian_ok": hess_ok,
            "generation_ok": gen_ok,
            "synth_gate_pass": gate,
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "exception"
        out["synth_gate_pass"] = False
        _d = int(V.TORCH_SYNTH_D)
        _m = int(V.TORCH_SYNTH_M)
        _nraw = (_d * _d + 2 * (_d * (_d + 1) // 2) + _d
                 + _m * _d + _m + _m + 1)
        out["torch_gate"] = _torch_gate(None, _nraw, "P0-GRAD-SYNTH")
    return out


def _reconstruct_zfm():
    cell = V.load_json(ZFM_CELL_PATH)
    md = cell["models"]["selected"]
    old, old_path = P0._load_old_cell(ZFM_ANIMAL)
    op = old["params"]
    Y = np.asarray(N.load_counts(ZFM_ANIMAL)["Yprobes"][:C.T_FIT], dtype=np.float64)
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
    if fam != "nb" or link != "exp_linear":
        raise ValueError(f"unexpected ZFM model family/link {fam}/{link}")
    base = {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": W0, "b": a0}
    if md.get("r_init") is not None:
        base["r"] = np.asarray(md["r_init"], dtype=np.float64)
    else:
        raise ValueError("ZFM r_init missing")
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
    diffs = {}
    max_diff = 0.0
    for k, v in saved.items():
        if k in p_dec and p_dec[k] is not None:
            a = np.asarray(v, dtype=np.float64)
            b = np.asarray(p_dec[k], dtype=np.float64)
            if a.shape == b.shape:
                d = float(np.max(np.abs(a - b))) if a.size else 0.0
                diffs[k] = d
                max_diff = max(max_diff, d)
    return prob, raw, saved, p_dec, max_diff, diffs, cell, md, old_path, Y


def _zfm_default_components(prob, raw, meta):
    p, ctx = prob.decode_raw(raw)
    z = np.asarray(meta["z"], dtype=np.float64)
    gc = prob._gaussian_cache(p)
    obs = prob._obs_terms(p, z)
    obs["C_used"] = p["C"]
    lt = prob._laplace_terms(p, z, obs, gc, ms={"hessian": meta["hessian"]})
    gp = prob._partial_grad(z, p, obs, gc, ctx)
    imp_raw = prob._backprop_raw(lt["g_imp"], p, ctx)
    half_ld_raw = prob._backprop_raw(
        {k: 0.5 * v for k, v in lt["ld_p"].items()}, p, ctx)
    return {
        "g_imp_param_max_abs": max((float(np.max(np.abs(v)))
                                    for v in lt["g_imp"].values()), default=0.0),
        "g_imp_param_blocks": {
            k: float(np.max(np.abs(v))) for k, v in lt["g_imp"].items()},
        "g_imp_raw": imp_raw,
        "g_imp_raw_max_abs": float(np.max(np.abs(imp_raw))) if imp_raw.size else 0.0,
        "half_ld_raw_max_abs": float(np.max(np.abs(half_ld_raw))) if half_ld_raw.size else 0.0,
        "partial_param_max_abs": max((float(np.max(np.abs(v)))
                                      for v in gp.values()), default=0.0),
        "ld_param_max_abs": max((float(np.max(np.abs(v)))
                                 for v in lt["ld_p"].values()), default=0.0),
    }


def _eval_side(prob, raw_side, z_tight, coordinate, epsilon, side):
    rec = {
        "coordinate": int(coordinate), "epsilon": float(epsilon),
        "side": side, "status": "rejected", "accepted": False,
        "ok": False, "error": None, "error_type": None,
        "rejection_reason": None, "cholesky_failed": False,
        "mode_converged": False, "mode_reason": None, "mode_accept": False,
        "accepted_reason": None, "mode_iterations": None,
        "mode_max_grad_reported": None, "mode_max_step": None,
        "mode_n_backtracks": None, "mode_n_hessian_fail": None,
        "mode_n_grad_fallback": None, "mode_n_newton_line_fail": None,
        "mode_n_obs_reject": None, "mode_last_obs_error": None,
        "mode_last_hessian_error": None, "mode_last_step_kind": None,
        "max_grad": None, "max_grad_finite": False,
        "newton_decrement": None, "objective": None, "objective_finite": False,
        "f_joint": None, "logdet_H": None, "z_finite": False,
        "hessian_finite": False, "mode_info": None,
        "warm_started_from_tight": True,
    }
    try:
        ev = L2.eval_laplace_tight(
            prob, raw_side, z_init=z_tight, warm=False,
            grad_tol=V.MODE_TIGHT_GRAD_TOL, step_tol=V.MODE_TIGHT_STEP_TOL,
            max_iter=V.MODE_TIGHT_MAX_ITER,
            accept_max_grad=V.MODE_ACCEPT_MAX_GRAD)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["error_type"] = "exception"
        rec["rejection_reason"] = "exception"
        return rec
    info = ev.get("mode_info") or {}
    rec["mode_info"] = _mode_info_summary(info)
    rec["ok"] = bool(ev.get("ok"))
    rec["error"] = ev.get("error")
    rec["error_type"] = ev.get("error_type")
    rec["mode_converged"] = bool(ev.get("mode_converged", False))
    rec["mode_reason"] = ev.get("mode_reason")
    rec["mode_accept"] = bool(ev.get("mode_accept", False))
    rec["accepted_reason"] = ev.get("accepted_reason")
    rec["mode_iterations"] = info.get("iterations")
    rec["mode_max_grad_reported"] = (
        float(info["max_grad"]) if _finite(info.get("max_grad")) else None)
    rec["mode_max_step"] = (
        float(info["max_step"]) if _finite(info.get("max_step")) else None)
    rec["mode_n_backtracks"] = info.get("n_backtracks")
    rec["mode_n_hessian_fail"] = info.get("n_hessian_fail")
    rec["mode_n_grad_fallback"] = info.get("n_grad_fallback")
    rec["mode_n_newton_line_fail"] = info.get("n_newton_line_fail")
    rec["mode_n_obs_reject"] = info.get("n_obs_reject")
    rec["mode_last_obs_error"] = info.get("last_obs_error")
    rec["mode_last_hessian_error"] = info.get("last_hessian_error")
    rec["mode_last_step_kind"] = info.get("last_step_kind")
    z = ev.get("z")
    rec["z_finite"] = bool(z is not None and _finite_arr(z))
    obj = ev.get("objective")
    rec["objective_finite"] = bool(_finite(obj))
    rec["objective"] = float(obj) if rec["objective_finite"] else None
    rec["max_grad_finite"] = bool(_finite(ev.get("max_grad")))
    rec["max_grad"] = float(ev["max_grad"]) if rec["max_grad_finite"] else None
    rec["newton_decrement"] = (
        float(ev["newton_decrement"]) if _finite(ev.get("newton_decrement")) else None)
    rec["f_joint"] = float(ev["f_joint"]) if _finite(ev.get("f_joint")) else None
    rec["logdet_H"] = float(ev["logdet_H"]) if _finite(ev.get("logdet_H")) else None
    hess = ev.get("hessian")
    rec["hessian_finite"] = bool(
        hess is not None and _finite_arr(hess.get("Hdiag"))
        and _finite_arr(hess.get("off")))
    err = rec["error"] or ""
    rec["cholesky_failed"] = bool(
        rec["error_type"] == "laplace_exception"
        and ("cholesky" in err.lower() or "positive definite" in err.lower()))
    accepted = bool(rec["ok"] and rec["mode_accept"] and rec["z_finite"]
                    and rec["objective_finite"] and rec["max_grad_finite"]
                    and rec["hessian_finite"])
    rec["accepted"] = accepted
    if accepted:
        rec["status"] = "accepted"
        rec["rejection_reason"] = None
    else:
        rec["status"] = "rejected"
        if rec["cholesky_failed"]:
            rec["rejection_reason"] = "cholesky_failed"
        elif rec["error_type"] == "mode_not_accepted":
            rec["rejection_reason"] = f"mode_not_accepted:{rec['mode_reason'] or 'unknown'}"
        elif rec["error_type"] == "laplace_exception":
            rec["rejection_reason"] = "laplace_exception"
        elif rec["error_type"] == "exception":
            rec["rejection_reason"] = "exception"
        elif not rec["z_finite"]:
            rec["rejection_reason"] = "nonfinite_z"
        elif not rec["objective_finite"]:
            rec["rejection_reason"] = "missing_or_nonfinite_objective"
        elif not rec["hessian_finite"]:
            rec["rejection_reason"] = "missing_or_nonfinite_hessian"
        else:
            rec["rejection_reason"] = f"not_accepted:{rec['error_type'] or 'unknown'}"
    return rec


def _attempt(prob, raw, index, epsilon, z_tight):
    raw_plus = raw.copy()
    raw_minus = raw.copy()
    raw_plus[index] += epsilon
    raw_minus[index] -= epsilon
    plus = _eval_side(prob, raw_plus, z_tight, index, epsilon, "plus")
    minus = _eval_side(prob, raw_minus, z_tight, index, epsilon, "minus")
    both = bool(plus["accepted"] and minus["accepted"])
    reasons = []
    if not plus["accepted"]:
        reasons.append(f"plus:{plus['rejection_reason'] or plus['error_type']}")
    if not minus["accepted"]:
        reasons.append(f"minus:{minus['rejection_reason'] or minus['error_type']}")
    objdiff = None
    objdiff_ok = False
    fd = None
    if both and _finite(plus["objective"]) and _finite(minus["objective"]):
        objdiff = float(abs(float(plus["objective"]) - float(minus["objective"])))
        objdiff_ok = bool(objdiff >= float(V.FD_OBJ_DIFF_FLOOR))
        if objdiff_ok:
            fd = float((float(plus["objective"]) - float(minus["objective"]))
                       / (2.0 * float(epsilon)))
        else:
            reasons.append("objdiff_below_floor")
    else:
        reasons.append("not_both_accepted")
    return {
        "epsilon": float(epsilon), "plus": plus, "minus": minus,
        "both_accepted": both, "objdiff": objdiff,
        "objdiff_floor": float(V.FD_OBJ_DIFF_FLOOR),
        "objdiff_ok": objdiff_ok, "fd": fd,
        "rejection_reasons": reasons,
    }


def _fd_coordinate_all(prob, raw, z_tight, g_tight, index, schedule):
    attempts = []
    chosen = None
    for eps in schedule:
        att = _attempt(prob, raw, index, float(eps), z_tight)
        att["selected"] = False
        attempts.append(att)
        if not att["rejection_reasons"] and att["fd"] is not None:
            att["selected"] = True
            chosen = att
            break
    gval = float(g_tight[index]) if _finite(g_tight[index]) else None
    tol = (float(V.FD_ATOL) + float(V.FD_RTOL) * abs(gval)) if gval is not None else None
    res = {
        "index": int(index), "g_tight": gval,
        "g_tight_finite": bool(_finite(gval)),
        "atol": float(V.FD_ATOL), "rtol": float(V.FD_RTOL), "tol": tol,
        "chosen_epsilon": chosen["epsilon"] if chosen is not None else None,
        "fd": chosen["fd"] if chosen is not None else None,
        "abs_diff": None, "rel_diff": None, "pass_tol": False,
        "status": "failed_no_epsilon", "failure_reasons": [],
        "attempts": attempts,
    }
    if chosen is not None:
        fd = float(chosen["fd"])
        res["fd"] = fd
        if gval is not None:
            ad = abs(fd - gval)
            rd = ad / max(abs(gval), 1e-300)
            pass_tol = bool(ad <= float(V.FD_ATOL) + float(V.FD_RTOL) * abs(gval))
            res.update({"abs_diff": ad, "rel_diff": rd, "pass_tol": pass_tol,
                        "status": "pass" if pass_tol else "fail_tolerance"})
            if not pass_tol:
                res["failure_reasons"].append("fd_tolerance_exceeded")
        else:
            res["status"] = "fail_nonfinite_gradient"
            res["failure_reasons"].append("nonfinite_g_tight")
    else:
        res["status"] = "failed_no_epsilon"
        res["failure_reasons"].append("all_epsilon_attempts_rejected")
    return res


def _fd_all(prob, raw, ev_t):
    g = np.asarray(ev_t["grad_raw"], dtype=np.float64)
    z_t = np.asarray(ev_t["z"], dtype=np.float64)
    coords = []
    for j in range(raw.size):
        coords.append(_fd_coordinate_all(
            prob, raw, z_t, g, j, V.FD_EPS_SCHEDULE))
    passes = [c for c in coords if c["status"] == "pass" and c["pass_tol"]]
    fails = [c for c in coords if not (c["status"] == "pass" and c["pass_tol"])]
    rejection_counts = {}
    for c in coords:
        for att in c["attempts"]:
            for r in att["rejection_reasons"]:
                rejection_counts[r] = rejection_counts.get(r, 0) + 1
    def _mx(vals):
        vals = [float(x) for x in vals if _finite(x)]
        return max(vals) if vals else None
    return {
        "schedule": [float(x) for x in V.FD_EPS_SCHEDULE],
        "obj_diff_floor": float(V.FD_OBJ_DIFF_FLOOR),
        "atol": float(V.FD_ATOL), "rtol": float(V.FD_RTOL),
        "accept_max_grad": float(V.MODE_ACCEPT_MAX_GRAD),
        "mode_tolerances": {
            "grad_tol": float(V.MODE_TIGHT_GRAD_TOL),
            "step_tol": float(V.MODE_TIGHT_STEP_TOL),
            "max_iter": int(V.MODE_TIGHT_MAX_ITER),
        },
        "warm_start": "tight_mode_z",
        "n_coordinates": int(len(coords)),
        "n_pass": int(len(passes)), "n_fail": int(len(fails)),
        "all_pass": bool(len(coords) == raw.size and len(fails) == 0),
        "all_finite": bool(all(c["g_tight_finite"] for c in coords)),
        "failure_indices": [c["index"] for c in fails],
        "max_abs_diff": _mx(c["abs_diff"] for c in coords),
        "max_rel_diff": _mx(c["rel_diff"] for c in coords),
        "max_tol_ratio": _mx((c["abs_diff"] / c["tol"]) for c in coords
                             if c["abs_diff"] is not None and _finite(c["tol"])
                             and c["tol"] > 0.0),
        "rejection_counts": rejection_counts,
        "coordinates": coords,
    }


def _fd_sensitive(prob, raw, ev_t):
    g = np.asarray(ev_t["grad_raw"], dtype=np.float64)
    z_t = np.asarray(ev_t["z"], dtype=np.float64)
    coords_out = []
    n_attempts = 0
    n_computed = 0
    n_failed = 0
    for j in V.FD_SENS_COORDS:
        j = int(j)
        eps_records = []
        gval = float(g[j]) if _finite(g[j]) else None
        tol = (float(V.FD_ATOL) + float(V.FD_RTOL) * abs(gval)) if gval is not None else None
        for eps in V.FD_SENS_EPS:
            n_attempts += 1
            att = _attempt(prob, raw, j, float(eps), z_t)
            both = att["both_accepted"]
            fd = att["fd"]
            rec = {
                "coordinate": j, "epsilon": float(eps),
                "g_tight": gval, "tol": tol,
                "both_accepted": both, "objdiff": att["objdiff"],
                "objdiff_floor": float(V.FD_OBJ_DIFF_FLOOR),
                "objdiff_ok": att["objdiff_ok"],
                "fd": fd, "status": "failed", "failure_reasons": list(att["rejection_reasons"]),
                "abs_diff": None, "rel_diff": None, "pass_tol": False,
                "plus": att["plus"], "minus": att["minus"],
                "cholesky_errors": [
                    s["error"] for s in (att["plus"], att["minus"])
                    if s.get("cholesky_failed") and s.get("error")
                ],
            }
            if both and gval is not None:
                # Sensitive grid computes FD whenever both sides are accepted;
                # the floor is recorded but not used for early stopping.
                if _finite(att["plus"]["objective"]) and _finite(att["minus"]["objective"]):
                    fd_val = float((float(att["plus"]["objective"])
                                    - float(att["minus"]["objective"]))
                                   / (2.0 * float(eps)))
                    ad = abs(fd_val - gval)
                    rd = ad / max(abs(gval), 1e-300)
                    pass_tol = bool(ad <= float(V.FD_ATOL) + float(V.FD_RTOL) * abs(gval))
                    rec.update({
                        "fd": fd_val, "abs_diff": ad, "rel_diff": rd,
                        "pass_tol": pass_tol, "status": "computed",
                    })
                    n_computed += 1
                else:
                    rec["failure_reasons"].append("nonfinite_objective")
                    n_failed += 1
            else:
                n_failed += 1
                if not rec["failure_reasons"]:
                    rec["failure_reasons"].append("not_both_accepted")
            eps_records.append(rec)
        coords_out.append({
            "coordinate": j, "g_tight": gval,
            "epsilons": [float(x) for x in V.FD_SENS_EPS],
            "records": eps_records,
            "complete": bool(len(eps_records) == len(V.FD_SENS_EPS)),
        })
    return {
        "coordinates": [int(x) for x in V.FD_SENS_COORDS],
        "epsilons": [float(x) for x in V.FD_SENS_EPS],
        "no_early_stop": True,
        "n_attempts": int(n_attempts),
        "n_computed": int(n_computed),
        "n_failed": int(n_failed),
        "complete": bool(len(coords_out) == len(V.FD_SENS_COORDS)
                         and all(c["complete"] for c in coords_out)),
        "records": coords_out,
    }


def _zfm_audit():
    out = {
        "status": "error", "error": None, "error_type": None,
        "animal": ZFM_ANIMAL, "module": "experiments.magi_hg_round.etgi_v2_p0_grad",
    }
    try:
        (prob, raw, saved, p_dec, max_diff, diffs, cell, md,
         old_path, Y) = _reconstruct_zfm()
        cell_sha = V.sha_file(ZFM_CELL_PATH)
        saved_obj = float(md["objective"])
        saved_pg = float(md["projected_grad_inf"])
        saved_tau = float(md["params"]["tau"])
        saved_fit_ok = bool(md.get("fit_ok", False))
        out.update({
            "v1_cell_path": str(ZFM_CELL_PATH.relative_to(ROOT)),
            "v1_cell_sha256": cell_sha,
            "old_cell_path": str(old_path),
            "saved_fit_ok": saved_fit_ok,
            "saved_failure_preserved": bool(saved_fit_ok is False),
            "saved_v1_fail": {
                "fit_ok": saved_fit_ok,
                "objective": saved_obj,
                "projected_grad_inf": saved_pg,
                "grad_inf": md.get("grad_inf"),
                "optimizer_status": md.get("optimizer_status"),
                "optimizer_message": md.get("optimizer_message"),
                "optimizer_reason": md.get("optimizer_reason"),
                "optimizer_nit": md.get("optimizer_nit"),
                "optimizer_nfev": md.get("optimizer_nfev"),
                "mode_converged": md.get("mode_converged"),
                "mode_max_grad": md.get("mode_max_grad"),
                "mode_reason": md.get("mode_reason"),
                "tau": saved_tau,
            },
            "design_expected": {
                "objective": ZFM_EXPECTED_OBJECTIVE,
                "projected_grad_inf": ZFM_EXPECTED_PROJECTED_GRAD,
                "tau": ZFM_EXPECTED_TAU,
            },
            "design_expected_vs_saved": {
                "objective": _tol_ok(saved_obj, ZFM_EXPECTED_OBJECTIVE, 1e-12, 1e-12),
                "projected_grad_inf": _tol_ok(saved_pg, ZFM_EXPECTED_PROJECTED_GRAD, 1e-12, 1e-12),
                "tau": _tol_ok(saved_tau, ZFM_EXPECTED_TAU, 1e-12, 1e-12),
            },
            "reconstruct": {
                "raw_size": int(raw.size),
                "expected_raw_size": 73,
                "slices": {k: [int(v[0]), int(v[1])] for k, v in prob.slices.items()},
                "expected_slices": {"C": [0, 48], "b": [48, 60],
                                    "r": [60, 72], "tau": [72, 73]},
                "reconstruct_max_param_diff": max_diff,
                "reconstruct_param_diffs": diffs,
                "init_raw_exact_ok": bool(max_diff <= 1e-12),
                "fit_order": list(prob.fit_order),
                "gauge_mode": "free",
                "raw": raw,
                "raw_finite": bool(np.isfinite(raw).all()),
                "saved_tau": saved_tau,
                "decoded_tau": float(p_dec.get("tau")),
                "Y_sum": float(np.sum(Y)),
            },
        })
        exact_slices = bool(
            int(raw.size) == 73
            and {k: [int(v[0]), int(v[1])] for k, v in prob.slices.items()}
            == {"C": [0, 48], "b": [48, 60], "r": [60, 72], "tau": [72, 73]}
        )
        # ---- default replay (v1 saved-mode tolerance path) -----------------
        obj_def, grad_def, meta_def = prob.objective_grad_fresh(raw)
        pg_def = float(np.max(np.abs(grad_def))) if grad_def.size else 0.0
        saved_obj_check = _tol_ok(obj_def, saved_obj, 1e-8, 1e-12)
        saved_pg_check = _tol_ok(pg_def, saved_pg, 1e-8, 1e-12)
        saved_grad_inf_check = _tol_ok(pg_def, md.get("grad_inf"), 1e-8, 1e-12)
        def_comp = _zfm_default_components(prob, raw, meta_def)
        default_hess = _dense_hessian_info(meta_def["hessian"], prob.T, prob.d)
        out["default_replay"] = {
            "objective": float(obj_def),
            "projected_grad_inf": pg_def,
            "grad_max_abs": pg_def,
            "grad_raw": grad_def,
            "mode_info": _mode_info_summary(meta_def.get("mode_info")),
            "mode_converged": bool((meta_def.get("mode_info") or {}).get("converged", False)),
            "mode_max_grad": (meta_def.get("mode_info") or {}).get("max_grad"),
            "z": meta_def.get("z"),
            "saved_objective_check": saved_obj_check,
            "saved_projected_grad_inf_check": saved_pg_check,
            "saved_grad_inf_check": saved_grad_inf_check,
            "matches_saved": bool(
                saved_obj_check["ok"] and saved_pg_check["ok"]),
            "g_imp": def_comp,
            "hessian": default_hess,
        }
        # ---- tight replay ---------------------------------------------------
        ev_t = L2.eval_laplace_tight(
            prob, raw, z_init=None, warm=False,
            grad_tol=V.MODE_TIGHT_GRAD_TOL, step_tol=V.MODE_TIGHT_STEP_TOL,
            max_iter=V.MODE_TIGHT_MAX_ITER,
            accept_max_grad=V.MODE_ACCEPT_MAX_GRAD)
        z_t = ev_t.get("z")
        grad_t = ev_t.get("grad_raw")
        res_t = {
            "ok": bool(ev_t.get("ok")), "error": ev_t.get("error"),
            "error_type": ev_t.get("error_type"),
            "mode_converged": bool(ev_t.get("mode_converged", False)),
            "mode_reason": ev_t.get("mode_reason"),
            "mode_accept": bool(ev_t.get("mode_accept", False)),
            "accepted_reason": ev_t.get("accepted_reason"),
            "mode_info": _mode_info_summary(ev_t.get("mode_info")),
            "mode_iterations": (ev_t.get("mode_info") or {}).get("iterations"),
            "mode_max_grad_reported": (ev_t.get("mode_info") or {}).get("max_grad"),
            "max_grad": ev_t.get("max_grad"),
            "objective": ev_t.get("objective"),
            "f_joint": ev_t.get("f_joint"),
            "logdet_H": ev_t.get("logdet_H"),
            "constant": ev_t.get("constant"),
            "newton_decrement": ev_t.get("newton_decrement"),
            "z": z_t,
            "raw_gradient": grad_t,
            "grad_max_abs": (float(np.max(np.abs(grad_t)))
                             if grad_t is not None else None),
            "grad_norm": (float(np.linalg.norm(grad_t))
                          if grad_t is not None else None),
            "grad_blocks": ev_t.get("grad_blocks"),
            "components_raw": ev_t.get("components_raw"),
            "components_param": ev_t.get("components_param"),
            "partial_param": ev_t.get("partial_param"),
            "ld_param": ev_t.get("ld_param"),
            "imp_param": ev_t.get("imp_param"),
        }
        out["tight"] = res_t
        if ev_t.get("hessian") is not None:
            out["hessian"] = _hessian_section(prob, ev_t["hessian"], prob.T, prob.d)
        else:
            out["hessian"] = {"error": "missing tight Hessian", "finite": False,
                              "dense": {"status": "error"}, "block_cholesky": {}}
        # component summary and explicit tau component listing
        if ev_t.get("ok") and grad_t is not None:
            slices = {k: (int(v[0]), int(v[1])) for k, v in prob.slices.items()}
            out["components"] = {
                "raw_after_backprop": _component_raw_summary(
                    ev_t["components_raw"], slices),
                "param_partial": ev_t["partial_param"],
                "param_half_ld": ev_t["components_param"]["half_ld"],
                "param_imp": ev_t["imp_param"],
                "tau_component": {
                    "raw_index": int(prob.slices["tau"][0]),
                    "partial_raw": float(ev_t["components_raw"]["partial"][prob.slices["tau"][0]]),
                    "half_ld_raw": float(ev_t["components_raw"]["half_ld"][prob.slices["tau"][0]]),
                    "imp_raw": float(ev_t["components_raw"]["imp"][prob.slices["tau"][0]]),
                    "total_raw": float(grad_t[prob.slices["tau"][0]]),
                    "partial_param": float(np.asarray(ev_t["partial_param"]["tau"]).ravel()[0]),
                    "half_ld_param": float(np.asarray(ev_t["components_param"]["half_ld"]["tau"]).ravel()[0]),
                    "imp_param": float(np.asarray(ev_t["imp_param"]["tau"]).ravel()[0]),
                    "total_param": float(
                        np.asarray(ev_t["partial_param"]["tau"]).ravel()[0]
                        + np.asarray(ev_t["components_param"]["half_ld"]["tau"]).ravel()[0]
                        + np.asarray(ev_t["imp_param"]["tau"]).ravel()[0]),
                },
            }
        # default vs tight explanation data
        z_diff = None
        if z_t is not None and meta_def.get("z") is not None:
            z_diff = np.asarray(meta_def["z"], dtype=np.float64) - np.asarray(z_t, dtype=np.float64)
        g_imp_def = def_comp["g_imp_raw"]
        g_imp_t = (np.asarray(ev_t["components_raw"]["imp"], dtype=np.float64)
                   if ev_t.get("ok") else None)
        g_imp_diff = None
        if g_imp_t is not None and g_imp_def is not None:
            g_imp_diff = float(np.max(np.abs(g_imp_def - g_imp_t)))
        out["default_vs_tight"] = {
            "z_diff_max_abs": float(np.max(np.abs(z_diff))) if z_diff is not None else None,
            "z_diff_l2": float(np.linalg.norm(z_diff)) if z_diff is not None else None,
            "default_mode_max_grad": (meta_def.get("mode_info") or {}).get("max_grad"),
            "tight_mode_max_grad": ev_t.get("max_grad"),
            "default_hessian_min_eig": default_hess.get("min_eig"),
            "tight_hessian_min_eig": (out["hessian"].get("dense") or {}).get("min_eig"),
            "default_g_imp_max_abs": def_comp["g_imp_raw_max_abs"],
            "tight_g_imp_max_abs": (float(np.max(np.abs(g_imp_t)))
                                    if g_imp_t is not None else None),
            "g_imp_raw_max_abs_diff": g_imp_diff,
            "default_hessian_condition_number": default_hess.get("condition_number"),
            "tight_hessian_condition_number": (out["hessian"].get("dense") or {}).get("condition_number"),
            "explanation": (
                "默认模式容差（v1 D_MODE_GRAD_TOL=1e-7）与 tight 模式之间的 z 差约 "
                f"{float(np.max(np.abs(z_diff))) if z_diff is not None else 'None'}; "
                "Hessian 最小特征值约 "
                f"{(out['hessian'].get('dense') or {}).get('min_eig')}; "
                "近奇异方向上默认模式残差会放大隐式梯度项 g_imp（raw max abs 差约 "
                f"{g_imp_diff}），因此默认容差不能作为总导数参考；"
                "v2 FD 全部 warm-start 自 tight 模式并用 tight 目标/梯度，另以独立 torch 隐式公式核对；"
                "v1 FAIL 记录保持不变。"
            ),
        }
        # torch validation
        tv = (L2.torch_implicit_gradient_summary(prob, raw, z_t, ev_t)
              if ev_t.get("ok") else {
                  "available": False, "status": "not_run",
                  "error": "tight evaluation failed", "per_coordinate": None})
        out["torch"] = tv
        out["torch_gate"] = _torch_gate(tv, raw.size, "P0-GRAD-ZFM")
        # FD all 73 and sensitive grid
        if ev_t.get("ok") and grad_t is not None:
            out["fd"] = _fd_all(prob, raw, ev_t)
            out["fd_sensitive"] = _fd_sensitive(prob, raw, ev_t)
        else:
            out["fd"] = {"all_pass": False, "error": "tight evaluation failed",
                         "schedule": [float(x) for x in V.FD_EPS_SCHEDULE],
                         "coordinates": []}
            out["fd_sensitive"] = {"complete": False, "error": "tight evaluation failed",
                                   "records": [], "no_early_stop": True}
        # gates / status
        reconstruct_ok = bool(exact_slices and out["reconstruct"]["init_raw_exact_ok"])
        default_ok = bool(out["default_replay"]["matches_saved"]
                          and out["default_replay"]["mode_converged"]
                          and out["default_replay"]["saved_grad_inf_check"]["ok"]
                          and out["saved_failure_preserved"])
        tight_ok = bool(ev_t.get("ok") and ev_t.get("mode_converged")
                        and ev_t.get("mode_accept")
                        and _finite(ev_t.get("max_grad"))
                        and float(ev_t["max_grad"]) <= float(V.MODE_ACCEPT_MAX_GRAD)
                        and _finite_arr(grad_t))
        hess_ok = bool(out["hessian"].get("finite")
                       and out["hessian"].get("positive_definite")
                       and (out["hessian"].get("block_cholesky") or {}).get("ok"))
        torch_ok = bool(out["torch_gate"].get("pass"))
        fd_ok = bool(out["fd"].get("all_pass") and out["fd"].get("all_finite")
                     and len(out["fd"].get("coordinates", [])) == raw.size
                     and all(c.get("status") == "pass" and c.get("pass_tol")
                             for c in out["fd"].get("coordinates", [])))
        sens_ok = bool(out["fd_sensitive"].get("complete")
                       and out["fd_sensitive"].get("n_attempts")
                       == len(V.FD_SENS_COORDS) * len(V.FD_SENS_EPS))
        v1_fail_ok = bool(out["saved_failure_preserved"]
                          and all(v["ok"] for v in out["design_expected_vs_saved"].values()))
        zfm_gate = bool(reconstruct_ok and default_ok and tight_ok and hess_ok
                        and torch_ok and fd_ok and sens_ok and v1_fail_ok)
        out.update({
            "status": "ok" if ev_t.get("ok") else "failed",
            "error": ev_t.get("error"), "error_type": ev_t.get("error_type"),
            "reconstruct_ok": reconstruct_ok,
            "default_replay_ok": default_ok,
            "tight_ok": tight_ok,
            "hessian_ok": hess_ok,
            "torch_ok": torch_ok,
            "fd_all_ok": fd_ok,
            "fd_sensitive_complete": sens_ok,
            "v1_fail_preserved_ok": v1_fail_ok,
            "zfm_gate_pass": zfm_gate,
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "exception"
        out["zfm_gate_pass"] = False
    return out


def formal() -> dict:
    t0 = time.time()
    header = V.artifact_header(SCHEMA)
    synth = _synthetic_audit()
    zfm = _zfm_audit()
    synth_gate = bool(synth.get("synth_gate_pass", False))
    zfm_gate = bool(zfm.get("zfm_gate_pass", False))
    grad_gate = bool(synth_gate and zfm_gate)
    out = dict(header)
    out.update({
        "module": "experiments.magi_hg_round.etgi_v2_p0_grad",
        "status_text": V.STATUS_TEXT,
        "gate_name": "P0-GRAD",
        "gate_order": ["P0-GRAD-SYNTH", "P0-GRAD-ZFM"],
        "gates": {
            "P0-GRAD-SYNTH": synth_gate,
            "P0-GRAD-ZFM": zfm_gate,
        },
        "synth_gate_pass": synth_gate,
        "zfm_gate_pass": zfm_gate,
        "grad_gate_pass": grad_gate,
        "synthetic": synth,
        "zfm": zfm,
        "v1_fail_preserved": {
            "animal": ZFM_ANIMAL,
            "cell_path": str(ZFM_CELL_PATH.relative_to(ROOT)),
            "cell_sha256": V.sha_file(ZFM_CELL_PATH),
            "fit_ok": bool(zfm.get("saved_fit_ok", False)),
            "failure_preserved": bool(zfm.get("saved_failure_preserved", False)),
            "v1_refit_executed": False,
            "v1_thresholds_relaxed": False,
            "v1_files_modified": False,
        },
        "protocol_constants": {
            "exp_linear_smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
            "mode_tight_grad_tol": float(V.MODE_TIGHT_GRAD_TOL),
            "mode_tight_step_tol": float(V.MODE_TIGHT_STEP_TOL),
            "mode_tight_max_iter": int(V.MODE_TIGHT_MAX_ITER),
            "mode_accept_max_grad": float(V.MODE_ACCEPT_MAX_GRAD),
            "fd_eps_schedule": [float(x) for x in V.FD_EPS_SCHEDULE],
            "fd_obj_diff_floor": float(V.FD_OBJ_DIFF_FLOOR),
            "fd_atol": float(V.FD_ATOL),
            "fd_rtol": float(V.FD_RTOL),
            "fd_sens_coords": [int(x) for x in V.FD_SENS_COORDS],
            "fd_sens_eps": [float(x) for x in V.FD_SENS_EPS],
            "torch_atol": float(V.TORCH_ATOL),
            "torch_rtol": float(V.TORCH_RTOL),
            "torch_mode_grad_max": float(V.TORCH_MODE_GRAD_MAX),
            "torch_h_abs_tol": float(V.TORCH_H_ABS_TOL),
            "torch_logdet_rel_tol": float(V.TORCH_LOGDET_REL_TOL),
            "torch_synth_seed": int(V.TORCH_SYNTH_SEED),
            "torch_synth_T": int(V.TORCH_SYNTH_T),
            "torch_synth_m": int(V.TORCH_SYNTH_M),
            "torch_synth_d": int(V.TORCH_SYNTH_D),
        },
        "compliance": {
            "v1_unchanged": True,
            "no_v1_refit": True,
            "no_v1_threshold_change": True,
            "no_silent_cholesky_replace": True,
            "no_silent_failure_drop": True,
            "no_p1_p2": True,
            "no_real_panel_joint_fit": True,
            "no_promotion": True,
            "scored": False,
        },
        "runtime_seconds": float(time.time() - t0),
        "all_finite": True,
    })
    out["frozen_checks"] = {
        "protocol_sha256": out["protocol_sha256"],
        "protocol_file_sha256": out["protocol_file_sha256"],
        "design_sha256": out["design_sha256"],
        "v1_zfm_cell_sha256": out["v1_fail_preserved"]["cell_sha256"],
        "v1_preserved": True,
        "all_ok": bool(out["v1_fail_preserved"]["failure_preserved"]),
    }
    out_native = jnative(out)
    if not V.all_finite_obj(out_native):
        raise RuntimeError("grad artifact contains nonfinite values")
    V.write_json(V.GRAD_PATH, out_native)
    print(json.dumps({
        "path": str(V.GRAD_PATH.relative_to(ROOT)),
        "grad_gate_pass": grad_gate,
        "synth_gate_pass": synth_gate,
        "zfm_gate_pass": zfm_gate,
        "synth_status": synth.get("status"),
        "zfm_status": zfm.get("status"),
        "zfm_default_matches_saved": (zfm.get("default_replay") or {}).get("matches_saved"),
        "zfm_tight": {
            "converged": (zfm.get("tight") or {}).get("mode_converged"),
            "max_grad": (zfm.get("tight") or {}).get("max_grad"),
            "objective": (zfm.get("tight") or {}).get("objective"),
        },
        "zfm_fd": {
            "n_pass": (zfm.get("fd") or {}).get("n_pass"),
            "n_fail": (zfm.get("fd") or {}).get("n_fail"),
        },
        "zfm_torch_status": (zfm.get("torch_gate") or {}).get("status"),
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

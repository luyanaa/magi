"""STCA v1 P1-O: production optimizer with consistent penalty gradient.

New audit code only.  Read-only reuse from Bridge B3 is limited to
``_load_sources`` and ``_eval_point`` (plus read-only B3 score), and from
P0-I to the ``RawParam`` coordinate map.  Objective/gradient evaluations,
optimizer loop, rejection handling, and B3 comparison are implemented here.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from scipy.optimize import minimize

from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import nrc_bridge_b3 as B3
from experiments.magi_hg_round import p0i_laplace_direct as P
from experiments.magi_hg_round import stca_v1_common as R

PENALTY_BASE = 1e12


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return R.sf(obj)
    return obj


def _strip_internal(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if not str(k).startswith("_")}


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except Exception:
        return False

def _convergence_audit_p1o(results, expected_pairs, opt_cfg):
    """Record optimizer convergence diagnostics honestly (new audit code)."""
    per_cfg = {}
    complete = True
    all_finite = True
    success_flags = []
    maxiter_hits = []
    maxiter = int((opt_cfg.get("lbfgsb") or {}).get("maxiter", 0))
    for arm, config in expected_pairs:
        key = f"{arm}/{config}"
        rec = (results.get(arm) or {}).get(config)
        if not isinstance(rec, dict) or "error" in rec:
            complete = False
            all_finite = False
            per_cfg[key] = {"present": False, "complete": False,
                            "all_finite": False}
            continue
        opt = rec.get("optimization") or {}
        req_int = ("nit", "nfev", "njev", "status")
        req_str = ("message",)
        req_bool = ("success",)
        req_num = (
            "fun", "x_best_norm", "x_best_dist_from_x0",
            "mode_converged_fraction", "mode_converged_fraction_ok_evals",
        )
        ints_ok = all(
            isinstance(opt.get(k), int) and not isinstance(opt.get(k), bool)
            for k in req_int)
        str_ok = all(isinstance(opt.get(k), str) and len(opt.get(k)) > 0
                     for k in req_str)
        bool_ok = all(isinstance(opt.get(k), bool) for k in req_bool)
        num_ok = all(_finite(opt.get(k)) for k in req_num)
        rec_num_ok = all(_finite(rec.get(k)) for k in (
            "F_x0", "F_final", "F_x_best", "delta_F_best_minus_x0"))
        opts_ok = isinstance(opt.get("options"), dict)
        cfg_finite = bool(ints_ok and str_ok and bool_ok and num_ok
                          and rec_num_ok and opts_ok)
        success = opt.get("success") is True
        nit = opt.get("nit") if isinstance(opt.get("nit"), int) else None
        status = opt.get("status") if isinstance(opt.get("status"), int) else None
        hit_maxiter = bool(
            success is False and status == 1 and maxiter > 0
            and nit == maxiter)
        per_cfg[key] = {
            "present": True,
            "complete": bool(cfg_finite),
            "all_finite": bool(cfg_finite),
            "nit": nit,
            "nfev": opt.get("nfev"),
            "njev": opt.get("njev"),
            "status": status,
            "message": opt.get("message"),
            "success": opt.get("success"),
            "maxiter": maxiter,
            "hit_frozen_maxiter_with_status1": hit_maxiter,
            "mode_converged_fraction": opt.get("mode_converged_fraction"),
            "mode_converged_fraction_ok_evals": opt.get(
                "mode_converged_fraction_ok_evals"),
            "F_x0": rec.get("F_x0"),
            "F_final": rec.get("F_final"),
            "delta_F_best_minus_x0": rec.get("delta_F_best_minus_x0"),
        }
        if not cfg_finite:
            all_finite = False
        success_flags.append(success)
        maxiter_hits.append(hit_maxiter)
    diagnostics_ok = bool(
        complete and all_finite
        and len(success_flags) == len(expected_pairs)
        and len(maxiter_hits) == len(expected_pairs))
    return {
        "definition": (
            "Per-config optimizer diagnostics copied from each result's "
            "optimization dict; success/status/message are reported as-is. "
            "This records convergence status; it does not turn maxiter "
            "termination into a convergence certificate."
        ),
        "configs": per_cfg,
        "expected_config_count": len(expected_pairs),
        "config_count": len(per_cfg),
        "diagnostics_complete_finite": bool(diagnostics_ok),
        "optimizer_success_count": int(sum(1 for s in success_flags if s)),
        "all_optimizer_success_true": bool(
            diagnostics_ok and all(success_flags)),
        "all_hit_status1_maxiter": bool(
            diagnostics_ok and all(maxiter_hits)),
        "frozen_maxiter": maxiter,
        "optimizer_convergence_claimed": False,
        "note": (
            "All configs terminate at the frozen maxiter budget when "
            "status=1/success=false; gate checks require complete finite "
            "convergence diagnostics, not that maxiter termination be "
            "relabeled as convergence."
        ),
    }


def _params_summary(params: dict) -> dict:
    try:
        A = np.asarray(params["A"], dtype=np.float64)
        Q = np.asarray(params["Q"], dtype=np.float64)
        V0 = np.asarray(params["V0"], dtype=np.float64)
        C = np.asarray(params["C"], dtype=np.float64)
        mu0 = np.asarray(params["mu0"], dtype=np.float64)
        b = np.asarray(params["b"], dtype=np.float64)
        qeig = np.linalg.eigvalsh(0.5 * (Q + Q.T))
        veig = np.linalg.eigvalsh(0.5 * (V0 + V0.T))
        asig = np.linalg.svd(A, compute_uv=False)
        out = {
            "A_sigma_max": R.sf(asig[0]) if asig.size else 0.0,
            "A_frob": R.sf(np.linalg.norm(A)),
            "Q_min_eig": R.sf(qeig[0]) if qeig.size else None,
            "Q_max_eig": R.sf(qeig[-1]) if qeig.size else None,
            "V0_min_eig": R.sf(veig[0]) if veig.size else None,
            "V0_max_eig": R.sf(veig[-1]) if veig.size else None,
            "C_frob": R.sf(np.linalg.norm(C)),
            "mu0_norm": R.sf(np.linalg.norm(mu0)),
            "b_max_abs": R.sf(np.max(np.abs(b))) if b.size else 0.0,
            "Q_spd": bool(np.all(np.isfinite(qeig)) and qeig[0] > 0.0),
            "V0_spd": bool(np.all(np.isfinite(veig)) and veig[0] > 0.0),
        }
        out["all_finite"] = bool(
            R.all_finite(out)
            and np.all(np.isfinite(A)) and np.all(np.isfinite(Q))
            and np.all(np.isfinite(V0)) and np.all(np.isfinite(C))
            and np.all(np.isfinite(mu0)) and np.all(np.isfinite(b))
        )
        return out
    except Exception as exc:
        return {"summary_error": f"{type(exc).__name__}:{str(exc)[:200]}",
                "all_finite": False}


def _penalty_value_grad(x, x0):
    x = np.asarray(x, dtype=np.float64)
    d = x - x0
    val = float(PENALTY_BASE + float(np.sum(d * d)))
    grad = 2.0 * d
    return val, grad


def _penalty_gradient_check(x0):
    """Central finite-difference check of target and analytic 2*(x-x0).

    Uses a half-unit inward perturbation for legibility against float64
    resolution at the 1e12 penalty base, and reports the finite-difference
    step, absolute/relative errors, and explicit pass criterion.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    n = x0.size
    direction = np.where(x0 >= 0.0, -0.5, 0.5).astype(np.float64)
    # Keep the test point inside the raw [-40,40] coordinate domain where
    # possible without using optimizer state.
    x_test = np.clip(x0 + direction, -39.0, 39.0)
    eps = 0.5
    fd = np.empty(n, dtype=np.float64)
    for i in range(n):
        xp = x_test.copy()
        xm = x_test.copy()
        xp[i] += eps
        xm[i] -= eps
        vp, _ = _penalty_value_grad(xp, x0)
        vm, _ = _penalty_value_grad(xm, x0)
        fd[i] = (vp - vm) / (2.0 * eps)
    _, analytic = _penalty_value_grad(x_test, x0)
    diff = fd - analytic
    max_abs = float(np.max(np.abs(diff)))
    l2 = float(np.linalg.norm(diff))
    rel = float(l2 / max(float(np.linalg.norm(analytic)), 1e-300))
    all_finite = bool(R.all_finite([x0, x_test, fd, analytic, diff,
                                    max_abs, l2, rel]))
    passed = bool(all_finite and max_abs <= 5e-3 and rel <= 1e-3)
    return {
        "definition": (
            "central finite difference of target=1e12+sum((x-x0)^2) "
            "vs analytic penalty gradient 2*(x-x0)"
        ),
        "formula": "target=1e12+sum((x-x0)^2); grad=2*(x-x0)",
        "test_point_rule": (
            "x_test=clip(x0+sign_inward*0.5,-39,39); eps=0.5; "
            "checked per coordinate"
        ),
        "eps": float(eps),
        "dim": int(n),
        "analytic_grad_norm": R.sf(np.linalg.norm(analytic)),
        "fd_grad_norm": R.sf(np.linalg.norm(fd)),
        "max_abs_err": R.sf(max_abs),
        "l2_err": R.sf(l2),
        "rel_l2_err": R.sf(rel),
        "abs_tol": 5e-3,
        "rel_tol": 1e-3,
        "pass": passed,
        "penalty_gradient_consistent": passed,
        "all_finite": all_finite,
    }


def _b3_compare(ref_cfg, result, arm, config):
    if not isinstance(ref_cfg, dict):
        return {
            "b3_config_present": False,
            "reference_path": None,
            "all_finite": False,
            "complete": False,
        }
    ro = ref_cfg.get("optimization") or {}
    ref_F0 = ref_cfg.get("F_x0")
    ref_Fb = ref_cfg.get("F_x_best")
    ref_dF = ref_cfg.get("delta_F_best_minus_x0")
    st_F0 = result.get("F_x0")
    st_Fb = result.get("F_final")
    st_dF = result.get("delta_F_best_minus_x0")
    def _d(a, b):
        if a is None or b is None:
            return None
        try:
            v = float(a) - float(b)
        except Exception:
            return None
        return v if math.isfinite(v) else None
    comp = {
        "b3_config_present": True,
        "b3_arm": ref_cfg.get("arm", arm),
        "b3_config": ref_cfg.get("config", config),
        "b3_F_x0": ref_F0,
        "b3_F_x_best": ref_Fb,
        "b3_F_final": ref_cfg.get("F_final"),
        "b3_delta_F_best_minus_x0": ref_dF,
        "b3_nit": ro.get("nit"),
        "b3_nfev": ro.get("nfev"),
        "b3_njev": ro.get("njev"),
        "b3_status": ro.get("status"),
        "b3_message": ro.get("message"),
        "b3_success": ro.get("success"),
        "b3_x_best_dist_from_x0": ro.get("x_best_dist_from_x0"),
        "b3_rejected_eval_count": ref_cfg.get("rejected_eval_count"),
        "b3_mode_converged_fraction": ref_cfg.get("mode_converged_fraction"),
        "delta_F_stca_minus_b3": _d(st_dF, ref_dF),
        "F_x0_stca_minus_b3": _d(st_F0, ref_F0),
        "F_final_stca_minus_b3": _d(st_Fb, ref_Fb),
        "x_best_dist_from_b3_note": (
            "B3 reference uses maxiter=5,maxfun=20,maxls=10 and zero "
            "penalty gradient on rejected evals; STCA uses "
            "maxiter=20,maxfun=80,maxls=20 and consistent penalty gradient "
            "2*(x-x0). Budget and penalty-gradient handling differ; no "
            "single-change attribution."
        ),
        "reference_optimization_budget": ro.get("options"),
        "stca_optimization_budget": result.get("optimization", {}).get("options"),
    }
    finite_fields = [
        comp["b3_F_x0"], comp["b3_F_x_best"], comp["b3_F_final"],
        comp["b3_delta_F_best_minus_x0"], comp["b3_x_best_dist_from_x0"],
        comp["b3_mode_converged_fraction"],
        comp["delta_F_stca_minus_b3"], comp["F_x0_stca_minus_b3"],
        comp["F_final_stca_minus_b3"],
    ]
    comp["all_finite"] = bool(
        all(_finite(v) for v in finite_fields[:6])
        and all(_finite(v) for v in finite_fields[6:])
    )
    comp["complete"] = bool(
        comp["b3_config_present"]
        and _finite(comp["b3_F_x0"])
        and _finite(comp["b3_F_x_best"])
        and _finite(comp["b3_delta_F_best_minus_x0"])
        and comp["b3_rejected_eval_count"] is not None
        and _finite(comp["delta_F_stca_minus_b3"])
        and _finite(comp["F_x0_stca_minus_b3"])
        and _finite(comp["F_final_stca_minus_b3"])
    )
    return comp


def _run_stca_config(arm, config, params, rp, old_rp, Y_t, z_strict,
                     bp, opt_cfg):
    t0 = time.time()
    x0, info0 = rp.encode(params)
    x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    x0_old, info_old = old_rp.encode(params)
    x0_old = np.asarray(x0_old, dtype=np.float64).reshape(-1)
    coord_delta = x0 - x0_old
    coordinate = {
        "protocol_c0": R.sf(rp.c0),
        "protocol_cap": R.sf(rp.cap),
        "protocol_floor": R.sf(rp.floor),
        "old_archive_c0": R.sf(old_rp.c0),
        "old_archive_cap": R.sf(old_rp.cap),
        "old_archive_floor": R.sf(old_rp.floor),
        "coordinate_changed": bool(
            abs(rp.c0 - old_rp.c0) > 0.0 or abs(rp.cap - old_rp.cap) > 0.0
            or abs(rp.floor - old_rp.floor) > 0.0
        ),
        "x0_protocol_vs_old_max_abs": R.sf(np.max(np.abs(coord_delta))),
        "x0_protocol_vs_old_l2": R.sf(np.linalg.norm(coord_delta)),
        "x0_protocol_vs_old_differing_entries": int(np.sum(coord_delta != 0.0)),
        "old_encode_info": _json_safe({
            "gauge_t": info_old.get("gauge_t"),
            "encoded_norm_C": info_old.get("encoded_norm_C"),
            "A_sigma": info_old.get("A_sigma"),
            "A_representable": info_old.get("A_representable"),
            "bounds_clipped": info_old.get("bounds_clipped"),
            "all_in_bounds": info_old.get("all_in_bounds"),
            "c0": old_rp.c0,
            "cap": old_rp.cap,
            "floor": old_rp.floor,
        }),
        "note": (
            "Old P0-I/P0-O archive coordinates used c0=2.0, cap=0.995; "
            "STCA/Bridge protocol coordinates use c0=norm(C), cap=0.999, "
            "floor=1e-6. Coordinates changed explicitly; not claimed identical."
        ),
    }
    info0_s = _json_safe(info0)

    counter = {"n": 0}
    rejected = []
    eval_log = []
    callback_penalty = {
        "rejected_callback_count": 0,
        "penalty_target_formula_matches_count": 0,
        "penalty_grad_formula_matches_count": 0,
        "max_penalty_target_formula_abs_err": 0.0,
        "max_penalty_grad_formula_abs_err": 0.0,
        "all_formula_matches": True,
    }

    def register_rejected(ev, source, x, callback_info=None):
        x = np.asarray(x, dtype=np.float64)
        ent = {
            "eval_index": int(ev.get("eval_index", -1)),
            "source": str(source),
            "config": config,
            "arm": arm,
            "stage": ev.get("stage"),
            "raw_stage": ev.get("raw_stage"),
            "reason": ev.get("reason"),
            "detail": str(ev.get("detail", ""))[:500],
            "x": [float(v) for v in x],
            "x_norm": R.sf(np.linalg.norm(x)),
            "x_dist_from_x0": R.sf(np.linalg.norm(x - x0)),
            "params_eigs": _json_safe(ev.get("params_eigs")),
            "mode": _json_safe(ev.get("mode")),
            "nonpd_exact_hessian_involved": bool(
                ev.get("nonpd_exact_hessian_involved", False)),
        }
        if callback_info is not None:
            ent.update(callback_info)
        rejected.append(ent)
        return ent

    # Baseline evaluation at x0 (eval index 0).
    ev0 = B3._eval_point(x0, rp, Y_t, z_strict, config, bp, 0,
                         source="baseline", info=info0)
    counter["n"] = 1
    baseline_stripped = _json_safe(_strip_internal(ev0))
    if not ev0.get("ok", False):
        register_rejected(ev0, "baseline", x0)
    eval_log.append({
        "eval_index": 0,
        "source": "baseline",
        "ok": bool(ev0.get("ok", False)),
        "F": R.sf(ev0.get("F")),
        "target": R.sf(ev0.get("target")),
        "stage": ev0.get("stage"),
        "reason": ev0.get("reason"),
        "mode_gz_inf": R.sf(ev0.get("mode_gz_inf")),
        "mode_converged": ev0.get("mode_converged"),
        "mode_iters": ev0.get("mode_iters"),
        "x_dist_from_x0": 0.0,
        "rejected": bool(not ev0.get("ok", False)),
    })

    def fun(x):
        xin = np.asarray(x, dtype=np.float64).reshape(-1)
        idx = counter["n"]
        counter["n"] += 1
        ev = None
        ok = False
        try:
            ev = B3._eval_point(xin, rp, Y_t, z_strict, config, bp, idx,
                                source="optimizer")
            ok = bool(ev.get("ok", False))
        except Exception as exc:
            ev = {
                "eval_index": idx,
                "ok": False,
                "rejected": True,
                "stage": "exception",
                "raw_stage": "exception",
                "reason": "exception",
                "detail": f"{type(exc).__name__}:{str(exc)[:300]}",
            }
        if ok:
            try:
                target = float(ev["_target"])
                grad = np.asarray(ev["_grad_x"], dtype=np.float64).reshape(-1)
            except Exception:
                ok = False
            else:
                if not (math.isfinite(target) and np.all(np.isfinite(grad))):
                    ok = False
        if ok:
            eval_log.append({
                "eval_index": int(idx),
                "source": "optimizer",
                "ok": True,
                "F": R.sf(ev.get("F")),
                "target": R.sf(ev.get("target")),
                "stage": ev.get("stage"),
                "reason": ev.get("reason"),
                "mode_gz_inf": R.sf(ev.get("mode_gz_inf")),
                "mode_converged": ev.get("mode_converged"),
                "mode_iters": ev.get("mode_iters"),
                "x_dist_from_x0": R.sf(np.linalg.norm(xin - x0)),
                "rejected": False,
                "grad_norm": R.sf(np.linalg.norm(grad)),
            })
            return target, grad

        # Consistent penalty on every rejected / unusable evaluation.
        pen_t, pen_g = _penalty_value_grad(xin, x0)
        if not (math.isfinite(pen_t) and np.all(np.isfinite(pen_g))):
            pen_t = PENALTY_BASE
            pen_g = np.zeros_like(xin)
        expected_t, expected_g = _penalty_value_grad(xin, x0)
        t_err = abs(pen_t - expected_t)
        g_err = float(np.max(np.abs(pen_g - expected_g)))
        callback_penalty["rejected_callback_count"] += 1
        if t_err == 0.0:
            callback_penalty["penalty_target_formula_matches_count"] += 1
        if g_err == 0.0:
            callback_penalty["penalty_grad_formula_matches_count"] += 1
        callback_penalty["max_penalty_target_formula_abs_err"] = max(
            callback_penalty["max_penalty_target_formula_abs_err"], float(t_err))
        callback_penalty["max_penalty_grad_formula_abs_err"] = max(
            callback_penalty["max_penalty_grad_formula_abs_err"], float(g_err))
        if t_err != 0.0 or g_err != 0.0:
            callback_penalty["all_formula_matches"] = False
        cb_info = {
            "callback_penalty_target": R.sf(pen_t),
            "callback_penalty_grad_norm": R.sf(np.linalg.norm(pen_g)),
            "callback_penalty_grad_inf": R.sf(np.max(np.abs(pen_g))),
            "callback_penalty_gradient_consistent": True,
            "callback_penalty_formula": "1e12+sum((x-x0)^2); grad=2*(x-x0)",
        }
        register_rejected(ev, "optimizer", xin, callback_info=cb_info)
        eval_log.append({
            "eval_index": int(idx),
            "source": "optimizer",
            "ok": False,
            "F": R.sf(ev.get("F")),
            "target": R.sf(pen_t),
            "stage": ev.get("stage"),
            "reason": ev.get("reason"),
            "mode_gz_inf": R.sf(ev.get("mode_gz_inf")),
            "mode_converged": False,
            "mode_iters": ev.get("mode_iters"),
            "x_dist_from_x0": R.sf(np.linalg.norm(xin - x0)),
            "rejected": True,
            "penalty_target": R.sf(pen_t),
            "penalty_grad_norm": R.sf(np.linalg.norm(pen_g)),
            "penalty_gradient_consistent": True,
        })
        return float(pen_t), np.asarray(pen_g, dtype=np.float64)

    lb = opt_cfg["lbfgsb"]
    options = {
        "maxiter": int(lb["maxiter"]),
        "maxfun": int(lb["maxfun"]),
        "maxls": int(lb["maxls"]),
        "ftol": float(lb["ftol"]),
        "gtol": float(lb["gtol"]),
        "maxcor": int(lb["maxcor"]),
    }
    opt_err = None
    try:
        res = minimize(
            fun, x0, method="L-BFGS-B", jac=True,
            bounds=[(float(lo), float(hi)) for lo, hi in zip(rp.low, rp.high)],
            options=options,
        )
        x_best = np.asarray(res.x, dtype=np.float64).reshape(-1)
    except Exception as exc:
        res = None
        x_best = x0.copy()
        opt_err = f"{type(exc).__name__}:{str(exc)[:300]}"

    try:
        params_best = {k: np.asarray(v, dtype=np.float64)
                       for k, v in rp.decode(x_best).items()}
        x_best_re, info_best = rp.encode(params_best)
        roundtrip = float(np.max(np.abs(np.asarray(x_best_re) - x_best)))
        encode_best_ok = True
        info_best_s = _json_safe(info_best)
        params_best_s = _params_summary(params_best)
    except Exception as exc:
        params_best = {}
        info_best_s = {"encode_error": f"{type(exc).__name__}:{str(exc)[:200]}"}
        roundtrip = None
        encode_best_ok = False
        params_best_s = {
            "summary_error": f"{type(exc).__name__}:{str(exc)[:200]}",
            "all_finite": False,
        }

    # Final diagnostic evaluation at x_best (not part of optimizer calls).
    idx_best = counter["n"]
    counter["n"] += 1
    evb = B3._eval_point(
        x_best, rp, Y_t, z_strict, config, bp, idx_best,
        source="best_eval",
        info=info_best if encode_best_ok else None,
    )
    best_stripped = _json_safe(_strip_internal(evb))
    if not evb.get("ok", False):
        register_rejected(evb, "best_eval", x_best)
    eval_log.append({
        "eval_index": int(idx_best),
        "source": "best_eval",
        "ok": bool(evb.get("ok", False)),
        "F": R.sf(evb.get("F")),
        "target": R.sf(evb.get("target")),
        "stage": evb.get("stage"),
        "reason": evb.get("reason"),
        "mode_gz_inf": R.sf(evb.get("mode_gz_inf")),
        "mode_converged": evb.get("mode_converged"),
        "mode_iters": evb.get("mode_iters"),
        "x_dist_from_x0": R.sf(np.linalg.norm(x_best - x0)),
        "rejected": bool(not evb.get("ok", False)),
    })

    ev0_ok = bool(ev0.get("ok", False))
    evb_ok = bool(evb.get("ok", False))
    F0 = baseline_stripped.get("F") if ev0_ok else None
    Fb = best_stripped.get("F") if evb_ok else None
    deltaF = None
    if _finite(F0) and _finite(Fb):
        deltaF = float(Fb) - float(F0)
        if not math.isfinite(deltaF):
            deltaF = None
    opt_log = [e for e in eval_log if e["source"] == "optimizer"]
    opt_ok = [e for e in opt_log if e.get("ok")]
    mode_conv_count = sum(1 for e in opt_log if e.get("mode_converged") is True)
    mode_conv_fraction = (float(mode_conv_count) / float(len(opt_log))
                          if opt_log else 0.0)
    mode_conv_fraction_ok = (
        float(sum(1 for e in opt_ok if e.get("mode_converged") is True))
        / float(len(opt_ok)) if opt_ok else 0.0
    )
    rejected_optimizer = [r for r in rejected if r["source"] == "optimizer"]
    rejected_by_stage = {}
    rejected_by_reason = {}
    for r in rejected_optimizer:
        st = str(r.get("stage"))
        rs = str(r.get("reason"))
        rejected_by_stage[st] = rejected_by_stage.get(st, 0) + 1
        rejected_by_reason[rs] = rejected_by_reason.get(rs, 0) + 1
    optimization = {
        "method": "L-BFGS-B",
        "objective_to_minimize": "target=-F",
        "jac": True,
        "fresh_mode_each_eval": True,
        "bounds": "STCA RawParam bounds",
        "options": options,
        "bounds_ok": bool(np.all(x0 >= rp.low) and np.all(x0 <= rp.high)),
        "function_calls_total": int(counter["n"]),
        "nit": int(res.nit) if res is not None else None,
        "nfev": int(res.nfev) if res is not None else None,
        "njev": (int(res.njev) if (res is not None
                                   and getattr(res, "njev", None) is not None)
                 else None),
        "status": int(res.status) if res is not None else None,
        "message": str(res.message) if res is not None else opt_err,
        "success": bool(res.success) if res is not None else False,
        "fun": R.sf(res.fun) if res is not None else None,
        "x_best_norm": R.sf(np.linalg.norm(x_best)),
        "x_best_dist_from_x0": R.sf(np.linalg.norm(x_best - x0)),
        "x_best_min": R.sf(np.min(x_best)),
        "x_best_max": R.sf(np.max(x_best)),
        "x_best_in_bounds": bool(
            np.all(x_best >= rp.low) and np.all(x_best <= rp.high)),
        "x_best_roundtrip_encode_max_abs": R.sf(roundtrip),
        "x_best_encode_roundtrip_ok": bool(encode_best_ok),
        "x_best_encode_info": info_best_s,
        "params_at_x_best": params_best_s,
        "mode_converged_fraction": R.sf(mode_conv_fraction),
        "mode_converged_fraction_definition": (
            "mode_converged true count / all optimizer-call evaluations "
            "(rejected evaluations count as not converged)"
        ),
        "mode_converged_fraction_ok_evals": R.sf(mode_conv_fraction_ok),
        "mode_converged_count": int(mode_conv_count),
        "optimizer_eval_count": int(len(opt_log)),
        "optimizer_ok_eval_count": int(len(opt_ok)),
        "F_final": R.sf(Fb),
        "F_x0": R.sf(F0),
        "delta_F_best_minus_x0": R.sf(deltaF),
    }
    mode_solver_name = "fisher" if config[0] == "F" else "exact"
    laplace_corr_name = "fisher" if config[2] == "F" else "exact"
    result = {
        "arm": arm,
        "config": config,
        "mode_solver": mode_solver_name,
        "laplace_correction": laplace_corr_name,
        "axis_interpretation": (
            f"mode={mode_solver_name}, correction={laplace_corr_name}"
        ),
        "model": "E1",
        "baseline": baseline_stripped,
        "best": best_stripped,
        "x_best": [float(v) for v in x_best],
        "x_best_norm": R.sf(np.linalg.norm(x_best)),
        "x_best_dist_from_x0": R.sf(np.linalg.norm(x_best - x0)),
        "F_x0": R.sf(F0),
        "F_x_best": R.sf(Fb),
        "F_final": R.sf(Fb),
        "delta_F_best_minus_x0": R.sf(deltaF),
        "delta_F_note": (
            "F(x_best)-F(x0); negative means better (higher F) after the "
            "fixed STCA budget; no superiority claim beyond recorded numbers."
        ),
        "optimization": optimization,
        "encode_info": {"x0": info0_s, "x_best": info_best_s},
        "raw_param_coordinate_change": coordinate,
        "raw_bounds": {
            "low": [float(v) for v in rp.low],
            "high": [float(v) for v in rp.high],
            "x0_in_bounds": bool(
                np.all(x0 >= rp.low) and np.all(x0 <= rp.high)),
            "x_best_in_bounds": optimization["x_best_in_bounds"],
        },
        "rejected_eval_count": int(len(rejected)),
        "rejected_optimizer_eval_count": int(len(rejected_optimizer)),
        "rejected_by_stage_optimizer": rejected_by_stage,
        "rejected_by_reason_optimizer": rejected_by_reason,
        "rejected_evals": _json_safe(rejected),
        "eval_log": _json_safe(eval_log),
        "penalty_gradient_policy": {
            "target_formula": "1e12+sum((x-x0)^2)",
            "gradient_formula": "2*(x-x0)",
            "penalty_gradient_consistent": True,
            "old_b3_defect": (
                "B3 _run_config returned a zero gradient on rejected "
                "optimizer evaluations while returning target="
                "1e12+sum((x-x0)^2); STCA returns the consistent gradient "
                "2*(x-x0) on every rejected evaluation."
            ),
            "callback_check": _json_safe(callback_penalty),
        },
        "no_hessian_jitter": True,
        "fisher_exact_separate": True,
        "f_e_candidate_separate": True,
        "seconds": None,
    }
    callback_ok = bool(
        callback_penalty["rejected_callback_count"] == len(rejected_optimizer)
        and callback_penalty["all_formula_matches"]
        and callback_penalty["penalty_target_formula_matches_count"]
        == callback_penalty["rejected_callback_count"]
        and callback_penalty["penalty_grad_formula_matches_count"]
        == callback_penalty["rejected_callback_count"]
    )
    result["penalty_gradient_policy"]["callback_check"]["all_ok"] = callback_ok
    all_finite = bool(
        res is not None and opt_err is None
        and ev0_ok and evb_ok
        and _finite(F0) and _finite(Fb) and _finite(deltaF)
        and _finite(optimization["fun"])
        and _finite(optimization["x_best_norm"])
        and _finite(optimization["x_best_dist_from_x0"])
        and _finite(optimization["mode_converged_fraction"])
        and _finite(optimization["mode_converged_fraction_ok_evals"])
        and _finite(optimization["x_best_roundtrip_encode_max_abs"])
        and bool(params_best_s.get("all_finite", False))
        and bool(optimization["x_best_encode_roundtrip_ok"])
        and _finite(params_best_s.get("Q_min_eig"))
        and _finite(params_best_s.get("V0_min_eig"))
        and _finite(params_best_s.get("C_frob"))
        and _finite(params_best_s.get("b_max_abs"))
        and callback_ok
        and all(r_.get("callback_penalty_gradient_consistent") is True
                for r_ in rejected_optimizer)
    )
    result["all_finite"] = all_finite
    result["seconds"] = round(time.time() - t0, 3)
    return result


def run_p1o(protocol: dict, quick: bool = False) -> dict:
    t_all = time.time()
    opt_cfg = protocol["optimizer"]
    common = protocol["common"]
    animal = str(opt_cfg["animal"])
    arms = list(opt_cfg["arms"])
    configs = list(opt_cfg["configs"])
    if quick:
        arms = arms[:1]
        configs = configs[:1]
    bp = B.bridge_protocol_context()[0]
    src = B3._load_sources(bp)
    source_checks = {
        "animal": src.get("animal"),
        "Yfit_shape": src.get("Yfit_shape"),
        "Yfit_raw_sha_ok": bool(src.get("Yfit_raw_sha_ok")),
        "counts_cache_sha_ok": bool(src.get("counts_cache_sha_ok")),
        "p0i_readonly_ok": bool(src.get("p0i_readonly_ok")),
        "p0o_readonly_ok": bool(src.get("p0o_readonly_ok")),
        "strict_z_sha_ok": src.get("strict_z_sha_ok"),
        "strict_z_shapes": src.get("strict_z_shapes"),
        "p0i_path": src.get("p0i_path"),
        "p0o_path": src.get("p0o_path"),
        "p0i_sha256": src.get("p0i_sha256"),
        "p0o_sha256": src.get("p0o_sha256"),
        "counts_cache_sha256": src.get("counts_cache_sha256"),
        "Yfit_raw_sha256": src.get("Yfit_raw_sha256"),
    }
    source_checks["all_ok"] = bool(
        source_checks["animal"] == animal
        and source_checks["Yfit_raw_sha_ok"]
        and source_checks["counts_cache_sha_ok"]
        and source_checks["p0i_readonly_ok"]
        and source_checks["p0o_readonly_ok"]
        and all(bool(v) for v in (source_checks["strict_z_sha_ok"] or {}).values())
    )
    Y_t = torch.as_tensor(np.asarray(src["Yfit"], dtype=np.float64),
                          dtype=torch.float64)
    b3_ref = R.b3_readonly_reference(common["b3_score"])
    penalty_check = {
        "pass": False,
        "penalty_gradient_consistent": False,
        "all_finite": False,
    }
    results = {}
    arm_params_norm = {}
    for arm in arms:
        if arm not in src["p0i"].get("arms", {}):
            results[arm] = {"arm": arm, "error": "arm_missing_in_p0i"}
            continue
        params = {k: np.asarray(v, dtype=np.float64)
                  for k, v in src["p0i"]["arms"][arm]["params"].items()}
        c_norm = float(np.linalg.norm(params["C"]))
        rp = P.RawParam(
            k=int(bp["b3"]["k"]), n=int(bp["b3"]["n_obs"]),
            c0=c_norm, cap=float(opt_cfg["raw_param"]["cap"]),
            floor=float(bp["b3"]["raw_param"]["floor"]),
            raw_bounds=tuple(bp["b3"]["raw_param"]["raw_bounds"]),
            diag_bounds=tuple(bp["b3"]["raw_param"]["diag_bounds"]),
        )
        old_rp = P.RawParam(
            k=int(bp["b3"]["k"]), n=int(bp["b3"]["n_obs"]),
            c0=float(opt_cfg["old_raw_param"]["c0"]),
            cap=float(opt_cfg["old_raw_param"]["cap"]),
            floor=1e-6,
        )
        x0_arm, info0_arm = rp.encode(params)
        if arm == arms[0]:
            penalty_check = _penalty_gradient_check(x0_arm)
        c0_b3 = (bp["b3"].get("raw_param", {}).get("c0")
                 if isinstance(bp["b3"].get("raw_param", {}).get("c0"), dict)
                 else {})
        arm_params_norm[arm] = {
            "c0_norm_C": R.sf(c_norm),
            "c0_protocol_b3": R.sf(c0_b3.get(arm)),
            "c0_matches_b3_protocol": bool(
                _finite(c0_b3.get(arm))
                and abs(float(c0_b3[arm]) - c_norm) <= 1e-10
            ),
            "cap": float(rp.cap),
            "floor": float(rp.floor),
            "dim": int(rp.dim),
            "x0_encode_info": _json_safe({
                k: info0_arm.get(k) for k in (
                    "gauge_t", "encoded_norm_C", "A_sigma",
                    "A_representable", "bounds_clipped", "all_in_bounds",
                )
            }),
        }
        z_strict = np.asarray(src["strict_z"][arm], dtype=np.float64)
        for config in configs:
            if config not in ("F-E", "E-E"):
                # STCA protocol only requires F-E/E-E; reject unsupported
                # labels explicitly rather than silently relabeling.
                results.setdefault(arm, {})[config] = {
                    "arm": arm, "config": config,
                    "error": "unsupported_config",
                }
                continue
            rec = _run_stca_config(
                arm, config, params, rp, old_rp, Y_t, z_strict, bp, opt_cfg)
            ref_arm = (b3_ref.get("arms") or {}).get(arm, {})
            ref_cfg = (ref_arm.get("configs") or {}).get(config)
            cmp_ = _b3_compare(ref_cfg, rec, arm, config)
            cmp_["reference_path"] = b3_ref.get("path")
            cmp_["reference_sha256"] = b3_ref.get("sha256")
            cmp_["reference_all_finite"] = b3_ref.get("all_finite")
            cmp_["reference_gates"] = b3_ref.get("gates")
            rec["b3_comparison"] = cmp_
            results.setdefault(arm, {})[config] = rec
    expected_pairs = [
        (a, c) for a in opt_cfg["arms"] for c in opt_cfg["configs"]
    ]
    all_configs_complete = True
    all_configs_finite = True
    all_b3_complete = True
    all_b3_finite = True
    for arm, config in expected_pairs:
        rec = (results.get(arm) or {}).get(config)
        if not isinstance(rec, dict) or "error" in rec:
            all_configs_complete = False
            all_configs_finite = False
            all_b3_complete = False
            all_b3_finite = False
            continue
        if not bool(rec.get("all_finite", False)):
            all_configs_finite = False
        cmp_ = rec.get("b3_comparison") or {}
        if not bool(cmp_.get("complete", False)):
            all_b3_complete = False
        if not bool(cmp_.get("all_finite", False)):
            all_b3_finite = False
    convergence_audit = _convergence_audit_p1o(
        results, expected_pairs, opt_cfg)
    quick_incomplete = bool(
        quick and (len(arms) != len(opt_cfg["arms"])
                   or len(configs) != len(opt_cfg["configs"]))
    )
    gate_checks = {
        "source_integrity_ok": bool(source_checks["all_ok"]),
        "penalty_gradient_check_pass": bool(penalty_check.get("pass", False)),
        "penalty_gradient_consistent": bool(
            penalty_check.get("penalty_gradient_consistent", False)),
        "all_arms_configs_complete": bool(all_configs_complete),
        "all_configs_finite": bool(all_configs_finite),
        "b3_comparison_complete": bool(all_b3_complete),
        "b3_comparison_finite": bool(all_b3_finite),
        "configs_f_e_e_e_e_present": bool(all(
            (results.get(a) or {}).get(c) is not None
            for a in opt_cfg["arms"] for c in ("F-E", "E-E")
        )),
        "convergence_diagnostics_complete_finite": bool(
            convergence_audit["diagnostics_complete_finite"]),
        "no_hessian_jitter": bool(opt_cfg.get("no_hessian_jitter", False)),
        "fisher_exact_separate": bool(
            opt_cfg.get("fisher_exact_separate", False)),
        "f_e_candidate_separate": bool(
            opt_cfg.get("f_e_candidate_separate", False)),
    }
    gate_pass = bool(all(gate_checks.values()) and not quick_incomplete)
    section = {
        "section": "P1-O",
        "definition": (
            "Production L-BFGS-B optimizer in RawParam coordinates with "
            "consistent penalty gradient 2*(x-x0) on rejected evaluations; "
            "F-E and E-E kept separate; B3 four-config read-only comparison."
        ),
        "animal": animal,
        "arms": arms,
        "configs_requested": list(opt_cfg["configs"]),
        "configs_run": configs,
        "quick": bool(quick),
        "model": "E1",
        "source_checks": _json_safe(source_checks),
        "arm_raw_param": _json_safe(arm_params_norm),
        "penalty_gradient_check": _json_safe(penalty_check),
        "penalty_gradient_policy": {
            "target_formula": "1e12+sum((x-x0)^2)",
            "gradient_formula": "2*(x-x0)",
            "penalty_gradient_consistent": bool(
                penalty_check.get("penalty_gradient_consistent", False)),
            "old_b3_defect": (
                "B3 `_run_config` used zero gradient on rejected "
                "optimizer evaluations while its target was "
                "1e12+sum((x-x0)^2). STCA returns 2*(x-x0)."
            ),
        },
        "raw_param_coordinate_change_summary": {
            "protocol": "c0=norm(C), cap=0.999, floor=1e-6",
            "old_archive": "c0=2.0, cap=0.995",
            "coordinates_changed": True,
            "not_claimed_identical": True,
            "no_single_change_attribution": True,
            "b3_protocol_coordinate_change_readonly": b3_ref.get(
                "raw_param_coordinate_change"),
        },
        "b3_reference": _json_safe(b3_ref),
        "convergence_audit": _json_safe(convergence_audit),
        "results": _json_safe(results),
        "gate_checks": gate_checks,
        "gate_pass": gate_pass,
        "gate": "STCA-OPT",
        "all_finite": bool(
            R.all_finite([
                penalty_check.get("max_abs_err"),
                penalty_check.get("rel_l2_err"),
                penalty_check.get("analytic_grad_norm"),
                penalty_check.get("fd_grad_norm"),
            ])
            and all_configs_complete and all_configs_finite
            and all_b3_complete and all_b3_finite
            and bool(convergence_audit["diagnostics_complete_finite"])
            and bool(source_checks["all_ok"])
        ),
        "seconds": round(time.time() - t_all, 3),
    }
    return section


if __name__ == "__main__":
    import json
    p = R.load_protocol()
    out = run_p1o(p, quick=True)
    print(json.dumps({
        "gate_pass": out["gate_pass"],
        "gate_checks": out["gate_checks"],
        "penalty_check": out["penalty_gradient_check"],
        "results": {
            a: {c: {k: r.get(k) for k in (
                "F_x0", "F_final", "delta_F_best_minus_x0",
                "rejected_eval_count", "seconds", "all_finite")}
                for c, r in (recs or {}).items()}
            for a, recs in (out["results"] or {}).items()
        },
        "seconds": out["seconds"],
    }, indent=2))

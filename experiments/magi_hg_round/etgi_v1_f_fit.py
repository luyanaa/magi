#!/usr/bin/env python3
"""ETGI v1 stage F: joint per-animal exploratory fits with canonical gauge.

Implements design rationale 24.  Runs only after the D numerical gate and E
convergence gate pass; otherwise writes an explicit blocked archive.  Each
animal's selected emission model and fixed exp-Poisson baseline are refit on
the 0:440 training window with A, Q, C, b and applicable link/family
parameters free, V0/mu0 fixed at their post-canonicalization E values, and the
canonical gauge enforced.  Fits are research-only single-animal shared-latent
explorations, not evidence of real-panel joint drift.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import nrc_bridge_common as N

SCHEMA = "magi_hg.etgi_v1.f_fit.v1"
MODULE = "etgi_v1_f_fit"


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


def _path_float(x):
    if x is None:
        return None
    return C.safe_float(float(x))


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


def _params_from_json(pj):
    if not isinstance(pj, dict):
        raise ValueError("params JSON object missing")
    out = {}
    for k in ("A", "Q", "V0", "mu0", "C", "b", "r"):
        if k in pj and pj[k] is not None:
            out[k] = np.asarray(pj[k], dtype=np.float64)
    for k in ("gain", "tau"):
        if k in pj and pj[k] is not None:
            out[k] = float(pj[k])
    return out


def _params_finite(p):
    if not isinstance(p, dict) or not p:
        return False
    for v in p.values():
        try:
            a = np.asarray(v, dtype=np.float64)
            if not np.all(np.isfinite(a)):
                return False
        except Exception:
            return False
    return True


def _fit_ok(res, params):
    return bool(
        res.get("final_eval_ok") and res.get("mode_converged")
        and res.get("optimizer_gtol_reached")
        and res.get("projected_grad_inf") is not None
        and np.isfinite(res.get("projected_grad_inf", np.nan))
        and float(res["projected_grad_inf"]) <= C.F_KKT_TOL
        and res.get("all_finite")
        and _params_finite(params)
    )


def _fit_summary(res, runtime):
    return {
        "optimizer_status": res.get("optimizer_status"),
        "optimizer_message": res.get("optimizer_message"),
        "optimizer_reason": res.get("optimizer_reason"),
        "optimizer_nit": res.get("optimizer_nit"),
        "optimizer_nfev": res.get("optimizer_nfev"),
        "optimizer_gtol_reached": bool(res.get("optimizer_gtol_reached", False)),
        "final_eval_ok": bool(res.get("final_eval_ok", False)),
        "mode_converged": bool(res.get("mode_converged", False)),
        "mode_reason": res.get("mode_reason"),
        "mode_iterations": res.get("mode_iterations"),
        "mode_max_grad": _path_float(res.get("mode_max_grad")),
        "objective_final": _path_float(res.get("objective_final")),
        "fun": _path_float(res.get("fun")),
        "projected_grad_inf": _path_float(res.get("projected_grad_inf")),
        "grad_inf": _path_float(res.get("grad_inf")),
        "all_finite": bool(res.get("all_finite", False)),
        "runtime_seconds": C.safe_float(float(runtime)),
        "failure_messages": res.get("failure_messages", [])[:20],
        "n_failure_messages": int(res.get("n_failure_messages", 0)),
    }


def _run_fit(animal, label, params_e, link, family, gain, tau):
    counts = N.load_counts(animal)
    Y = np.asarray(counts["Yprobes"], dtype=np.float64)[:C.T_FIT]
    base = _params_from_json(params_e)
    if link == "gain_softplus":
        base["gain"] = 1.0 if gain is None else float(gain)
    else:
        base.pop("gain", None)
    if link == "exp_linear":
        base["tau"] = 0.0 if tau is None else float(tau)
    else:
        base.pop("tau", None)
    if family != "nb":
        base.pop("r", None)
    fit_flags = {
        "A": True, "Q": True, "V0": False, "mu0": False,
        "C": True, "b": True, "r": family == "nb",
        "gain": link == "gain_softplus", "tau": link == "exp_linear",
    }
    t0 = time.time()
    try:
        spec = L.spec_default(Y, base, family, link, fit_flags,
                              d=C.K_DIM, gauge_mode="canonical")
        problem = L.LaplaceProblem(Y, spec)
        pivot_rows = None if problem.pivot_rows is None else [int(x) for x in problem.pivot_rows]
        raw0 = problem.init_raw(base)
        res = L.fit_laplace(
            problem, raw0=raw0, maxiter=C.F_FIT_MAXITER, ftol=C.F_FIT_FTOL,
            gtol=C.F_FIT_GTOL, memory=C.FIT_LBFGS_MEMORY,
            step_cap=C.FIT_STEP_CAP_RAW,
        )
        runtime = float(time.time() - t0)
        params = res.get("params")
        params_fin = bool(params is not None and _params_finite(params))
        cond_C = None
        rank_C = None
        if params is not None and "C" in params:
            mat = np.asarray(params["C"], dtype=np.float64)
            if np.all(np.isfinite(mat)):
                cond_C = float(np.linalg.cond(mat))
                rank_C = int(np.linalg.matrix_rank(mat))
        fit_ok = bool(_fit_ok(res, params))
        rec = {
            "animal": animal,
            "label": label,
            "link": link,
            "family": family,
            "gain": float(gain) if link == "gain_softplus" else None,
            "tau": float(tau) if link == "exp_linear" else None,
            "fit_flags": fit_flags,
            "gauge_mode": "canonical",
            "pivot_rows": pivot_rows,
            "raw0_finite": bool(np.all(np.isfinite(raw0))),
            "fit": _fit_summary(res, runtime),
            "params_finite": params_fin,
            "C_rank": rank_C,
            "C_condition_number": _path_float(cond_C),
            "C_rank_full": bool(rank_C == C.K_DIM),
            "params": _native({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                               for k, v in (params or {}).items()}) if params is not None else None,
            "fit_ok": fit_ok,
            "error": None,
        }
        return rec
    except Exception as exc:
        runtime = float(time.time() - t0)
        return {
            "animal": animal, "label": label, "link": link, "family": family,
            "gain": float(gain) if link == "gain_softplus" else None,
            "tau": float(tau) if link == "exp_linear" else None,
            "fit_flags": fit_flags, "gauge_mode": "canonical",
            "pivot_rows": None, "raw0_finite": False,
            "fit": {"runtime_seconds": C.safe_float(runtime)},
            "params_finite": False, "C_rank": None,
            "C_condition_number": None, "C_rank_full": False,
            "params": None, "fit_ok": False,
            "error": f"{type(exc).__name__}:{exc}",
        }


def _blocked_document(pctx, blocked_d, blocked_e, blocked_c, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False}
    if blocked_d:
        gates["blocked_by_d_gate"] = True
    if blocked_e:
        gates["blocked_by_e_gate"] = True
    if blocked_c:
        gates["blocked_by_c_gate"] = True
    blocked_by = []
    if blocked_d:
        blocked_by.append("D")
    if blocked_e:
        blocked_by.append("E")
    if blocked_c:
        blocked_by.append("C")
    doc.update({
        "module": MODULE,
        "command": "formal",
        "blocked_by_d_gate": bool(blocked_d),
        "blocked_by_e_gate": bool(blocked_e),
        "blocked_by_c_gate": bool(blocked_c),
        "blocked_by": blocked_by,
        "blocked_reasons": reasons,
        "fits": [],
        "gates": gates,
        "f_gate": {"pass": False, "gates": gates, "blocked_by": blocked_by},
        "runtime_seconds": 0.0,
        "all_finite": True,
    })
    return _native(doc)


def build_document():
    pctx = C.protocol_context()
    if not pctx["checks"].get("all_ok", False):
        raise RuntimeError(f"ETGI protocol not frozen/valid: {pctx['checks']}")
    t0 = time.time()
    d_doc, d_err = _load_json_if_exists(C.D_PATH)
    e_doc, e_err = _load_json_if_exists(C.E_PATH)
    c_doc, c_err = _load_json_if_exists(C.C_PATH)
    d_ok = bool(d_err is None and _gate_ok(d_doc))
    e_ok = bool(e_err is None and _gate_ok(e_doc))
    c_ok = bool(c_err is None and isinstance(c_doc, dict) and _gate_ok(c_doc))
    if not (d_ok and e_ok and c_ok):
        reasons = []
        if d_err:
            reasons.append(d_err)
        if e_err:
            reasons.append(e_err)
        if c_err:
            reasons.append(c_err)
        if not d_ok:
            reasons.append("d_gate_not_passed")
        if not e_ok:
            reasons.append("e_gate_not_passed")
        if not c_ok:
            reasons.append("c_gate_not_passed")
        return _blocked_document(pctx, not d_ok, not e_ok, not c_ok, reasons)

    selected = c_doc["c1"]["selected_candidate"]
    sel_link = str(selected["link"])
    sel_family = str(selected["family"])
    sel_gain = 1.0 if selected.get("gain") is None else float(selected["gain"])
    sel_tau = 0.0 if selected.get("tau") is None else float(selected["tau"])

    fits = []
    for animal in C.ANIMALS:
        em = e_doc.get("animals", {}).get(animal, {}).get("models", {})
        if "selected" not in em or "baseline_exp_poisson" not in em:
            raise RuntimeError(f"missing E model parameters for {animal}")
        e_sel = em["selected"]["full_fit"]["params"]
        e_base = em["baseline_exp_poisson"]["full_fit"]["params"]
        rec_sel = _run_fit(animal, "selected", e_sel, sel_link, sel_family,
                           sel_gain, sel_tau)
        rec_base = _run_fit(animal, "baseline_exp_poisson", e_base, "exp",
                            "poisson", 1.0, 0.0)
        fits.extend([rec_sel, rec_base])
        print(f"[F] {animal} done fit_ok={rec_sel['fit_ok']}/{rec_base['fit_ok']}", flush=True)

    complete = bool(len(fits) == len(C.ANIMALS) * 2)
    all_ok = bool(complete and all(f["fit_ok"] for f in fits))
    all_finite = bool(complete and all(
        f["params_finite"] and f["fit"].get("all_finite", False) for f in fits))
    rank_ok = bool(all(f["C_rank_full"] for f in fits))
    gates = {
        "complete_12": complete,
        "all_fits_converged_kkt": all_ok,
        "all_finite": all_finite,
        "canonical_rank_full": rank_ok,
    }
    gates["all_ok"] = bool(all(gates.values()))
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    doc.update({
        "blocked_by_d_gate": False,
        "blocked_by_e_gate": False,
        "blocked_by_c_gate": False,
        "blocked_by": [],
        "blocked_reasons": [],
        "module": MODULE,
        "command": "formal",
        "selected_candidate": {
            "config_index": selected.get("config_index"),
            "link": selected.get("link"),
            "gain": selected.get("gain"),
            "tau": selected.get("tau"),
            "family": selected.get("family"),
        },
        "research_note": ("Single-animal shared-latent exploratory fits; "
                          "not real-panel joint drift and not independent cohort replication."),
        "thresholds": {
            "F_FIT_MAXITER": int(C.F_FIT_MAXITER),
            "F_FIT_FTOL": float(C.F_FIT_FTOL),
            "F_FIT_GTOL": float(C.F_FIT_GTOL),
            "F_KKT_TOL": float(C.F_KKT_TOL),
        },
        "fits": fits,
        "gates": gates,
        "f_gate": {"pass": bool(gates["all_ok"]), "gates": gates,
                   "blocked_by": []},
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
        "all_finite": bool(gates["all_ok"] and all_finite),
    })
    doc = _native(doc)
    doc["all_finite"] = bool(doc["all_finite"] and C.all_finite_obj(doc))
    return doc


def cmd_formal():
    doc = build_document()
    C.write_json(C.F_PATH, doc)
    print(f"WROTE {C.F_PATH} gates={doc['gates']} runtime={doc['runtime_seconds']:.2f}s")
    if not doc["gates"]["all_ok"]:
        print("F_GATE_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["formal"])
    args = ap.parse_args()
    if args.command == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()

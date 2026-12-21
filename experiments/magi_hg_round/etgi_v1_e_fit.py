#!/usr/bin/env python3
"""ETGI v1 stage E: exploratory per-animal encoder/decoder fits.

Implements the frozen E semantics from design rationale 23.  Only after the D
numerical gate passes are substantive fits run; otherwise an explicit blocked
archive is written.  Fits use the fixed archived latent dynamics and the
selected C1 emission family/link features, with restart selection on an
independent validation Laplace objective.  Test-window observations are only
summarized, never used for fitting or selection.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import nrc_bridge_common as N
from experiments.magi_hg_round import stca_v1_p0 as P0

SCHEMA = "magi_hg.etgi_v1.e_fit.v1"
MODULE = "etgi_v1_e_fit"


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


def _params_native(p):
    out = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            out[k] = _native(v)
        else:
            out[k] = _native(v)
    return out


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
    return bool(gates.get("all_ok") is True and all(
        v is not False for v in gates.values()))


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


def _fit_ok(res, params):
    return bool(
        res.get("final_eval_ok") and res.get("mode_converged")
        and res.get("optimizer_gtol_reached")
        and res.get("projected_grad_inf") is not None
        and np.isfinite(res.get("projected_grad_inf", np.nan))
        and float(res["projected_grad_inf"]) <= C.E_KKT_TOL
        and res.get("all_finite")
        and _params_finite(params)
    )


def _validation_objective(Y_val, base, family, link, d):
    """Independent fixed-parameter Laplace NLL on the validation split."""
    try:
        fit_flags = {k: False for k in ("A", "Q", "V0", "mu0", "C", "b", "r", "gain", "tau")}
        spec = L.spec_default(Y_val, base, family, link, fit_flags,
                              d=int(d), gauge_mode="free")
        problem = L.LaplaceProblem(Y_val, spec)
        fun, _grad, ctx = problem.objective_grad_fresh(np.zeros(0, dtype=np.float64))
        info = ctx.get("mode_info") if isinstance(ctx, dict) else None
        finite = bool(fun is not None and np.isfinite(fun))
        converged = bool(isinstance(info, dict) and info.get("converged") is True)
        ok = bool(finite and converged)
        return {
            "ok": ok,
            "objective": _path_float(fun if finite else None),
            "finite": finite,
            "mode_converged": converged,
            "mode_info": _native(info) if isinstance(info, dict) else None,
        }
    except Exception as exc:
        return {
            "ok": False, "objective": None, "finite": False,
            "mode_converged": False, "mode_info": None,
            "error": f"{type(exc).__name__}:{exc}",
        }


def _observed_test_summary(Y_test):
    out = {"T": int(Y_test.shape[0]), "m": int(Y_test.shape[1]), "probes": {}}
    all_fin = True
    for ui in range(Y_test.shape[1]):
        y = np.asarray(Y_test[:, ui], dtype=np.float64)
        mean = float(np.mean(y))
        var0 = float(np.var(y, ddof=0))
        var1 = float(np.var(y, ddof=1)) if y.size > 1 else None
        rec = {
            "probe": int(C.PROBES[ui]),
            "mean": _path_float(mean),
            "var_ddof0": _path_float(var0),
            "var_ddof1": _path_float(var1),
            "min": _path_float(float(np.min(y))),
            "max": _path_float(float(np.max(y))),
        }
        all_fin = all_fin and C.all_finite_obj(rec)
        out["probes"][str(int(C.PROBES[ui]))] = rec
    out["all_finite"] = bool(all_fin)
    return out


def _run_animal(animal, selected, pctx):
    old, old_path = P0._load_old_cell(animal)
    op = old["params"]
    counts = N.load_counts(animal)
    Yfull = np.asarray(counts["Yprobes"], dtype=np.float64)
    Y = Yfull[:C.T_FIT]
    Y_sel = Y[C.E_SELECT_SPLIT[0]:C.E_SELECT_SPLIT[1]]
    Y_val = Y[C.E_VAL_SPLIT[0]:C.E_VAL_SPLIT[1]]
    Y_full = Y[C.E_FULL_SPLIT[0]:C.E_FULL_SPLIT[1]]
    Y_test = Yfull[C.T_FIT:C.TOTAL_BINS]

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

    sel_link = str(selected["link"])
    sel_family = str(selected["family"])
    sel_gain = 1.0 if selected.get("gain") is None else float(selected["gain"])
    sel_tau = 0.0 if selected.get("tau") is None else float(selected["tau"])
    r_init = None
    if sel_family == "nb":
        r_init = []
        for ui in range(C.N_OBS):
            u = next((x for x in selected["units"]
                      if x["animal"] == animal and int(x["probe_index"]) == ui), None)
            if u is None or u.get("r") is None or not np.isfinite(float(u["r"])):
                raise ValueError(f"missing C1 selected r for {animal} probe index {ui}")
            r_init.append(float(np.clip(float(u["r"]),
                                        C.PARAM_R_BOUNDS[0], C.PARAM_R_BOUNDS[1])))
        r_init = np.asarray(r_init, dtype=np.float64)

    models_spec = [
        ("selected", "selected", sel_link, sel_family, sel_gain, sel_tau, r_init),
        ("baseline_exp_poisson", "baseline", "exp", "poisson", 1.0, 0.0, None),
    ]
    animal_doc = {
        "animal": animal,
        "old_cell_path": str(old_path),
        "split_shapes": {
            "select": [int(Y_sel.shape[0]), int(Y_sel.shape[1])],
            "val": [int(Y_val.shape[0]), int(Y_val.shape[1])],
            "full": [int(Y_full.shape[0]), int(Y_full.shape[1])],
            "test": [int(Y_test.shape[0]), int(Y_test.shape[1])],
        },
        "test_used_for_selection": False,
        "test_observation_summary": _observed_test_summary(Y_test),
        "models": {},
        "all_finite": True,
    }
    for label, seed_label, link, family, gain, tau, rvec in models_spec:
        base = {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": W0, "b": a0}
        if rvec is not None:
            base["r"] = np.asarray(rvec, dtype=np.float64).copy()
        if link == "gain_softplus":
            base["gain"] = float(gain)
        if link == "exp_linear":
            base["tau"] = float(tau)
        fit_flags = {
            "A": False, "Q": False, "V0": False, "mu0": False,
            "C": True, "b": True, "r": family == "nb",
            "gain": link == "gain_softplus", "tau": link == "exp_linear",
        }
        spec_sel = L.spec_default(Y_sel, base, family, link, fit_flags,
                                  d=C.K_DIM, gauge_mode="free")
        prob_sel = L.LaplaceProblem(Y_sel, spec_sel)
        lo = prob_sel.raw_bounds[:, 0]
        hi = prob_sel.raw_bounds[:, 1]
        raw0 = np.clip(prob_sel.init_raw(base), lo, hi)
        restarts = []
        for r_idx in range(int(C.E_RESTARTS)):
            if r_idx == 0:
                raw_start = raw0.copy()
            else:
                rng = np.random.default_rng(C.etgi_seed(
                    C.E_RESTART_SEED_PREFIX, animal, seed_label, int(r_idx)))
                g = rng.standard_normal(raw0.shape)
                raw_start = np.clip(
                    raw0 + float(C.E_RESTART_PERTURB) * (hi - lo) * g, lo, hi)
            t0 = time.time()
            res_sel = L.fit_laplace(
                prob_sel, raw0=raw_start, maxiter=C.E_FIT_MAXITER,
                ftol=C.E_FIT_FTOL, gtol=C.E_FIT_GTOL,
                memory=C.FIT_LBFGS_MEMORY, step_cap=C.FIT_STEP_CAP_RAW,
            )
            rt = float(time.time() - t0)
            params_sel = res_sel.get("params")
            val = _validation_objective(Y_val, params_sel, family, link, C.K_DIM) \
                if params_sel is not None and _params_finite(params_sel) else {
                    "ok": False, "objective": None, "finite": False,
                    "mode_converged": False, "mode_info": None,
                    "error": "selection_fit_params_unavailable",
                }
            restarts.append({
                "restart_index": int(r_idx),
                "raw_start_finite": bool(np.all(np.isfinite(raw_start))),
                "fit": _fit_summary(res_sel, rt),
                "fit_params_finite": bool(params_sel is not None and _params_finite(params_sel)),
                "validation": val,
                "raw_final_finite": bool(
                    res_sel.get("raw_final") is not None
                    and np.all(np.isfinite(np.asarray(res_sel["raw_final"], dtype=np.float64)))),
            })
            # Keep raw/params only transiently for the selected restart.
            restarts[-1]["_raw"] = res_sel.get("raw_final")
            restarts[-1]["_params"] = params_sel
        valid = [r for r in restarts if r["validation"].get("ok") is True]
        selection_ok = bool(len(valid) > 0)
        selected_restart = None
        if selection_ok:
            best = min(valid, key=lambda r: (float(r["validation"]["objective"]),
                                             int(r["restart_index"])))
            selected_restart = best
        selected_idx = None if selected_restart is None else int(selected_restart["restart_index"])
        selection_rec = {
            "selection_ok": selection_ok,
            "selected_restart_index": selected_idx,
            "selection_rule": "minimum validation fixed-parameter Laplace NLL; strict <; tie smaller restart index",
            "restarts": [{k: v for k, v in r.items() if not k.startswith("_")}
                         for r in restarts],
        }
        full_fit_rec = {"ok": False, "params": None}
        if selected_restart is not None and selected_restart.get("_raw") is not None:
            spec_full = L.spec_default(Y_full, base, family, link, fit_flags,
                                       d=C.K_DIM, gauge_mode="free")
            prob_full = L.LaplaceProblem(Y_full, spec_full)
            lo_full = prob_full.raw_bounds[:, 0]
            hi_full = prob_full.raw_bounds[:, 1]
            raw_init_full = np.asarray(selected_restart["_raw"], dtype=np.float64)
            raw_init_full = np.clip(raw_init_full, lo_full, hi_full)
            t0 = time.time()
            res_full = L.fit_laplace(
                prob_full, raw0=raw_init_full, maxiter=C.E_FIT_MAXITER,
                ftol=C.E_FIT_FTOL, gtol=C.E_FIT_GTOL,
                memory=C.FIT_LBFGS_MEMORY, step_cap=C.FIT_STEP_CAP_RAW,
            )
            rt_full = float(time.time() - t0)
            params_full = res_full.get("params")
            fit_ok = _fit_ok(res_full, params_full)
            full_fit_rec = {
                "ok": bool(fit_ok),
                "fit": _fit_summary(res_full, rt_full),
                "params_finite": bool(params_full is not None and _params_finite(params_full)),
                "params": _params_native(params_full) if params_full is not None else None,
                "raw_final_finite": bool(
                    res_full.get("raw_final") is not None
                    and np.all(np.isfinite(np.asarray(res_full["raw_final"], dtype=np.float64)))),
            }
        else:
            full_fit_rec["error"] = "no_valid_selected_restart"
        model_rec = {
            "label": label,
            "seed_model_label": seed_label,
            "link": link,
            "family": family,
            "gain": float(gain) if link == "gain_softplus" else None,
            "tau": float(tau) if link == "exp_linear" else None,
            "r_init": None if rvec is None else _native(rvec),
            "fit_flags": fit_flags,
            "selection": selection_rec,
            "full_fit": full_fit_rec,
            "gate": {
                "selection_ok": bool(selection_ok),
                "full_fit_ok": bool(full_fit_rec.get("ok", False)),
                "pass": bool(selection_ok and full_fit_rec.get("ok", False)),
            },
        }
        animal_doc["models"][label] = model_rec
        if not (selection_ok and full_fit_rec.get("ok", False)):
            animal_doc["all_finite"] = False
    return animal_doc


def _blocked_document(pctx, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False, "blocked_by_d_gate": True}
    doc.update({
        "module": MODULE,
        "command": "formal",
        "blocked_by_d_gate": True,
        "blocked_by_c_gate": False,
        "blocked_by": ["D"],
        "blocked_reasons": list(reasons),
        "test_used_for_selection": False,
        "animals": {},
        "gates": gates,
        "e_gate": {"pass": False, "gates": gates, "blocked_by": "D"},
        "runtime_seconds": 0.0,
        "all_finite": True,
    })
    return _native(doc)


def _blocked_c_document(pctx, reasons):
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    gates = {"all_ok": False, "blocked_by_c_gate": True}
    doc.update({
        "module": MODULE,
        "command": "formal",
        "blocked_by_d_gate": False,
        "blocked_by_c_gate": True,
        "blocked_by": ["C"],
        "blocked_reasons": reasons,
        "test_used_for_selection": False,
        "animals": {},
        "gates": gates,
        "e_gate": {"pass": False, "gates": gates, "blocked_by": "C"},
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
    d_ok = bool(d_err is None and _gate_ok(d_doc))
    if not d_ok:
        reasons = []
        if d_err is not None:
            reasons.append(d_err)
        if d_doc is not None:
            reasons.append("d_gate_not_passed")
        return _blocked_document(pctx, reasons)

    c_doc, c_err = _load_json_if_exists(C.C_PATH)
    if c_err is not None or not isinstance(c_doc, dict) or not _gate_ok(c_doc):
        # D should not be runnable after a failed C gate, but fail explicitly.
        return _blocked_c_document(pctx, ["c_gate_not_passed", str(c_err)])
    selected = c_doc["c1"]["selected_candidate"]

    animals_out = {}
    for animal in C.ANIMALS:
        animals_out[animal] = _run_animal(animal, selected, pctx)
        print(f"[E] {animal} done", flush=True)

    fits_flat = []
    selection_all_ok = True
    full_all_ok = True
    finite_all = True
    for animal in C.ANIMALS:
        ad = animals_out[animal]
        finite_all = finite_all and bool(ad["all_finite"])
        for label, mr in ad["models"].items():
            selection_all_ok = selection_all_ok and bool(
                mr["selection"]["selection_ok"])
            full_all_ok = full_all_ok and bool(mr["full_fit"].get("ok", False))
            finite_all = finite_all and bool(
                mr["full_fit"].get("params_finite", False))
            fits_flat.append({
                "animal": animal,
                "label": label,
                "link": mr["link"],
                "family": mr["family"],
                "gain": mr["gain"],
                "tau": mr["tau"],
                "selection_ok": bool(mr["selection"]["selection_ok"]),
                "selected_restart_index": mr["selection"]["selected_restart_index"],
                "full_fit_ok": bool(mr["full_fit"].get("ok", False)),
                "objective": mr["full_fit"].get("fit", {}).get("objective_final"),
                "projected_grad_inf": mr["full_fit"].get("fit", {}).get("projected_grad_inf"),
                "final_eval_ok": mr["full_fit"].get("fit", {}).get("final_eval_ok"),
                "mode_converged": mr["full_fit"].get("fit", {}).get("mode_converged"),
                "optimizer_gtol_reached": mr["full_fit"].get("fit", {}).get("optimizer_gtol_reached"),
                "all_finite": bool(mr["full_fit"].get("fit", {}).get("all_finite", False)),
                "gate": mr["gate"],
            })
    n_fits = len(fits_flat)
    gates = {
        "complete_12": bool(n_fits == len(C.ANIMALS) * 2),
        "restart_selection_all_ok": bool(selection_all_ok),
        "all_full_fits_converged_kkt": bool(full_all_ok),
        "all_finite": bool(finite_all),
    }
    gates["all_ok"] = bool(all(gates.values()))
    doc = C.base_doc(SCHEMA, protocol_ctx=pctx)
    doc.update({
        "blocked_by_d_gate": False,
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
        "seed_prefixes": {"restart": C.E_RESTART_SEED_PREFIX},
        "thresholds": {
            "E_FIT_MAXITER": int(C.E_FIT_MAXITER),
            "E_FIT_FTOL": float(C.E_FIT_FTOL),
            "E_FIT_GTOL": float(C.E_FIT_GTOL),
            "E_KKT_TOL": float(C.E_KKT_TOL),
            "E_SELECT_SPLIT": list(C.E_SELECT_SPLIT),
            "E_VAL_SPLIT": list(C.E_VAL_SPLIT),
            "E_FULL_SPLIT": list(C.E_FULL_SPLIT),
            "E_RESTARTS": int(C.E_RESTARTS),
            "E_RESTART_PERTURB": float(C.E_RESTART_PERTURB),
            "E_VAL_GH_ORDER": int(C.E_VAL_GH_ORDER),
        },
        "test_used_for_selection": False,
        "animals": animals_out,
        "fits": fits_flat,
        "gates": gates,
        "e_gate": {"pass": bool(gates["all_ok"]), "gates": gates,
                   "blocked_by": []},
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
        "all_finite": bool(gates["all_ok"] and finite_all),
    })
    doc = _native(doc)
    doc["all_finite"] = bool(doc["all_finite"] and C.all_finite_obj(doc))
    return doc


def cmd_formal():
    doc = build_document()
    C.write_json(C.E_PATH, doc)
    print(f"WROTE {C.E_PATH} gates={doc['gates']} runtime={doc['runtime_seconds']:.2f}s")
    if not doc["gates"]["all_ok"]:
        print("E_GATE_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["formal"])
    args = ap.parse_args()
    if args.command == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()

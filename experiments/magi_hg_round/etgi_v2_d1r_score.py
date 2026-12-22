#!/usr/bin/env python3
"""Score and scientifically summarize ETGI v2 D1-R Phase 1 results."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from typing import Any

from experiments.magi_hg_round import etgi_v2_d1r_common as R


def _med(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(statistics.median(clean)) if clean else None


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    stat_m, stat_v, stat_c = [], [], []
    init_m, init_v, init_c = [], [], []
    lag1, lag2, lag4 = [], [], []
    cj_gap, cm_gap, su_gap = [], [], []
    p_a, p_q, p_c, p_b, p_mu0, p_v0 = [], [], [], [], [], []
    ll_gains = []
    q_col = v0_col = any_bnd = 0
    for r in rows:
        mr = r.get("moment_recovery") or {}
        if mr.get("ok"):
            stat_m.append(mr["stationary"]["mean_rel"])
            stat_v.append(mr["stationary"]["var_rel"])
            stat_c.append(mr["stationary"]["cov_frob_rel"])
            init_m.append(mr["init"]["mean_rel"])
            init_v.append(mr["init"]["var_rel"])
            init_c.append(mr["init"]["cov_frob_rel"])
            lg = mr.get("lag_cov_frob_rel") or {}
            if "1" in lg:
                lag1.append(lg["1"])
            if "2" in lg:
                lag2.append(lg["2"])
            if "4" in lg:
                lag4.append(lg["4"])
        ng = r.get("test_nll_gaps") or {}
        if ng.get("causal_joint_nll_abs_gap") is not None:
            cj_gap.append(ng["causal_joint_nll_abs_gap"])
        if ng.get("causal_marginal_nll_abs_gap") is not None:
            cm_gap.append(ng["causal_marginal_nll_abs_gap"])
        if ng.get("stationary_univariate_nll_abs_gap") is not None:
            su_gap.append(ng["stationary_univariate_nll_abs_gap"])
        pe = r.get("param_err_unit") or {}
        if pe.get("A_abs") is not None:
            p_a.append(pe["A_abs"])
        if pe.get("Q_rel") is not None:
            p_q.append(pe["Q_rel"])
        if pe.get("C_rel") is not None:
            p_c.append(pe["C_rel"])
        if pe.get("b_rel") is not None:
            p_b.append(pe["b_rel"])
        if pe.get("mu0_abs") is not None:
            p_mu0.append(pe["mu0_abs"])
        if pe.get("V0_rel") is not None:
            p_v0.append(pe["V0_rel"])
        if r.get("ll_gain_over_truth") is not None:
            ll_gains.append(r["ll_gain_over_truth"])
        if r.get("q_collapsed_1e4"):
            q_col += 1
        if r.get("v0_collapsed_1e4"):
            v0_col += 1
        bh = r.get("boundary_hits") or {}
        if bh.get("any_hit"):
            any_bnd += 1
    return {
        "n": n,
        "n_ok": sum(1 for r in rows if r.get("ok")),
        "n_opt_success": sum(1 for r in rows if r.get("optimizer_success")),
        "n_stat_rec_pass": sum(1 for r in rows if r.get("stat_recovery_pass")),
        "n_init_rec_pass": sum(1 for r in rows if r.get("init_recovery_pass")),
        "n_grid_widened": sum(1 for r in rows if r.get("grid_widened")),
        "n_q_collapsed_1e4": q_col,
        "n_v0_collapsed_1e4": v0_col,
        "n_any_boundary_hit": any_bnd,
        "med_stat_mean_rel": _med(stat_m),
        "med_stat_var_rel": _med(stat_v),
        "med_stat_cov_rel": _med(stat_c),
        "med_init_mean_rel": _med(init_m),
        "med_init_var_rel": _med(init_v),
        "med_init_cov_rel": _med(init_c),
        "med_lag1_rel": _med(lag1),
        "med_lag2_rel": _med(lag2),
        "med_lag4_rel": _med(lag4),
        "med_causal_joint_nll_abs_gap": _med(cj_gap),
        "med_causal_marginal_nll_abs_gap": _med(cm_gap),
        "med_stat_uni_nll_abs_gap": _med(su_gap),
        "med_A_abs": _med(p_a),
        "med_Q_rel": _med(p_q),
        "med_C_rel": _med(p_c),
        "med_b_rel": _med(p_b),
        "med_mu0_abs": _med(p_mu0),
        "med_V0_rel": _med(p_v0),
        "med_ll_gain_over_truth": _med(ll_gains),
    }


def _three_way_decomp(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact 3-way decomposition on R3: E_stat (grid vs truth), E_inf (lap vs grid), E_opt (init vs truth-init)."""
    idx = {}
    for r in recs:
        if r["section"] == "R3":
            idx[(r["anchor"], r["gauge"], r["init_tier"], r["engine"], r["seed"])] = r
    out: dict[str, Any] = {}
    for anchor in R.ANCHORS:
        for gauge in R.GAUGES:
            for tier in ("truth", "local", "hard"):
                e_stat_A, e_inf_A, e_opt_A = [], [], []
                e_stat_C, e_inf_C, e_opt_C = [], [], []
                d_lap_t = []
                for sd in R.SEEDS:
                    rl = idx.get((anchor, gauge, tier, "laplace", sd))
                    rg = idx.get((anchor, gauge, tier, "grid", sd))
                    rg_t = idx.get((anchor, gauge, "truth", "grid", sd))
                    rl_t = idx.get((anchor, gauge, "truth", "laplace", sd))
                    if not (rl and rg and rg["fit_params_unit"] and rl["fit_params_unit"]):
                        continue
                    pl = rl["fit_params_unit"]
                    pg = rg["fit_params_unit"]
                    e_stat_A.append(rg["param_err_unit"]["A_abs"])
                    e_stat_C.append(rg["param_err_unit"]["C_rel"])
                    e_inf_A.append(abs(pl["A"] - pg["A"]))
                    c_norm = max(sum(x * x for x in pg["C"]) ** 0.5, 1.0e-12)
                    c_diff = sum((a - b) ** 2 for a, b in zip(pl["C"], pg["C"])) ** 0.5
                    e_inf_C.append(c_diff / c_norm)
                    if tier != "truth" and rg_t and rg_t["fit_params_unit"]:
                        pgt = rg_t["fit_params_unit"]
                        e_opt_A.append(abs(pg["A"] - pgt["A"]))
                        c_dt = sum((a - b) ** 2 for a, b in zip(pg["C"], pgt["C"])) ** 0.5
                        e_opt_C.append(c_dt / max(sum(x * x for x in pgt["C"]) ** 0.5, 1.0e-12))
                    if rl.get("delta_laplace_truth") is not None:
                        d_lap_t.append(rl["delta_laplace_truth"])
                key = f"{anchor}|{gauge}|{tier}"
                out[key] = {
                    "n_pairs": len(e_stat_A),
                    "med_E_stat_A_abs": _med(e_stat_A),
                    "med_E_inf_A_abs": _med(e_inf_A),
                    "med_E_opt_grid_A_abs": _med(e_opt_A),
                    "med_E_stat_C_rel": _med(e_stat_C),
                    "med_E_inf_C_rel": _med(e_inf_C),
                    "med_E_opt_grid_C_rel": _med(e_opt_C),
                    "med_delta_laplace_truth": _med(d_lap_t),
                }
    return out


def score(mode: str = "formal") -> dict[str, Any]:
    t0 = time.perf_counter()
    pctx = R.check_protocol()
    pre = R.check_prerequisites()
    res = R.load_json(R.RESULT_PATH)
    val = R.load_json(R.VALIDATION_PATH)
    recs = res.get("results") or []

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        sc = r["section"]
        if sc == "R1":
            key = f"R1|{r['anchor']}"
        elif sc == "R2":
            key = f"R2|{r['anchor']}|{r['init_tier']}|{r['engine']}"
        elif sc == "R3":
            key = f"R3|{r['anchor']}|{r['gauge']}|{r['init_tier']}|{r['engine']}"
        elif sc == "R4":
            key = f"R4|{r['anchor']}|N={r['N']}|{r['engine']}"
        elif sc == "S1_T":
            key = f"S1_T|{r['anchor']}|T={r['T']}|{r['engine']}"
        elif sc == "S1_M":
            key = f"S1_M|{r['anchor']}|M={r['M']}|{r['engine']}"
        else:
            key = f"{sc}|{r['anchor']}"
        grouped[key].append(r)

    group_summaries = {k: _summarize_group(v) for k, v in sorted(grouped.items())}
    decomp = _three_way_decomp(recs)

    # Top-level governance / structural / numerical gates
    rg = val.get("recomputed_gates") or {}
    gates = {
        "V1-PRESERVE": bool(rg.get("v1_preserve_ok")),
        "P0-PRESERVE": bool(rg.get("p0_preserve_ok")),
        "D1-PRESERVE": bool(rg.get("d1_preserve_ok")),
        "D1R-PROTOCOL": bool(rg.get("protocol_ok") and pctx["ok"]),
        "D1R-COMPLETE": bool(rg.get("complete_all_records")),
        "D1R-R0-ORACLE": bool(rg.get("r0_oracle_ok")),
        "D1R-NUMERIC": bool(rg.get("numeric_all_ok")),
        "D1R-VALIDATION": bool(val.get("all_checks_pass") and not val.get("errors")),
    }
    failed_gates = [k for k, v in gates.items() if not v]
    doc = R.artifact_header(R.SCHEMA_SCORE, pctx)
    doc.update({
        "mode": mode,
        "command": f"python -m experiments.magi_hg_round.etgi_v2_d1r_score {mode}",
        "result_file_sha256": R.sha_file(R.RESULT_PATH),
        "validation_file_sha256": R.sha_file(R.VALIDATION_PATH),
        "gates": gates,
        "failed_gates": failed_gates,
        "phase1_infra_pass": bool(all(v for k, v in gates.items() if k != "D1R-NUMERIC") and gates["D1R-NUMERIC"]),
        "n_total_fits": len(recs),
        "n_ok_fits": sum(1 for r in recs if r.get("ok")),
        "n_opt_success": sum(1 for r in recs if r.get("optimizer_success")),
        "n_laplace_cert_ok": sum(1 for r in recs if r.get("engine") == "laplace" and r.get("ok")),
        "n_laplace_total": sum(1 for r in recs if r.get("engine") == "laplace"),
        "n_grid_bm_ok": sum(1 for r in recs if r.get("engine") == "grid" and r.get("ok")),
        "n_grid_total": sum(1 for r in recs if r.get("engine") == "grid"),
        "r0_summary": {
            "ok": bool((res.get("r0") or {}).get("ok")),
            "mpmath_ok": all(c.get("ok") for c in ((res.get("r0") or {}).get("mpmath_mode_checks") or [])),
            "grad_ok": all(c.get("ok") for c in ((res.get("r0") or {}).get("grad_checks") or [])),
            "grid_conv_ok": all(c.get("ok") for c in ((res.get("r0") or {}).get("grid_convergence") or [])),
            "gauge_inv_ok": all(c.get("ok") for c in ((res.get("r0") or {}).get("gauge_invariance") or [])),
            "mc_moment_ok": all(c.get("ok") for c in ((res.get("r0") or {}).get("mc_moment_checks") or [])),
        },
        "group_summaries": group_summaries,
        "r3_three_way_decomposition": decomp,
        "runtime_seconds": float(time.perf_counter() - t0),
        "all_finite": True,
    })
    doc["all_finite"] = bool(R.all_finite_obj(doc))
    R.write_json(R.SCORE_PATH, doc)
    print(json.dumps({
        "score_path": R.OUTPUT_PATHS["score_path"],
        "gates": gates,
        "failed_gates": failed_gates,
        "n_ok_fits": doc["n_ok_fits"],
        "n_opt_success": doc["n_opt_success"],
        "n_total_fits": doc["n_total_fits"],
    }, indent=1))
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("formal",))
    args = parser.parse_args()
    score(args.mode)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score and summarize ETGI v2 D1-R Phase 3 (P3-A, P3-B, P3-C / R5 LM)."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from typing import Any

from experiments.magi_hg_round import etgi_v2_d1r3_common as R3


def _med(vals):
    c = [float(v) for v in vals if v is not None]
    return float(statistics.median(c)) if c else None


def score(mode: str = "formal") -> dict[str, Any]:
    t0 = time.perf_counter()
    pctx = R3.check_protocol()
    res = R3.load_json(R3.RESULT_PATH)
    val = R3.load_json(R3.VALIDATION_PATH)
    recs = res.get("results") or []

    p3a = defaultdict(list); p3b = defaultdict(list); p3c = defaultdict(list)
    grid_ll = {}
    for r in recs:
        if r["section"] == "P3_C" and r["engine"] == "exact_grid" and r.get("log_marg_lik_final") is not None:
            grid_ll[(r["link_name"], r["anchor"], r["init_tier"], r["seed"])] = float(r["log_marg_lik_final"])
    for r in recs:
        sc = r["section"]
        if sc == "P3_A":
            p3a[f"{r['anchor']}|M={r['M']}|T={r['T']}|{r['init_tier']}|{r['engine']}"].append(r)
        elif sc == "P3_B":
            p3b[f"{r['anchor']}|M={r['M']}|T={r['T']}|{r['init_tier']}|{r['engine']}"].append(r)
        elif sc == "P3_C":
            p3c[f"{r['link_name']}|{r['anchor']}|{r['init_tier']}|{r['engine']}"].append(r)

    def sum_2d(rows, is_nb: bool):
        d = {
            "n": len(rows), "n_ok": sum(1 for r in rows if r["ok"]),
            "n_opt_ok": sum(1 for r in rows if r["optimizer_success"]),
            "n_stat_pass": sum(1 for r in rows if r["stat_mean_rel"] <= R3.REC_MEAN_REL_TOL and r["stat_var_rel"] <= R3.REC_VAR_REL_TOL and r["stat_cov_rel"] <= R3.REC_COV_FROB_TOL),
            "med_A_frob_rel": _med([r.get("A_frob_rel") for r in rows]),
            "med_Q_frob_rel": _med([r.get("Q_frob_rel") for r in rows]),
            "med_eig_abs_err": _med([r.get("eig_abs_err") for r in rows]),
            "med_C_frob_rel": _med([r.get("C_frob_rel") for r in rows]),
            "med_stat_mean_rel": _med([r.get("stat_mean_rel") for r in rows]),
            "med_stat_var_rel": _med([r.get("stat_var_rel") for r in rows]),
            "med_stat_cov_rel": _med([r.get("stat_cov_rel") for r in rows]),
            "med_lag1_rel": _med([r.get("lag1_rel") for r in rows]),
            "med_smc_gap": _med([r.get("smc_causal_nll_abs_gap") for r in rows]),
            "med_c2": _med([r.get("c2_at_final") for r in rows]),
            "max_sv_A": max((r.get("fit_sv_max_A") or 0.0) for r in rows),
        }
        if is_nb:
            d["med_log_r_mae"] = _med([r.get("log_r_mae") for r in rows])
            d["n_r_at_hi_sum"] = sum((r.get("n_r_at_hi") or 0) for r in rows)
        return d

    def sum_r5(rows):
        ll_diffs = []
        for r in rows:
            if r.get("log_marg_lik_final") is not None:
                gl = grid_ll.get((r["link_name"], r["anchor"], r["init_tier"], r["seed"]))
                if gl is not None:
                    ll_diffs.append(float(r["log_marg_lik_final"]) - gl)
        return {
            "n": len(rows), "n_ok": sum(1 for r in rows if r["ok"]),
            "n_opt_ok": sum(1 for r in rows if r["optimizer_success"]),
            "failure_codes": dict(sorted(Counter(r.get("failure_code") for r in rows).items())),
            "n_lm_damped_runs": sum(1 for r in rows if (r.get("n_lm_damped_steps") or 0) > 0),
            "n_indef_at_mode": sum(1 for r in rows if r.get("indefinite_at_mode")),
            "n_used_fisher_ld": sum(1 for r in rows if r.get("used_fisher_logdet")),
            "n_mode_indef_during_opt": sum(1 for r in rows if (r.get("n_mode_indef_during_opt") or 0) > 0),
            "med_A_abs": _med([r.get("A_abs") for r in rows]),
            "med_cj_gap": _med([r.get("causal_joint_nll_abs_gap") for r in rows]),
            "med_LL_diff_vs_grid": _med(ll_diffs),
        }

    rg = val.get("recomputed_gates") or {}
    gates = {
        "V1-PRESERVE": bool(rg.get("v1_preserve_ok")),
        "P0-PRESERVE": bool(rg.get("p0_preserve_ok")),
        "D1-PRESERVE": bool(rg.get("d1_preserve_ok")),
        "D1R1-PRESERVE": bool(rg.get("d1r1_preserve_ok")),
        "D1R2-PRESERVE": bool(rg.get("d1r2_preserve_ok")),
        "D1R3-PROTOCOL": bool(rg.get("protocol_ok") and pctx["ok"]),
        "D1R3-COMPLETE": bool(rg.get("complete_all_records")),
        "D1R3-R0-ORACLE": bool(rg.get("r0_oracle_ok")),
        "D1R3-CONCAVE-NUMERIC": bool(rg.get("concave_numeric_all_ok")),
        "D1R3-VALIDATION": bool(val.get("all_checks_pass") and not val.get("errors")),
    }
    failed = [k for k, v in gates.items() if not v]
    doc = R3.artifact_header(R3.SCHEMA_SCORE, pctx)
    doc.update({
        "mode": mode, "result_file_sha256": R3.sha_file(R3.RESULT_PATH),
        "validation_file_sha256": R3.sha_file(R3.VALIDATION_PATH),
        "gates": gates, "failed_gates": failed,
        "p3a_summaries": {k: sum_2d(v, False) for k, v in sorted(p3a.items())},
        "p3b_summaries": {k: sum_2d(v, True) for k, v in sorted(p3b.items())},
        "p3c_r5_summaries": {k: sum_r5(v) for k, v in sorted(p3c.items())},
        "runtime_seconds": float(time.perf_counter() - t0), "all_finite": True,
    })
    doc["all_finite"] = bool(R3.all_finite_obj(doc))
    R3.write_json(R3.SCORE_PATH, doc)
    print(json.dumps({"score_path": R3.OUTPUT_PATHS["score_path"], "gates": gates, "failed_gates": failed}, indent=1))
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("formal",))
    score(parser.parse_args().mode)


if __name__ == "__main__":
    main()

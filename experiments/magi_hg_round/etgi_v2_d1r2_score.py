#!/usr/bin/env python3
"""Score and summarize ETGI v2 D1-R Phase 2 (P2-A, P2-B, P2-C, P2-D / R5)."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from typing import Any

from experiments.magi_hg_round import etgi_v2_d1r2_common as R2


def _med(vals):
    c = [float(v) for v in vals if v is not None]
    return float(statistics.median(c)) if c else None


def score(mode: str = "formal") -> dict[str, Any]:
    t0 = time.perf_counter()
    pctx = R2.check_protocol()
    res = R2.load_json(R2.RESULT_PATH)
    val = R2.load_json(R2.VALIDATION_PATH)
    recs = res.get("results") or []

    p2a = defaultdict(list); p2b = defaultdict(list); p2c = defaultdict(list); p2d = defaultdict(list)
    for r in recs:
        sc = r["section"]
        if sc == "P2_A":
            p2a[f"{r['subset']}|{r['anchor']}|N={r['N']}|T={r['T']}|{r['engine']}"].append(r)
        elif sc == "P2_B":
            p2b[f"{r['anchor']}|M={r['M']}|T={r['T']}|{r['engine']}"].append(r)
        elif sc == "P2_C":
            p2c[f"{r['anchor']}|M={r['M']}|T={r['T']}|{r['init_tier']}"].append(r)
        elif sc == "P2_D":
            p2d[f"{r['link_name']}|{r['anchor']}|{r['init_tier']}|{r['engine']}"].append(r)

    def sum_1d(rows):
        return {
            "n": len(rows), "n_ok": sum(1 for r in rows if r["ok"]),
            "n_opt_ok": sum(1 for r in rows if r["optimizer_success"]),
            "n_stat_pass": sum(1 for r in rows if (r.get("summary") or {}).get("stat_pass_d1_tol")),
            "n_v0_col": sum(1 for r in rows if (r.get("summary") or {}).get("v0_collapsed_1e4")),
            "med_A": _med([(r.get("fit_params") or {}).get("A") for r in rows]),
            "med_A_abs": _med([((r.get("summary") or {}).get("param_err") or {}).get("A_abs") for r in rows]),
            "med_C_rel": _med([((r.get("summary") or {}).get("param_err") or {}).get("C_rel") for r in rows]),
            "med_log_r_mae": _med([((r.get("summary") or {}).get("param_err") or {}).get("log_r_mae") for r in rows]),
            "n_r_at_hi_sum": sum((((r.get("summary") or {}).get("param_err") or {}).get("n_r_at_hi") or 0) for r in rows),
            "med_stat_var_rel": _med([(r.get("summary") or {}).get("stat_var_rel") for r in rows]),
            "med_stat_cov_rel": _med([(r.get("summary") or {}).get("stat_cov_rel") for r in rows]),
            "med_cj_gap": _med([r.get("causal_joint_nll_abs_gap") for r in rows]),
            "med_c2": _med([r.get("c2_at_final") for r in rows]),
            "med_ess_frac": _med([r.get("ess_frac") for r in rows]),
        }

    def sum_2d(rows):
        return {
            "n": len(rows), "n_ok": sum(1 for r in rows if r["ok"]),
            "n_opt_ok": sum(1 for r in rows if r["optimizer_success"]),
            "med_A_frob_rel": _med([r.get("A_frob_rel") for r in rows]),
            "med_Q_frob_rel": _med([r.get("Q_frob_rel") for r in rows]),
            "med_eig_abs_err": _med([r.get("eig_abs_err") for r in rows]),
            "med_C_frob_rel": _med([r.get("C_frob_rel") for r in rows]),
            "med_stat_mean_rel": _med([r.get("stat_mean_rel") for r in rows]),
            "med_stat_var_rel": _med([r.get("stat_var_rel") for r in rows]),
            "med_stat_cov_rel": _med([r.get("stat_cov_rel") for r in rows]),
            "med_lag1_rel": _med([r.get("lag1_rel") for r in rows]),
            "med_smc_gap": _med([r.get("smc_causal_nll_abs_gap") for r in rows]),
            "med_is_delta": _med([(r.get("laplace_is") or {}).get("delta_is") for r in rows]),
            "med_is_ess_frac": _med([(r.get("laplace_is") or {}).get("ess_frac") for r in rows]),
            "max_sv_A": max((r.get("fit_sv_max_A") or 0.0) for r in rows),
        }

    def sum_r5(rows):
        return {
            "n": len(rows), "n_ok": sum(1 for r in rows if r["ok"]),
            "n_opt_ok": sum(1 for r in rows if r["optimizer_success"]),
            "n_indef_at_mode": sum(1 for r in rows if r.get("indefinite_at_mode")),
            "n_used_fisher_ld": sum(1 for r in rows if r.get("used_fisher_logdet")),
            "n_opt_saw_indef": sum(1 for r in rows if (r.get("n_hess_indef_during_opt") or 0) > 0),
            "med_A_abs": _med([r.get("A_abs") for r in rows]),
            "med_cj_gap": _med([r.get("causal_joint_nll_abs_gap") for r in rows]),
        }

    rg = val.get("recomputed_gates") or {}
    gates = {
        "V1-PRESERVE": bool(rg.get("v1_preserve_ok")),
        "P0-PRESERVE": bool(rg.get("p0_preserve_ok")),
        "D1-PRESERVE": bool(rg.get("d1_preserve_ok")),
        "D1R1-PRESERVE": bool(rg.get("d1r1_preserve_ok")),
        "D1R2-PROTOCOL": bool(rg.get("protocol_ok") and pctx["ok"]),
        "D1R2-COMPLETE": bool(rg.get("complete_all_records")),
        "D1R2-R0-ORACLE": bool(rg.get("r0_oracle_ok")),
        "D1R2-CONCAVE-NUMERIC": bool(rg.get("concave_numeric_all_ok")),
        "D1R2-VALIDATION": bool(val.get("all_checks_pass") and not val.get("errors")),
    }
    failed = [k for k, v in gates.items() if not v]
    doc = R2.artifact_header(R2.SCHEMA_SCORE, pctx)
    doc.update({
        "mode": mode, "result_file_sha256": R2.sha_file(R2.RESULT_PATH),
        "validation_file_sha256": R2.sha_file(R2.VALIDATION_PATH),
        "gates": gates, "failed_gates": failed,
        "p2a_summaries": {k: sum_1d(v) for k, v in sorted(p2a.items())},
        "p2b_summaries": {k: sum_1d(v) for k, v in sorted(p2b.items())},
        "p2c_summaries": {k: sum_2d(v) for k, v in sorted(p2c.items())},
        "p2d_r5_summaries": {k: sum_r5(v) for k, v in sorted(p2d.items())},
        "runtime_seconds": float(time.perf_counter() - t0), "all_finite": True,
    })
    doc["all_finite"] = bool(R2.all_finite_obj(doc))
    R2.write_json(R2.SCORE_PATH, doc)
    print(json.dumps({"score_path": R2.OUTPUT_PATHS["score_path"], "gates": gates, "failed_gates": failed}, indent=1))
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("formal",))
    score(parser.parse_args().mode)


if __name__ == "__main__":
    main()

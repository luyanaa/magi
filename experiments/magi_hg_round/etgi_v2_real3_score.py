"""Scoring & dual Predictive-vs-Generative Scaling summary for ETGI v2 Real-Mouse Phase 3."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real3_common as RC


def _med(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _curve_table(animals_out: dict[str, Any], subset: tuple[str, ...], cname: str, h0_key: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # d=0 static H0_NB row
    h0_nll, h0_sc, h0_off, h0_vrm, h0_fano, h0_z0, h0_t10, h0_pks, h0_pc90, h0_rhi = [], [], [], [], [], [], [], [], [], 0
    for a in subset:
        h0 = animals_out[a]["h0_nb"][h0_key]
        h0_nll.append(h0["eval_nll"])
        h0_sc.append(h0["stat_cov_frob_rel_eval"])
        h0_off.append(h0["stat_offdiag_frob_rel_eval"])
        h0_vrm.append(h0["var_ratio_max_vs_eval"])
        h0_fano.append(h0["stat_fano_med_rel_eval"])
        h0_z0.append(h0["zero_rate_mae_eval"])
        h0_t10.append(h0["tail_mae_eval"]["10"])
        h0_pks.append(h0["pit_ks_stat"])
        h0_pc90.append(h0["pit_cov90"])
        h0_rhi += int(h0["n_r_at_hi"])
    out["0"] = {
        "eval_nll_1_mean": _mean(h0_nll), "eval_nll_4_mean": None, "eval_nll_8_mean": None,
        "stat_cov_frob_med": _med(h0_sc), "stat_offdiag_frob_med": _med(h0_off),
        "stat_var_ratio_max_med": _med(h0_vrm), "stat_fano_med_rel": _med(h0_fano),
        "stat_lag1_frob_med": None, "stat_zero_mae_med": _med(h0_z0), "stat_tail10_mae_med": _med(h0_t10),
        "cond_cov_frob_med": None, "cum8_cov_frob_med": None,
        "roll_cov_frob_med": None, "roll_offdiag_frob_med": None, "roll_lag1_frob_med": None,
        "roll_fano_med_rel": None, "roll_psd_log_mae_med": None,
        "env95_var_cov_mean": None, "env95_offdiag_cov_mean": None, "rollout_rate_capped_total": 0,
        "pit_ks_med": _med(h0_pks), "pit_cov90_med": _med(h0_pc90),
        "eff_rank_pr_med": 0.0, "s_max_med": 0.0, "n_r_at_hi_total": h0_rhi,
        "smc_min_ess_min": None,
    }
    for d in RC.DIMS:
        n1, n4, n8 = [], [], []
        sc, off, vrm, fano, l1, z0, t10 = [], [], [], [], [], [], []
        cc, cum8, pks, pc90 = [], [], [], []
        rcov, roff, rl1, rfano, rpsd, ev95, eo95, rcap = [], [], [], [], [], [], [], 0
        epr, smax, rhi, min_ess = [], [], 0, float("inf")
        for a in subset:
            w = animals_out[a]["conditions"][cname]["by_d"][str(d)]["winner"]
            ev = w["eval"]; pp = ev["predictive_and_pit"]; st = ev["stationary"]; rl = ev["rollout"]
            n1.append(ev["eval_nll"]); n4.append(pp["multistep_nll"]["4"]); n8.append(pp["multistep_nll"]["8"])
            sc.append(st["cov_frob_rel_eval"]); off.append(st["offdiag_cov_frob_rel_eval"])
            vrm.append(st["var_ratio_max_vs_eval"]); fano.append(st["fano_med_rel_eval"])
            l1.append(st["lag_cov_frob_rel_eval"]["1"]); z0.append(st["zero_rate_mae_eval"]); t10.append(st["tail_mae_eval"]["10"])
            cc.append(pp["cond_cov_frob_rel"]); cum8.append(pp["cum8_cov_frob_rel"])
            pks.append(pp["pit_ks_stat"]); pc90.append(pp["pit_cov90"])
            rcov.append(rl["roll_cov_frob_med"]); roff.append(rl["roll_offdiag_frob_med"])
            rl1.append(rl["roll_lag1_frob_med"]); rfano.append(rl["roll_fano_med_rel"])
            rpsd.append(rl["roll_psd_log_mae_med"]); ev95.append(rl["env95_var_cov"]); eo95.append(rl["env95_offdiag_cov"])
            rcap += int(rl["rollout_n_rate_capped"])
            epr.append(w["eff_rank_pr"]); smax.append(max(w["s_abs_sorted"]))
            rhi += int(w["n_r_at_hi"]); min_ess = min(min_ess, float(ev["smc_min_ess"]))
        out[str(d)] = {
            "eval_nll_1_mean": _mean(n1), "eval_nll_4_mean": _mean(n4), "eval_nll_8_mean": _mean(n8),
            "stat_cov_frob_med": _med(sc), "stat_offdiag_frob_med": _med(off),
            "stat_var_ratio_max_med": _med(vrm), "stat_fano_med_rel": _med(fano),
            "stat_lag1_frob_med": _med(l1), "stat_zero_mae_med": _med(z0), "stat_tail10_mae_med": _med(t10),
            "cond_cov_frob_med": _med(cc), "cum8_cov_frob_med": _med(cum8),
            "roll_cov_frob_med": _med(rcov), "roll_offdiag_frob_med": _med(roff),
            "roll_lag1_frob_med": _med(rl1), "roll_fano_med_rel": _med(rfano),
            "roll_psd_log_mae_med": _med(rpsd), "env95_var_cov_mean": _mean(ev95),
            "env95_offdiag_cov_mean": _mean(eo95), "rollout_rate_capped_total": rcap,
            "pit_ks_med": _med(pks), "pit_cov90_med": _med(pc90),
            "eff_rank_pr_med": _med(epr), "s_max_med": _med(smax), "n_r_at_hi_total": rhi,
            "smc_min_ess_min": float(min_ess),
        }
    return out


def _optimal_d_summary(animals_out: dict[str, Any], cname: str) -> dict[str, Any]:
    per_animal = {}
    n_sep_nll1_stat = 0
    n_sep_nll1_roll = 0
    n_sep_nll8_roll = 0
    for an in RC.ANIMALS:
        by_d = animals_out[an]["conditions"][cname]["by_d"]
        d_nll1 = min(RC.DIMS, key=lambda d: by_d[str(d)]["winner"]["eval"]["eval_nll"])
        d_nll8 = min(RC.DIMS, key=lambda d: by_d[str(d)]["winner"]["eval"]["predictive_and_pit"]["multistep_nll"]["8"])
        d_stat = min(RC.DIMS, key=lambda d: by_d[str(d)]["winner"]["eval"]["stationary"]["cov_frob_rel_eval"])
        d_off = min(RC.DIMS, key=lambda d: by_d[str(d)]["winner"]["eval"]["stationary"]["offdiag_cov_frob_rel_eval"])
        d_roll = min(RC.DIMS, key=lambda d: by_d[str(d)]["winner"]["eval"]["rollout"]["roll_cov_frob_med"])
        if d_nll1 != d_stat:
            n_sep_nll1_stat += 1
        if d_nll1 != d_roll:
            n_sep_nll1_roll += 1
        if d_nll8 != d_roll:
            n_sep_nll8_roll += 1
        per_animal[an] = {
            "d_opt_nll1": int(d_nll1), "d_opt_nll8": int(d_nll8),
            "d_opt_stat_cov": int(d_stat), "d_opt_stat_offdiag": int(d_off),
            "d_opt_roll_cov": int(d_roll),
        }
    return {
        "n_sep_nll1_vs_stat_cov": int(n_sep_nll1_stat),
        "n_sep_nll1_vs_roll_cov": int(n_sep_nll1_roll),
        "n_sep_nll8_vs_roll_cov": int(n_sep_nll8_roll),
        "per_animal": per_animal,
    }


def main() -> None:
    pctx = RC.check_protocol()
    res = RC.load_json(RC.RESULT_PATH)
    val = RC.load_json(RC.VALIDATION_PATH)
    vc = val["checks"]

    gates = {
        "G1_preserve_9layer_and_m8_35_ok": bool(vc["preserve_9layer_and_m8_35_ok"]),
        "G2_protocol_and_strict_finite_ok": bool(vc["protocol_ok"] and vc["result_protocol_sha_match"] and vc["strict_finite_raw_ok"]),
        "G3_p3_oracle_grad_and_high_r_ok": bool(vc["p3_oracle_grad_and_high_r_ok"]),
        "G4_p3_oracle_smc_ok": bool(vc["p3_oracle_smc_ok"]),
        "G5_count_ll_sanity_and_certs_ok": bool(vc["count_ll_sanity_and_certs_ok"]),
        "G6_complete_224_fits": bool(vc["complete_224_fits"]),
        "G7_independent_validation_ok": bool(val["all_pass"] and vc["fitted_endpoint_torch_spot_ok"] and vc["smc_stability_ok"]),
    }
    all_pass = bool(all(gates.values()))

    h0_map = {
        "P2_A_Unreg": "M8_T110",
        "P2_A_Reg": "M8_T110",
        "P2_B_M16_Reg": "M16_T110",
        "P2_C_T880_RegTscaled": "M8_T880",
    }
    animals_out = res["animals"]
    curves_all7 = {c: _curve_table(animals_out, RC.ANIMALS, c, h0_map[c]) for c in RC.P2_CONDITIONS}
    curves_wc3 = {c: _curve_table(animals_out, RC.WHEEL_COMPLETE_ANIMALS, c, h0_map[c]) for c in RC.P2_CONDITIONS}
    curves_tp = {c: _curve_table(animals_out, RC.TARGET_PAIR, c, h0_map[c]) for c in RC.P2_CONDITIONS}
    opt_d = {c: _optimal_d_summary(animals_out, c) for c in RC.P2_CONDITIONS}

    # PL050 T880 comparison vs Phase 2
    r2_res = RC.load_json(RC.ROOT / "results/magi_hg/etgi_v2_real2_results.json")
    pl50_p2_g1 = r2_res["p1_animals"]["PL050"]["arms"]["G1_T880"]["winner"]["eval"]
    pl50_p2_g5 = r2_res["p1_animals"]["PL050"]["arms"]["G5_T880"]["winner"]["eval"]
    pl50_cmp = {
        "phase2_G1_T880_d2": {
            "nll1": float(pl50_p2_g1["eval_nll"]),
            "stat_cov": float(pl50_p2_g1["stationary"]["cov_frob_rel_eval"]),
            "vrmax": float(pl50_p2_g1["stationary"]["var_ratio_max_vs_eval"]),
            "roll_cov": float(pl50_p2_g1["rollout"]["roll_cov_frob_med"]),
        },
        "phase2_G5_T880_d2": {
            "nll1": float(pl50_p2_g5["eval_nll"]),
            "stat_cov": float(pl50_p2_g5["stationary"]["cov_frob_rel_eval"]),
            "vrmax": float(pl50_p2_g5["stationary"]["var_ratio_max_vs_eval"]),
            "roll_cov": float(pl50_p2_g5["rollout"]["roll_cov_frob_med"]),
        },
        "phase3_P2_C_RegTscaled": {
            str(d): {
                "nll1": float(animals_out["PL050"]["conditions"]["P2_C_T880_RegTscaled"]["by_d"][str(d)]["winner"]["eval"]["eval_nll"]),
                "stat_cov": float(animals_out["PL050"]["conditions"]["P2_C_T880_RegTscaled"]["by_d"][str(d)]["winner"]["eval"]["stationary"]["cov_frob_rel_eval"]),
                "vrmax": float(animals_out["PL050"]["conditions"]["P2_C_T880_RegTscaled"]["by_d"][str(d)]["winner"]["eval"]["stationary"]["var_ratio_max_vs_eval"]),
                "roll_cov": float(animals_out["PL050"]["conditions"]["P2_C_T880_RegTscaled"]["by_d"][str(d)]["winner"]["eval"]["rollout"]["roll_cov_frob_med"]),
                "s_max": float(max(animals_out["PL050"]["conditions"]["P2_C_T880_RegTscaled"]["by_d"][str(d)]["winner"]["s_abs_sorted"])),
            }
            for d in RC.DIMS
        },
    }

    hdr = RC.artifact_header(RC.SCHEMA_SCORE, pctx)
    payload = {
        **hdr,
        "gates": gates,
        "all_gates_pass": all_pass,
        "curves_all_7": curves_all7,
        "curves_wheel_complete_3": curves_wc3,
        "curves_target_pair": curves_tp,
        "optimal_d_summary": opt_d,
        "pl050_t880_comparison": pl50_cmp,
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.SCORE_PATH, payload)

    print(f"SCORE all_gates_pass={all_pass} gates={gates}", flush=True)
    for cname in RC.P2_CONDITIONS:
        print(f"\n=== ALL 7 MICE: {cname} (d=0,1,2,4,8) ===", flush=True)
        for ds in ("0", "1", "2", "4", "8"):
            r = curves_all7[cname][ds]
            n8 = f"{r['eval_nll_8_mean']:.4f}" if r["eval_nll_8_mean"] is not None else "  —   "
            rc = f"{r['roll_cov_frob_med']:.3f}" if r["roll_cov_frob_med"] is not None else "  —  "
            roff = f"{r['roll_offdiag_frob_med']:.3f}" if r["roll_offdiag_frob_med"] is not None else "  —  "
            ev95 = f"{r['env95_var_cov_mean']:.2f}" if r["env95_var_cov_mean"] is not None else " —  "
            ess = f"{r['smc_min_ess_min']:.0f}" if r["smc_min_ess_min"] is not None else " — "
            print(
                f"  d={ds} | nll1={r['eval_nll_1_mean']:.4f} nll8={n8} | stat={r['stat_cov_frob_med']:.3f} off={r['stat_offdiag_frob_med']:.3f} "
                f"vrm={r['stat_var_ratio_max_med']:.2f} | roll={rc} roff={roff} envV={ev95} | pit_ks={r['pit_ks_med']:.3f} "
                f"PR={r['eff_rank_pr_med']:.2f} s_max={r['s_max_med']:.3f} r_hi={r['n_r_at_hi_total']} minESS={ess}",
                flush=True,
            )
        od = opt_d[cname]
        print(f"  SEP nll1!=stat={od['n_sep_nll1_vs_stat_cov']}/7 | nll1!=roll={od['n_sep_nll1_vs_roll_cov']}/7 | nll8!=roll={od['n_sep_nll8_vs_roll_cov']}/7", flush=True)
    print("\n=== PL050 T880 RESCUE ===", flush=True)
    print(" ", pl50_cmp, flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

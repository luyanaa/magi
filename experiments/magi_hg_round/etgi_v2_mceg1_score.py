"""Scoring & strictly separated slice summaries for ETGI v2 MCEG1 (etgi_v2_mceg1)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_mceg1_common as CM


def _med(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _arm_table(slice_node: dict[str, Any], animals: list[str], d: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ao = slice_node["animals"]
    for arm in CM.ARMS:
        n1, n8, sc, off, vrm, rc, roff, cc, cu, b8, pks, pc90, epr, kmax, l10r, viol = ([] for _ in range(16))
        rhi = 0; rinf_i = 0; rinf_f = 0; clik = 0; cmom = 0; rcap = 0; ovf = 0
        s1_df = 0.0; s8_df = 0.0; ess_min = float("inf"); ess_meds = []
        for a in animals:
            w = ao[a]["by_d"][str(d)][arm]["winner"]
            ev = w["eval"]; st = ev["stationary"]; pp = ev["predictive_and_pit"]; rl = ev["rollout"]
            n1.append(ev["eval_nll"]); n8.append(ev["h8_nll_mean_2048"])
            if st["overflow"]:
                ovf += 1
            else:
                sc.append(st["cov_frob_rel_eval"]); off.append(st["offdiag_cov_frob_rel_eval"]); vrm.append(st["var_ratio_max_vs_eval"])
            rc.append(rl["roll_cov_frob_med"]); roff.append(rl["roll_offdiag_frob_med"])
            cc.append(pp["cond_cov_frob_rel"]); cu.append(pp["cond_unc_cov_frob_rel"]); b8.append(pp["cum8_mean_bias_frac"])
            pks.append(pp["pit_ks_stat"]); pc90.append(pp["pit_cov90"])
            epr.append(w["eff_rank_pr"]); kmax.append(w["max_K_jj"]); l10r.append(w["max_log10_rse_50k"]); viol.append(w["al_max_violation"])
            rhi += int(w["n_r_at_hi"]); rinf_i += int(w["n_r_infeasible_at_init"]); rinf_f += int(w["n_r_infeasible_final"])
            clik += int(ev["smc_n_cap_hit_lik"]); cmom += int(ev["smc_n_cap_hit_mom"]); rcap += int(rl["rollout_n_rate_capped"])
            s1_df = max(s1_df, float(ev["smc_abs_diff_4096_vs_2048"]))
            s8_df = max(s8_df, float(ev["h8_seq_abs_diff_4096_vs_2048"]))
            ess_min = min(ess_min, float(ev["h8_seq_ess_min"]))
            ess_meds.append(float(ev["h8_seq_ess_med"]))
        ml10 = float(max(l10r))
        out[arm] = {
            "n_animals": len(animals),
            "n_stat_overflow": ovf,
            "nll1_mean": _mean(n1),
            "nll8_seq_mean": _mean(n8),
            "stat_cov_med": _med(sc),
            "stat_off_med": _med(off),
            "vrmax_med": _med(vrm),
            "roll_cov_med": _med(rc),
            "roll_off_med": _med(roff),
            "cond_cov_med": _med(cc),
            "cond_unc_cov_med": _med(cu),
            "cum8_bias_frac_med": _med(b8),
            "pit_ks_med": _med(pks),
            "pit_cov90_med": _med(pc90),
            "eff_rank_pr_med": _med(epr),
            "max_K_jj_across": float(max(kmax)),
            "med_K_jj": _med(kmax),
            "max_log10_rse_50k": ml10,
            "max_rse_50k": (float(10.0 ** ml10) if ml10 <= 250.0 else None),
            "max_al_violation": float(max(viol)),
            "n_r_at_hi_total": rhi,
            "n_r_infeasible_init_total": rinf_i,
            "n_r_infeasible_final_total": rinf_f,
            "cap_lik_total": clik,
            "cap_mom_total": cmom,
            "rollout_cap_total": rcap,
            "smc_1s_diff_max": s1_df,
            "h8_seq_diff_max": s8_df,
            "h8_seq_ess_min": float(ess_min),
            "h8_seq_ess_med": _med(ess_meds),
        }
    return out


def _paired_vs_m0(slice_node: dict[str, Any], animals: list[str], d: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ao = slice_node["animals"]
    n_tot = len(animals)
    for arm in CM.ARMS:
        if arm == "M0_G5":
            continue
        dn1, se1, dn8, se8, dsc, drc, dvr = [], [], [], [], [], [], []
        n1_safe = 0; n8_safe = 0; sc_imp = 0; rc_imp = 0
        for a in animals:
            w = ao[a]["by_d"][str(d)][arm]["winner"]
            w0 = ao[a]["by_d"][str(d)]["M0_G5"]["winner"]
            ev = w["eval"]; ev0 = w0["eval"]
            diff1 = np.asarray(ev["eval_nll_seeds_2048"]) - np.asarray(ev0["eval_nll_seeds_2048"])
            m1 = float(np.mean(diff1)); s1 = float(np.std(diff1, ddof=1) / math.sqrt(diff1.size))
            diff8 = np.asarray(ev["h8_nll_seeds_2048"]) - np.asarray(ev0["h8_nll_seeds_2048"])
            m8 = float(np.mean(diff8)); s8 = float(np.std(diff8, ddof=1) / math.sqrt(diff8.size))
            dn1.append(m1); se1.append(s1); dn8.append(m8); se8.append(s8)
            if abs(m1) <= 0.005: n1_safe += 1
            if abs(m8) <= 0.005: n8_safe += 1
            if not (ev["stationary"]["overflow"] or ev0["stationary"]["overflow"]):
                dc = float(ev["stationary"]["cov_frob_rel_eval"]) - float(ev0["stationary"]["cov_frob_rel_eval"])
                dv = float(ev["stationary"]["var_ratio_max_vs_eval"]) - float(ev0["stationary"]["var_ratio_max_vs_eval"])
                dsc.append(dc); dvr.append(dv)
                if dc < 0.0: sc_imp += 1
            dr = float(ev["rollout"]["roll_cov_frob_med"]) - float(ev0["rollout"]["roll_cov_frob_med"])
            drc.append(dr)
            if dr < 0.0: rc_imp += 1
        out[arm] = {
            "n_animals": n_tot,
            "mean_d_nll1": float(np.mean(dn1)),
            "cohort_crn_se_nll1": float(math.sqrt(sum(x * x for x in se1)) / float(n_tot)),
            "n_abs_d_nll1_le_0005": n1_safe,
            "mean_d_nll8_seq": float(np.mean(dn8)),
            "cohort_crn_se_nll8_seq": float(math.sqrt(sum(x * x for x in se8)) / float(n_tot)),
            "n_abs_d_nll8_le_0005": n8_safe,
            "med_d_stat_cov": _med(dsc),
            "n_stat_better": sc_imp,
            "med_d_roll_cov": _med(drc),
            "n_roll_better": rc_imp,
            "med_d_vrmax": _med(dvr),
        }
    return out


def _csh_spotlight(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    targets = [
        ("ext6_M8_d2_d8", "M8_d2", 2),
        ("ext6_M8_d2_d8", "M8_d8", 8),
        ("ext6_M16_d2", "M16_d2", 2),
    ]
    for sname, label, d in targets:
        dm = res["slices"][sname]["animals"]["CSH_ZAD_029"]["by_d"][str(d)]
        rows = {}
        n0 = dm["M0_G5"]["winner"]["eval"]["eval_nll"]
        h0 = dm["M0_G5"]["winner"]["eval"]["h8_nll_mean_2048"]
        for arm in CM.ARMS:
            w = dm[arm]["winner"]; ev = w["eval"]; st = ev["stationary"]
            rows[arm] = {
                "max_K_jj": float(w["max_K_jj"]),
                "max_log10_rse_50k": float(w["max_log10_rse_50k"]),
                "max_rse_50k": w["max_rse_50k"],
                "stat_cov": (None if st["overflow"] else float(st["cov_frob_rel_eval"])),
                "stat_off": (None if st["overflow"] else float(st["offdiag_cov_frob_rel_eval"])),
                "vrmax": (None if st["overflow"] else float(st["var_ratio_max_vs_eval"])),
                "roll_cov": float(ev["rollout"]["roll_cov_frob_med"]),
                "nll1": float(ev["eval_nll"]),
                "d_nll1_vs_m0": float(ev["eval_nll"] - n0),
                "nll8_seq": float(ev["h8_nll_mean_2048"]),
                "d_nll8_vs_m0": float(ev["h8_nll_mean_2048"] - h0),
                "h8_seq_abs_diff": float(ev["h8_seq_abs_diff_4096_vs_2048"]),
                "h8_seq_ess_med": float(ev["h8_seq_ess_med"]),
                "cap_lik": int(ev["smc_n_cap_hit_lik"]),
                "al_max_violation": float(w["al_max_violation"]),
                "n_r_infeasible_init": int(w["n_r_infeasible_at_init"]),
                "n_r_infeasible_final": int(w["n_r_infeasible_final"]),
                "n_r_at_hi": int(w["n_r_at_hi"]),
            }
        out[label] = rows
    return out


def main() -> None:
    pctx = CM.check_protocol()
    res = CM.load_json(CM.RESULT_PATH)
    val = CM.load_json(CM.VALIDATION_PATH)
    vc = val["checks"]

    gates = {
        "G1_preserve_12layer_and_data_pins_ok": bool(vc["preserve_12layer_and_data_pins_ok"]),
        "G2_protocol_and_strict_finite_ok": bool(vc["protocol_ok"] and vc["result_protocol_sha_match"] and vc["strict_finite_raw_ok"]),
        "G3_mceg_oracle_gauge_grad_and_h8seq_ok": bool(vc["mceg_oracle_engine_ok"] and vc["mceg_oracle_smc_ok"]),
        "G4_count_ll_sanity_and_certs_ok": bool(vc["count_ll_sanity_and_certs_ok"]),
        "G5_complete_300_fits_and_150_evals": bool(vc["complete_300_fits_and_150_evals"]),
        "G6_fitted_endpoint_torch_ad_and_feasibility_ok": bool(vc["fitted_endpoint_torch_ad_ok"] and vc["constrained_feasibility_and_r_ok"]),
        "G7_def_smc_1step_and_h8seq_stability_ok": bool(
            val["all_pass"] and vc["def_smc_1step_stability_ok"] and vc["def_smc_h8seq_stability_ok"] and vc["unified_cap_20_ok"]
        ),
    }
    all_pass = bool(all(gates.values()))

    slice_keys = [
        ("ext6_M8_d2", "ext6_M8_d2_d8", 2),
        ("ext6_M8_d8", "ext6_M8_d2_d8", 8),
        ("ext6_M16_d2", "ext6_M16_d2", 2),
        ("dev7_M8_d2", "dev7_M8_d2", 2),
    ]
    tables: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for label, sname, d in slice_keys:
        snode = res["slices"][sname]
        animals = CM.SLICES[sname]["animals"]
        tables[label] = _arm_table(snode, animals, d)
        paired[label] = _paired_vs_m0(snode, animals, d)

    csh_spot = _csh_spotlight(res)

    # S1-S4 symmetric summary
    s1_csh_summary = {
        arm: {
            lbl: {
                "stat_cov": csh_spot[lbl][arm]["stat_cov"],
                "max_K_jj": csh_spot[lbl][arm]["max_K_jj"],
                "max_log10_rse_50k": csh_spot[lbl][arm]["max_log10_rse_50k"],
                "d_nll1_vs_m0": csh_spot[lbl][arm]["d_nll1_vs_m0"],
            }
            for lbl in ("M8_d2", "M8_d8", "M16_d2")
        }
        for arm in CM.ARMS
    }

    hdr = CM.artifact_header(CM.SCHEMA_SCORE, pctx)
    payload = {
        **hdr,
        "gates": gates,
        "all_gates_pass": all_pass,
        "tables_strictly_separated": tables,
        "paired_vs_m0_crn": paired,
        "csh_zad_029_spotlight": csh_spot,
        "s1_csh_catastrophe_elimination": s1_csh_summary,
        "oracle_engine": res["oracle_engine"],
        "oracle_smc": res["oracle_smc"],
        "feasibility_diagnostics": val["feasibility"],
        "smc_diagnostics": val["smc_stability"],
        "all_finite": True,
    }
    CM.write_json_strict_atomic(CM.SCORE_PATH, payload)

    print(f"SCORE all_gates_pass={all_pass} gates={gates}", flush=True)
    for label, tbl in tables.items():
        print(f"\n=== SLICE: {label} (strictly separated) ===", flush=True)
        for arm in CM.ARMS:
            r = tbl[arm]
            rse_s = f"{r['max_rse_50k']:.3f}" if (r["max_rse_50k"] is not None and r["max_rse_50k"] < 1e4) else f"1e{r['max_log10_rse_50k']:.1f}"
            sc_s = f"{r['stat_cov_med']:.3f}" if (r["stat_cov_med"] is not None and r["stat_cov_med"] < 1e4) else f"{r['stat_cov_med']:.2e}"
            print(
                f"  {arm:16s} | nll1={r['nll1_mean']:.4f} nll8s={r['nll8_seq_mean']:.4f} | "
                f"stat={sc_s} off={r['stat_off_med']:.3f} roll={r['roll_cov_med']:.3f} vrm={r['vrmax_med']:.2f} | "
                f"maxK={r['max_K_jj_across']:.2f} rse={rse_s} viol={r['max_al_violation']:.1e} "
                f"rinf={r['n_r_infeasible_init_total']}->{r['n_r_infeasible_final_total']} "
                f"rhi={r['n_r_at_hi_total']} |h8d|={r['h8_seq_diff_max']:.5f}",
                flush=True,
            )
    print("\n=== CSH_ZAD_029 SPOTLIGHT ===", flush=True)
    for lbl, rows in csh_spot.items():
        print(f"  [{lbl}]", flush=True)
        for arm in CM.ARMS:
            x = rows[arm]
            rse_s = f"{x['max_rse_50k']:.3f}" if (x["max_rse_50k"] is not None and x["max_rse_50k"] < 1e4) else f"1e{x['max_log10_rse_50k']:.1f}"
            sc_s = f"{x['stat_cov']:.3f}" if (x["stat_cov"] is not None and x["stat_cov"] < 1e4) else f"{x['stat_cov']:.2e}"
            print(
                f"    {arm:16s} | K={x['max_K_jj']:.3f} rse={rse_s} stat={sc_s} roll={x['roll_cov']:.3f} "
                f"nll1={x['nll1']:.4f}({x['d_nll1_vs_m0']:+.4f}) h8s={x['nll8_seq']:.4f}({x['d_nll8_vs_m0']:+.4f}) cap={x['cap_lik']}",
                flush=True,
            )
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

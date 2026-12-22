"""Scoring, E1-E4 replication endpoints, & 7-mouse dev comparison (etgi_v2_ext1)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_ext1_common as CE


def _med(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _curve_table(animals_out: dict[str, Any], cname: str, h0_key: str, gap240: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    h0_nll, h0_sc, h0_off, h0_vrm, h0_pks, h0_pc90, h0_rhi = [], [], [], [], [], [], 0
    for a in CE.EXT_ANIMALS:
        h0 = animals_out[a]["h0_nb"][h0_key]
        h0_nll.append(h0["eval_nll"]); h0_sc.append(h0["stat_cov_frob_rel_eval"])
        h0_off.append(h0["stat_offdiag_frob_rel_eval"]); h0_vrm.append(h0["var_ratio_max_vs_eval"])
        h0_pks.append(h0["pit_ks_stat"]); h0_pc90.append(h0["pit_cov90"]); h0_rhi += int(h0["n_r_at_hi"])
    out["0"] = {
        "nll1_mean": _mean(h0_nll), "nll4_mean": None, "nll8_mean": None,
        "stat_cov_med": _med(h0_sc), "stat_off_med": _med(h0_off), "vrmax_med": _med(h0_vrm),
        "roll_cov_med": None, "roll_off_med": None, "cond_cov_med": None, "cond_unc_cov_med": None,
        "cum8_cov_med": None, "cum8_unc_cov_med": None, "cum8_bias_frac_med": None,
        "pit_ks_med": _med(h0_pks), "pit_cov90_med": _med(h0_pc90),
        "eff_rank_pr_med": 0.0, "s_max_med": 0.0, "n_r_at_hi_total": h0_rhi,
        "smc_abs_diff_max": None, "h8_abs_diff_max": None, "h8_path_ess_med": None, "smc_min_ess_min": None,
        "rollout_cap_total": 0, "cap_lik_total": 0, "cap_mom_total": 0,
    }
    for d in CE.DIMS:
        n1, n4, n8, sc, off, vrm, rc, roff, cc, cu, u8, u8u, b8, pks, pc90, epr, smax, h8e = ([] for _ in range(18))
        rhi = 0; smax_df = 0.0; hmax_df = 0.0; min_ess = float("inf"); rcap = 0; clik = 0; cmom = 0
        for a in CE.EXT_ANIMALS:
            node = animals_out[a]["ext_a_reg_gap240"][str(d)] if gap240 else animals_out[a]["conditions"][cname]["by_d"][str(d)]["winner"]
            ev = node["eval"]; pp = ev["predictive_and_pit"]; st = ev["stationary"]; rl = ev["rollout"]
            n1.append(ev["eval_nll"]); n4.append(pp["multistep_nll"]["4"]); n8.append(ev["h8_nll_mean_2048"])
            sc.append(st["cov_frob_rel_eval"]); off.append(st["offdiag_cov_frob_rel_eval"]); vrm.append(st["var_ratio_max_vs_eval"])
            rc.append(rl["roll_cov_frob_med"]); roff.append(rl["roll_offdiag_frob_med"])
            cc.append(pp["cond_cov_frob_rel"]); cu.append(pp["cond_unc_cov_frob_rel"])
            u8.append(pp["cum8_cov_frob_rel"]); u8u.append(pp["cum8_unc_cov_frob_rel"]); b8.append(pp["cum8_mean_bias_frac"])
            pks.append(pp["pit_ks_stat"]); pc90.append(pp["pit_cov90"])
            epr.append(node["eff_rank_pr"]); smax.append(max(node["s_abs_sorted"]))
            h8e.append(ev["h8_path_ess_med"]); rhi += int(node["n_r_at_hi"])
            smax_df = max(smax_df, float(ev["smc_abs_diff_4096_vs_2048"]))
            hmax_df = max(hmax_df, float(ev["h8_abs_diff_4096_vs_2048"]))
            min_ess = min(min_ess, float(ev["smc_min_ess"]))
            rcap += int(rl["rollout_n_rate_capped"]); clik += int(ev["smc_n_cap_hit_lik"]); cmom += int(ev["smc_n_cap_hit_mom"])
        out[str(d)] = {
            "nll1_mean": _mean(n1), "nll4_mean": _mean(n4), "nll8_mean": _mean(n8),
            "stat_cov_med": _med(sc), "stat_off_med": _med(off), "vrmax_med": _med(vrm),
            "roll_cov_med": _med(rc), "roll_off_med": _med(roff),
            "cond_cov_med": _med(cc), "cond_unc_cov_med": _med(cu),
            "cum8_cov_med": _med(u8), "cum8_unc_cov_med": _med(u8u), "cum8_bias_frac_med": _med(b8),
            "pit_ks_med": _med(pks), "pit_cov90_med": _med(pc90),
            "eff_rank_pr_med": _med(epr), "s_max_med": _med(smax), "n_r_at_hi_total": rhi,
            "smc_abs_diff_max": smax_df, "h8_abs_diff_max": hmax_df, "h8_path_ess_med": _med(h8e),
            "smc_min_ess_min": float(min_ess), "rollout_cap_total": rcap,
            "cap_lik_total": clik, "cap_mom_total": cmom,
        }
    return out


def _opt_d(animals_out: dict[str, Any], cname: str, gap240: bool = False) -> dict[str, Any]:
    per = {}; sep_ns = 0; sep_nr = 0; sep_n8r = 0
    for a in CE.EXT_ANIMALS:
        def _ev(d: int):
            return animals_out[a]["ext_a_reg_gap240"][str(d)]["eval"] if gap240 else animals_out[a]["conditions"][cname]["by_d"][str(d)]["winner"]["eval"]
        dn1 = min(CE.DIMS, key=lambda d: _ev(d)["eval_nll"])
        dn8 = min(CE.DIMS, key=lambda d: _ev(d)["h8_nll_mean_2048"])
        dsc = min(CE.DIMS, key=lambda d: _ev(d)["stationary"]["cov_frob_rel_eval"])
        drc = min(CE.DIMS, key=lambda d: _ev(d)["rollout"]["roll_cov_frob_med"])
        if dn1 != dsc: sep_ns += 1
        if dn1 != drc: sep_nr += 1
        if dn8 != drc: sep_n8r += 1
        per[a] = {"d_opt_nll1": int(dn1), "d_opt_nll8": int(dn8), "d_opt_stat_cov": int(dsc), "d_opt_roll_cov": int(drc)}
    return {
        "n_sep_nll1_vs_stat": sep_ns,
        "n_sep_nll1_vs_roll": sep_nr,
        "n_sep_nll8_vs_roll": sep_n8r,
        "per_animal": per,
    }


def _paired_reg_vs_unreg(animals_out: dict[str, Any], d: int) -> dict[str, Any]:
    dn1, se1, dn8, se8, dsc, drc, dvr = [], [], [], [], [], [], []
    n_sc_imp = 0; n_rc_imp = 0; n_n1_safe = 0; rhi_u = 0; rhi_r = 0
    per = {}
    for a in CE.EXT_ANIMALS:
        wr = animals_out[a]["conditions"]["Ext_A_Reg"]["by_d"][str(d)]["winner"]
        wu = animals_out[a]["conditions"]["Ext_A_Unreg"]["by_d"][str(d)]["winner"]
        evr = wr["eval"]; evu = wu["eval"]
        diff1 = np.asarray(evr["eval_nll_seeds_2048"]) - np.asarray(evu["eval_nll_seeds_2048"])
        m1 = float(np.mean(diff1)); s1 = float(np.std(diff1, ddof=1) / math.sqrt(diff1.size))
        diff8 = np.asarray(evr["h8_nll_seeds_2048"]) - np.asarray(evu["h8_nll_seeds_2048"])
        m8 = float(np.mean(diff8)); s8 = float(np.std(diff8, ddof=1) / math.sqrt(diff8.size))
        sc_d = float(evr["stationary"]["cov_frob_rel_eval"]) - float(evu["stationary"]["cov_frob_rel_eval"])
        rc_d = float(evr["rollout"]["roll_cov_frob_med"]) - float(evu["rollout"]["roll_cov_frob_med"])
        vr_d = float(evr["stationary"]["var_ratio_max_vs_eval"]) - float(evu["stationary"]["var_ratio_max_vs_eval"])
        rhi_r += int(wr["n_r_at_hi"]); rhi_u += int(wu["n_r_at_hi"])
        dn1.append(m1); se1.append(s1); dn8.append(m8); se8.append(s8); dsc.append(sc_d); drc.append(rc_d); dvr.append(vr_d)
        if sc_d < 0.0: n_sc_imp += 1
        if rc_d < 0.0: n_rc_imp += 1
        if abs(m1) <= 0.005: n_n1_safe += 1
        per[a] = {"d_nll1": m1, "crn_se_nll1": s1, "d_stat_cov": sc_d, "d_roll_cov": rc_d, "rhi_unreg": int(wu["n_r_at_hi"]), "rhi_reg": int(wr["n_r_at_hi"])}
    return {
        "d": int(d),
        "mean_d_nll1": float(np.mean(dn1)),
        "cohort_crn_se_nll1": float(math.sqrt(sum(x * x for x in se1)) / float(len(se1))),
        "n_abs_d_nll1_le_0005": n_n1_safe,
        "mean_d_nll8": float(np.mean(dn8)),
        "cohort_crn_se_nll8": float(math.sqrt(sum(x * x for x in se8)) / float(len(se8))),
        "med_d_stat_cov": float(np.median(dsc)), "n_stat_better_of_6": n_sc_imp,
        "med_d_roll_cov": float(np.median(drc)), "n_roll_better_of_6": n_rc_imp,
        "med_d_vrmax": float(np.median(dvr)),
        "rhi_unreg_total": rhi_u, "rhi_reg_total": rhi_r,
        "per_animal": per,
    }


def _paired_gap240_vs_gap60(animals_out: dict[str, Any], d: int) -> dict[str, Any]:
    dn1, dn8, dsc, drc, dc8u, db8 = [], [], [], [], [], []
    for a in CE.EXT_ANIMALS:
        e240 = animals_out[a]["ext_a_reg_gap240"][str(d)]["eval"]
        e60 = animals_out[a]["conditions"]["Ext_A_Reg"]["by_d"][str(d)]["winner"]["eval"]
        dn1.append(float(e240["eval_nll"]) - float(e60["eval_nll"]))
        dn8.append(float(e240["h8_nll_mean_2048"]) - float(e60["h8_nll_mean_2048"]))
        dsc.append(float(e240["stationary"]["cov_frob_rel_eval"]) - float(e60["stationary"]["cov_frob_rel_eval"]))
        drc.append(float(e240["rollout"]["roll_cov_frob_med"]) - float(e60["rollout"]["roll_cov_frob_med"]))
        dc8u.append(float(e240["predictive_and_pit"]["cum8_unc_cov_frob_rel"]) - float(e60["predictive_and_pit"]["cum8_unc_cov_frob_rel"]))
        db8.append(float(e240["predictive_and_pit"]["cum8_mean_bias_frac"]) - float(e60["predictive_and_pit"]["cum8_mean_bias_frac"]))
    return {
        "d": int(d),
        "mean_d_nll1": float(np.mean(dn1)),
        "mean_d_nll8": float(np.mean(dn8)),
        "med_d_stat_cov": float(np.median(dsc)),
        "med_d_roll_cov": float(np.median(drc)),
        "med_d_cum8_unc": float(np.median(dc8u)),
        "med_d_bias8": float(np.median(db8)),
    }


def main() -> None:
    pctx = CE.check_protocol()
    res = CE.load_json(CE.RESULT_PATH)
    val = CE.load_json(CE.VALIDATION_PATH)
    vc = val["checks"]

    gates = {
        "G1_preserve_11layer_and_ext_pins_ok": bool(vc["preserve_11layer_and_ext_pins_ok"]),
        "G2_protocol_and_strict_finite_ok": bool(vc["protocol_ok"] and vc["result_protocol_sha_match"] and vc["strict_finite_raw_ok"]),
        "G3_ext1_oracle_reverify_ok": bool(vc["ext1_oracle_reverify_ok"]),
        "G4_count_ll_sanity_and_certs_ok": bool(vc["count_ll_sanity_and_certs_ok"]),
        "G5_complete_144_fits_and_96_evals": bool(vc["complete_144_fits_and_96_evals"]),
        "G6_fitted_endpoint_torch_ad_ok": bool(vc["fitted_endpoint_torch_ad_ok"]),
        "G7_def_smc_stability_and_cap_ok": bool(val["all_pass"] and vc["def_smc_stability_ok"] and vc["unified_cap_20_ok"]),
    }
    all_pass = bool(all(gates.values()))

    ao = res["animals"]
    curves = {
        "Ext_A_Unreg": _curve_table(ao, "Ext_A_Unreg", "M8_Gap60", gap240=False),
        "Ext_A_Reg": _curve_table(ao, "Ext_A_Reg", "M8_Gap60", gap240=False),
        "Ext_B_M16_Reg": _curve_table(ao, "Ext_B_M16_Reg", "M16_Gap60", gap240=False),
        "Ext_A_Reg_Gap240": _curve_table(ao, "Ext_A_Reg", "M8_Gap240", gap240=True),
    }
    opt_d = {
        "Ext_A_Unreg": _opt_d(ao, "Ext_A_Unreg", gap240=False),
        "Ext_A_Reg": _opt_d(ao, "Ext_A_Reg", gap240=False),
        "Ext_B_M16_Reg": _opt_d(ao, "Ext_B_M16_Reg", gap240=False),
        "Ext_A_Reg_Gap240": _opt_d(ao, "Ext_A_Reg", gap240=True),
    }
    e1_reg_vs_unreg = {str(d): _paired_reg_vs_unreg(ao, d) for d in CE.DIMS}
    e4_gap240_vs_60 = {str(d): _paired_gap240_vs_gap60(ao, d) for d in CE.DIMS}

    # Side-by-side reference from sealed 7-mouse dev cohort (Phase 3 Unreg + Phase 4 clean Def-SMC Reg/M16)
    r3_sc = CE.load_json(CE.ROOT / "results/magi_hg/etgi_v2_real3_score.json")
    r4_sc = CE.load_json(CE.ROOT / "results/magi_hg/etgi_v2_real4_score.json")
    dev7_ref = {
        "P2_A_Unreg_p3": {ds: {"nll1": r3_sc["curves_all_7"]["P2_A_Unreg"][ds]["eval_nll_1_mean"], "stat_cov": r3_sc["curves_all_7"]["P2_A_Unreg"][ds]["stat_cov_frob_med"], "r_hi": r3_sc["curves_all_7"]["P2_A_Unreg"][ds]["n_r_at_hi_total"]} for ds in ("0", "1", "2", "4", "8")},
        "P2_A_Reg_p4_def": {ds: {"nll1": r4_sc["real3_reval_all_7"]["P2_A_Reg"][ds]["nll1_mean"], "stat_cov": r4_sc["real3_reval_all_7"]["P2_A_Reg"][ds]["stat_cov_med"], "roll_cov": r4_sc["real3_reval_all_7"]["P2_A_Reg"][ds]["roll_cov_med"], "PR": r4_sc["real3_reval_all_7"]["P2_A_Reg"][ds]["eff_rank_pr_med"], "r_hi": r4_sc["real3_reval_all_7"]["P2_A_Reg"][ds]["n_r_at_hi_total"]} for ds in ("0", "1", "2", "4", "8")},
        "P2_B_M16_Reg_p4_def": {ds: {"nll1": r4_sc["real3_reval_all_7"]["P2_B_M16_Reg"][ds]["nll1_mean"], "stat_cov": r4_sc["real3_reval_all_7"]["P2_B_M16_Reg"][ds]["stat_cov_med"], "roll_cov": r4_sc["real3_reval_all_7"]["P2_B_M16_Reg"][ds]["roll_cov_med"], "PR": r4_sc["real3_reval_all_7"]["P2_B_M16_Reg"][ds]["eff_rank_pr_med"], "r_hi": r4_sc["real3_reval_all_7"]["P2_B_M16_Reg"][ds]["n_r_at_hi_total"]} for ds in ("0", "1", "2", "4", "8")},
        "sep_p4_def": r4_sc["real3_reval_opt_d"],
    }

    endpoints_summary = {
        "E1_g5_rescue_d2": {
            "n_stat_better": e1_reg_vs_unreg["2"]["n_stat_better_of_6"],
            "n_roll_better": e1_reg_vs_unreg["2"]["n_roll_better_of_6"],
            "n_nll1_within_0005": e1_reg_vs_unreg["2"]["n_abs_d_nll1_le_0005"],
            "rhi_unreg_to_reg": [e1_reg_vs_unreg["2"]["rhi_unreg_total"], e1_reg_vs_unreg["2"]["rhi_reg_total"]],
            "replicated_5of6_stat": bool(e1_reg_vs_unreg["2"]["n_stat_better_of_6"] >= 5),
        },
        "E1_g5_rescue_d8": {
            "n_stat_better": e1_reg_vs_unreg["8"]["n_stat_better_of_6"],
            "n_roll_better": e1_reg_vs_unreg["8"]["n_roll_better_of_6"],
            "n_nll1_within_0005": e1_reg_vs_unreg["8"]["n_abs_d_nll1_le_0005"],
            "rhi_unreg_to_reg": [e1_reg_vs_unreg["8"]["rhi_unreg_total"], e1_reg_vs_unreg["8"]["rhi_reg_total"]],
            "replicated_5of6_stat": bool(e1_reg_vs_unreg["8"]["n_stat_better_of_6"] >= 5),
        },
        "E2_dual_sep": {k: {"n_sep_nll1_vs_stat": v["n_sep_nll1_vs_stat"], "n_sep_nll1_vs_roll": v["n_sep_nll1_vs_roll"], "n_sep_nll8_vs_roll": v["n_sep_nll8_vs_roll"]} for k, v in opt_d.items()},
        "E3_m16_vs_m8_d8": {
            "m8_nll1_best_d": min(CE.DIMS, key=lambda d: curves["Ext_A_Reg"][str(d)]["nll1_mean"]),
            "m16_nll1_best_d": min(CE.DIMS, key=lambda d: curves["Ext_B_M16_Reg"][str(d)]["nll1_mean"]),
            "m8_pr_d8": curves["Ext_A_Reg"]["8"]["eff_rank_pr_med"],
            "m16_pr_d8": curves["Ext_B_M16_Reg"]["8"]["eff_rank_pr_med"],
        },
    }

    hdr = CE.artifact_header(CE.SCHEMA_SCORE, pctx)
    payload = {
        **hdr,
        "gates": gates,
        "all_gates_pass": all_pass,
        "curves": curves,
        "optimal_d_summary": opt_d,
        "e1_reg_vs_unreg": e1_reg_vs_unreg,
        "e4_gap240_vs_gap60": e4_gap240_vs_60,
        "endpoints_summary": endpoints_summary,
        "dev7_reference": dev7_ref,
        "smc_diagnostics": val["smc_stability"],
        "all_finite": True,
    }
    CE.write_json_strict_atomic(CE.SCORE_PATH, payload)

    print(f"SCORE all_gates_pass={all_pass} gates={gates}", flush=True)
    for cname, tbl in curves.items():
        print(f"\n=== 6 EXTERNAL MICE: {cname} (d=0,1,2,4,8) ===", flush=True)
        for ds in ("0", "1", "2", "4", "8"):
            r = tbl[ds]
            n8 = f"{r['nll8_mean']:.4f}" if r["nll8_mean"] is not None else "  —   "
            rc = f"{r['roll_cov_med']:.3f}" if r["roll_cov_med"] is not None else "  —  "
            b8 = f"{r['cum8_bias_frac_med']:.3f}" if r["cum8_bias_frac_med"] is not None else " —  "
            df = f"{r['smc_abs_diff_max']:.5f}" if r["smc_abs_diff_max"] is not None else "   —   "
            print(
                f"  d={ds} | nll1={r['nll1_mean']:.4f} nll8={n8} | stat={r['stat_cov_med']:.3f} off={r['stat_off_med']:.3f} "
                f"vrm={r['vrmax_med']:.2f} roll={rc} b8={b8} | PR={r['eff_rank_pr_med']:.2f} s_max={r['s_max_med']:.3f} "
                f"r_hi={r['n_r_at_hi_total']} |4k-2k|={df}",
                flush=True,
            )
        print(f"  SEP: {opt_d[cname]['n_sep_nll1_vs_stat']}/6 (stat) | {opt_d[cname]['n_sep_nll1_vs_roll']}/6 (roll) | {opt_d[cname]['n_sep_nll8_vs_roll']}/6 (nll8!=roll)", flush=True)
    print("\n=== E1: Ext_A_Reg - Ext_A_Unreg (CRN) ===", flush=True)
    for ds, x in e1_reg_vs_unreg.items():
        print(
            f"  d={ds}: d_nll1={x['mean_d_nll1']:+.5f}(se={x['cohort_crn_se_nll1']:.5f}, safe={x['n_abs_d_nll1_le_0005']}/6) | "
            f"d_stat={x['med_d_stat_cov']:+.3f}({x['n_stat_better_of_6']}/6) | d_roll={x['med_d_roll_cov']:+.3f}({x['n_roll_better_of_6']}/6) | "
            f"r_hi {x['rhi_unreg_total']}->{x['rhi_reg_total']}",
            flush=True,
        )
    print("\n=== E4: Gap240 - Gap60 (Ext_A_Reg) ===", flush=True)
    for ds, x in e4_gap240_vs_60.items():
        print(
            f"  d={ds}: d_nll1={x['mean_d_nll1']:+.4f} d_nll8={x['mean_d_nll8']:+.4f} | "
            f"d_stat={x['med_d_stat_cov']:+.3f} d_roll={x['med_d_roll_cov']:+.3f} d_c8u={x['med_d_cum8_unc']:+.3f} d_bias8={x['med_d_bias8']:+.3f}",
            flush=True,
        )
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

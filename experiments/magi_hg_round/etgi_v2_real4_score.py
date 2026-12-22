"""Scoring, 4x4 factorial tables, CRN paired deltas, & clean Phase 3 dual scaling (etgi_v2_real4)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real4_common as C4


def _med(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _summarize_fact_cell(animals_out: dict[str, Any], subset: tuple[str, ...], cname: str) -> dict[str, Any]:
    n1, n1_se, n8, n8_se = [], [], [], []
    sc, off, vrm, fano, z0, t10 = [], [], [], [], [], []
    cc, c_unc, c_bias, u8, u8_unc, u8_bias = [], [], [], [], [], []
    rc, roff, rl1, rpsd, ev95, eo95 = [], [], [], [], [], []
    pks, pc90, smax, h8ess, damp = [], [], [], [], []
    rhi = 0; cap_lik = 0; cap_mom = 0; rcap = 0; nb_bnd = 0
    for a in subset:
        w = animals_out[a]["factorial"][cname]["winner"]
        ev = w["eval"]; pp = ev["predictive_and_pit"]; st = ev["stationary"]; rl = ev["rollout"]
        n1.append(ev["eval_nll"]); n1_se.append(ev["eval_nll_mc_se"])
        n8.append(ev["h8_nll_mean_2048"]); n8_se.append(ev["h8_nll_mc_se"])
        sc.append(st["cov_frob_rel_eval"]); off.append(st["offdiag_cov_frob_rel_eval"])
        vrm.append(st["var_ratio_max_vs_eval"]); fano.append(st["fano_med_rel_eval"])
        z0.append(st["zero_rate_mae_eval"]); t10.append(st["tail_mae_eval"]["10"])
        cc.append(pp["cond_cov_frob_rel"]); c_unc.append(pp["cond_unc_cov_frob_rel"]); c_bias.append(pp["cond_mean_bias_frac"])
        u8.append(pp["cum8_cov_frob_rel"]); u8_unc.append(pp["cum8_unc_cov_frob_rel"]); u8_bias.append(pp["cum8_mean_bias_frac"])
        rc.append(rl["roll_cov_frob_med"]); roff.append(rl["roll_offdiag_frob_med"])
        rl1.append(rl["roll_lag1_frob_med"]); rpsd.append(rl["roll_psd_log_mae_med"])
        ev95.append(rl["env95_var_cov"]); eo95.append(rl["env95_offdiag_cov"])
        pks.append(pp["pit_ks_stat"]); pc90.append(pp["pit_cov90"])
        smax.append(max(w["s_abs_sorted"])); h8ess.append(ev["h8_path_ess_med"])
        rhi += int(w["n_r_at_hi"]); cap_lik += int(ev["smc_n_cap_hit_lik"]); cap_mom += int(ev["smc_n_cap_hit_mom"])
        rcap += int(rl["rollout_n_rate_capped"])
        if w["drift_diag"] is not None:
            damp.append(w["drift_diag"]["drift_amp_max"])
            nb_bnd += int(w["drift_diag"]["n_beta_at_bound"])
    return {
        "cell": cname,
        "nll1_mean": _mean(n1), "nll1_mc_se_med": _med(n1_se),
        "nll8_mean": _mean(n8), "nll8_mc_se_med": _med(n8_se),
        "stat_cov_med": _med(sc), "stat_off_med": _med(off), "vrmax_med": _med(vrm),
        "stat_fano_med": _med(fano), "stat_z0_mae_med": _med(z0), "stat_t10_mae_med": _med(t10),
        "cond_cov_med": _med(cc), "cond_unc_cov_med": _med(c_unc), "cond_bias_frac_med": _med(c_bias),
        "cum8_cov_med": _med(u8), "cum8_unc_cov_med": _med(u8_unc), "cum8_bias_frac_med": _med(u8_bias),
        "roll_cov_med": _med(rc), "roll_off_med": _med(roff), "roll_l1_med": _med(rl1),
        "roll_psd_med": _med(rpsd), "env95_var_mean": _mean(ev95), "env95_off_mean": _mean(eo95),
        "pit_ks_med": _med(pks), "pit_cov90_med": _med(pc90),
        "s_max_med": _med(smax), "h8_path_ess_med": _med(h8ess),
        "drift_amp_max_med": _med(damp), "n_beta_at_bound_total": nb_bnd,
        "n_r_at_hi_total": rhi, "cap_lik_total": cap_lik, "cap_mom_total": cap_mom,
        "rollout_cap_total": rcap,
    }


def _build_4x4_table(animals_out: dict[str, Any], subset: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for T_s in C4.TRAIN_WINDOWS_S:
        ts = str(T_s)
        out[ts] = {}
        for reg in C4.FACTORIAL_REGIMES:
            cname = C4.FACTORIAL_GRID_MAP[ts][reg]
            row = _summarize_fact_cell(animals_out, subset, cname)
            row["is_alias_T110"] = bool(T_s == 110 and reg in ("TscaledReg", "Drift_TscaledReg"))
            out[ts][reg] = row
    return out


def _paired_crn_delta(animals_out: dict[str, Any], cname_a: str, cname_b: str) -> dict[str, Any]:
    """Paired delta (A - B) across all 7 mice with exact 5-seed CRN MC SEs."""
    dn1_list, se1_list = [], []
    dn8_list, se8_list = [], []
    dsc_list, drc_list, dc8u_list = [], [], []
    n_n1_imp = 0; n_sc_imp = 0; n_rc_imp = 0; n_c8u_imp = 0
    per_animal = {}
    for a in C4.ANIMALS:
        wa = animals_out[a]["factorial"][cname_a]["winner"]
        wb = animals_out[a]["factorial"][cname_b]["winner"]
        eva = wa["eval"]; evb = wb["eval"]
        s1a = np.asarray(eva["eval_nll_seeds_2048"], dtype=np.float64)
        s1b = np.asarray(evb["eval_nll_seeds_2048"], dtype=np.float64)
        d1 = s1a - s1b
        m1 = float(np.mean(d1)); se1 = float(np.std(d1, ddof=1) / math.sqrt(d1.size)) if d1.size > 1 else 0.0
        s8a = np.asarray(eva["h8_nll_seeds_2048"], dtype=np.float64)
        s8b = np.asarray(evb["h8_nll_seeds_2048"], dtype=np.float64)
        d8 = s8a - s8b
        m8 = float(np.mean(d8)); se8 = float(np.std(d8, ddof=1) / math.sqrt(d8.size)) if d8.size > 1 else 0.0
        dsc = float(eva["stationary"]["cov_frob_rel_eval"]) - float(evb["stationary"]["cov_frob_rel_eval"])
        drc = float(eva["rollout"]["roll_cov_frob_med"]) - float(evb["rollout"]["roll_cov_frob_med"])
        dc8u = float(eva["predictive_and_pit"]["cum8_unc_cov_frob_rel"]) - float(evb["predictive_and_pit"]["cum8_unc_cov_frob_rel"])
        dn1_list.append(m1); se1_list.append(se1)
        dn8_list.append(m8); se8_list.append(se8)
        dsc_list.append(dsc); drc_list.append(drc); dc8u_list.append(dc8u)
        if m1 < 0.0: n_n1_imp += 1
        if dsc < 0.0: n_sc_imp += 1
        if drc < 0.0: n_rc_imp += 1
        if dc8u < 0.0: n_c8u_imp += 1
        per_animal[a] = {
            "d_nll1": m1, "crn_mc_se_nll1": se1,
            "d_nll8": m8, "crn_mc_se_nll8": se8,
            "d_stat_cov": dsc, "d_roll_cov": drc, "d_cum8_unc": dc8u,
        }
    return {
        "A": cname_a, "B": cname_b,
        "mean_d_nll1": float(np.mean(dn1_list)),
        "cohort_crn_mc_se_nll1": float(math.sqrt(sum(x * x for x in se1_list)) / float(len(se1_list))),
        "n_nll1_better_of_7": n_n1_imp,
        "mean_d_nll8": float(np.mean(dn8_list)),
        "cohort_crn_mc_se_nll8": float(math.sqrt(sum(x * x for x in se8_list)) / float(len(se8_list))),
        "med_d_stat_cov": float(np.median(dsc_list)), "n_stat_better_of_7": n_sc_imp,
        "med_d_roll_cov": float(np.median(drc_list)), "n_roll_better_of_7": n_rc_imp,
        "med_d_cum8_unc": float(np.median(dc8u_list)), "n_cum8_unc_better_of_7": n_c8u_imp,
        "per_animal": per_animal,
    }


def _reval_curve_table(animals_out: dict[str, Any], subset: tuple[str, ...], cname: str, h0_key: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    h0_nll, h0_sc, h0_off, h0_vrm, h0_pks, h0_pc90, h0_rhi = [], [], [], [], [], [], 0
    for a in subset:
        h0 = animals_out[a]["h0_nb"][h0_key]
        h0_nll.append(h0["eval_nll"]); h0_sc.append(h0["stat_cov_frob_rel_eval"])
        h0_off.append(h0["stat_offdiag_frob_rel_eval"]); h0_vrm.append(h0["var_ratio_max_vs_eval"])
        h0_pks.append(h0["pit_ks_stat"]); h0_pc90.append(h0["pit_cov90"]); h0_rhi += int(h0["n_r_at_hi"])
    out["0"] = {
        "nll1_mean": _mean(h0_nll), "nll4_mean": None, "nll8_mean": None,
        "stat_cov_med": _med(h0_sc), "stat_off_med": _med(h0_off), "vrmax_med": _med(h0_vrm),
        "roll_cov_med": None, "roll_off_med": None, "cond_cov_med": None, "cond_unc_cov_med": None,
        "cum8_cov_med": None, "cum8_unc_cov_med": None, "pit_ks_med": _med(h0_pks), "pit_cov90_med": _med(h0_pc90),
        "eff_rank_pr_med": 0.0, "s_max_med": 0.0, "n_r_at_hi_total": h0_rhi,
        "smc_abs_diff_max": None, "h8_abs_diff_max": None, "h8_path_ess_med": None, "smc_min_ess_min": None,
    }
    for d in C4.DIMS:
        n1, n4, n8, sc, off, vrm, rc, roff, cc, c_unc, u8, u8_unc, pks, pc90, epr, smax, h8e = ([] for _ in range(17))
        rhi = 0; smax_df = 0.0; hmax_df = 0.0; min_ess = float("inf")
        for a in subset:
            de = animals_out[a]["real3_reval"][cname]["by_d"][str(d)]
            ev = de["eval"]; pp = ev["predictive_and_pit"]; st = ev["stationary"]; rl = ev["rollout"]
            n1.append(ev["eval_nll"]); n4.append(pp["multistep_nll"]["4"]); n8.append(ev["h8_nll_mean_2048"])
            sc.append(st["cov_frob_rel_eval"]); off.append(st["offdiag_cov_frob_rel_eval"]); vrm.append(st["var_ratio_max_vs_eval"])
            rc.append(rl["roll_cov_frob_med"]); roff.append(rl["roll_offdiag_frob_med"])
            cc.append(pp["cond_cov_frob_rel"]); c_unc.append(pp["cond_unc_cov_frob_rel"])
            u8.append(pp["cum8_cov_frob_rel"]); u8_unc.append(pp["cum8_unc_cov_frob_rel"])
            pks.append(pp["pit_ks_stat"]); pc90.append(pp["pit_cov90"])
            epr.append(de["eff_rank_pr"]); smax.append(max(de["s_abs_sorted"]))
            h8e.append(ev["h8_path_ess_med"]); rhi += int(de["n_r_at_hi"])
            smax_df = max(smax_df, float(ev["smc_abs_diff_4096_vs_2048"]))
            hmax_df = max(hmax_df, float(ev["h8_abs_diff_4096_vs_2048"]))
            min_ess = min(min_ess, float(ev["smc_min_ess"]))
        out[str(d)] = {
            "nll1_mean": _mean(n1), "nll4_mean": _mean(n4), "nll8_mean": _mean(n8),
            "stat_cov_med": _med(sc), "stat_off_med": _med(off), "vrmax_med": _med(vrm),
            "roll_cov_med": _med(rc), "roll_off_med": _med(roff),
            "cond_cov_med": _med(cc), "cond_unc_cov_med": _med(c_unc),
            "cum8_cov_med": _med(u8), "cum8_unc_cov_med": _med(u8_unc),
            "pit_ks_med": _med(pks), "pit_cov90_med": _med(pc90),
            "eff_rank_pr_med": _med(epr), "s_max_med": _med(smax), "n_r_at_hi_total": rhi,
            "smc_abs_diff_max": smax_df, "h8_abs_diff_max": hmax_df, "h8_path_ess_med": _med(h8e),
            "smc_min_ess_min": float(min_ess),
        }
    return out


def _opt_d_reval(animals_out: dict[str, Any], cname: str) -> dict[str, Any]:
    per = {}; sep_ns = 0; sep_nr = 0; sep_n8r = 0
    for a in C4.ANIMALS:
        bd = animals_out[a]["real3_reval"][cname]["by_d"]
        dn1 = min(C4.DIMS, key=lambda d: bd[str(d)]["eval"]["eval_nll"])
        dn8 = min(C4.DIMS, key=lambda d: bd[str(d)]["eval"]["h8_nll_mean_2048"])
        dsc = min(C4.DIMS, key=lambda d: bd[str(d)]["eval"]["stationary"]["cov_frob_rel_eval"])
        drc = min(C4.DIMS, key=lambda d: bd[str(d)]["eval"]["rollout"]["roll_cov_frob_med"])
        if dn1 != dsc: sep_ns += 1
        if dn1 != drc: sep_nr += 1
        if dn8 != drc: sep_n8r += 1
        per[a] = {"d_opt_nll1": int(dn1), "d_opt_nll8": int(dn8), "d_opt_stat_cov": int(dsc), "d_opt_roll_cov": int(drc)}
    return {"n_sep_nll1_vs_stat": sep_ns, "n_sep_nll1_vs_roll": sep_nr, "n_sep_nll8_vs_roll": sep_n8r, "per_animal": per}


def main() -> None:
    pctx = C4.check_protocol()
    res = C4.load_json(C4.RESULT_PATH)
    val = C4.load_json(C4.VALIDATION_PATH)
    vc = val["checks"]

    gates = {
        "G1_preserve_10layer_and_m8_35_ok": bool(vc["preserve_10layer_and_m8_35_ok"]),
        "G2_protocol_and_strict_finite_ok": bool(vc["protocol_ok"] and vc["result_protocol_sha_match"] and vc["strict_finite_raw_ok"]),
        "G3_p4_oracle_nb_stab_and_drift_ok": bool(vc["p4_oracle_nb_stab_and_drift_ok"]),
        "G4_p4_oracle_def_smc_ok": bool(vc["p4_oracle_def_smc_ok"]),
        "G5_count_ll_sanity_and_certs_ok": bool(vc["count_ll_sanity_and_certs_ok"]),
        "G6_complete_196_fits_and_154_evals": bool(vc["complete_196_fits_and_154_evals"]),
        "G7_independent_validation_ok": bool(
            val["all_pass"] and vc["fitted_endpoint_torch_spot_ok"] and vc["smc_stability_ok"] and vc["unified_cap_20_ok"]
        ),
    }
    all_pass = bool(all(gates.values()))

    ao = res["animals"]
    fact_all7 = _build_4x4_table(ao, C4.ANIMALS)
    fact_wc3 = _build_4x4_table(ao, C4.WHEEL_COMPLETE_ANIMALS)
    fact_tp = _build_4x4_table(ao, C4.TARGET_PAIR)
    fact_pl50 = _build_4x4_table(ao, ("PL050",))

    # Paired CRN deltas
    crn_deltas = {
        "reg_scaling_nodrift": {
            f"T{T_s}": _paired_crn_delta(ao, f"T{T_s}_TscaledReg", f"T{T_s}_FixedReg") for T_s in (220, 440, 880)
        },
        "reg_scaling_drift": {
            f"T{T_s}": _paired_crn_delta(ao, f"T{T_s}_Drift_TscaledReg", f"T{T_s}_Drift_FixedReg") for T_s in (220, 440, 880)
        },
        "drift_effect_fixed": {
            f"T{T_s}": _paired_crn_delta(ao, f"T{T_s}_Drift_FixedReg", f"T{T_s}_FixedReg") for T_s in C4.TRAIN_WINDOWS_S
        },
        "drift_effect_tscaled": {
            f"T{T_s}": _paired_crn_delta(ao, f"T{T_s}_Drift_TscaledReg", f"T{T_s}_TscaledReg") for T_s in (220, 440, 880)
        },
        "long_window_T880_vs_T110": {
            reg: _paired_crn_delta(ao, C4.FACTORIAL_GRID_MAP["880"][reg], C4.FACTORIAL_GRID_MAP["110"][reg])
            for reg in C4.FACTORIAL_REGIMES
        },
    }

    h0_map = {"P2_A_Reg": "M8_T110", "P2_B_M16_Reg": "M16_T110"}
    reval_all7 = {c: _reval_curve_table(ao, C4.ANIMALS, c, h0_map[c]) for c in C4.REAL3_REVAL_CONDS}
    reval_wc3 = {c: _reval_curve_table(ao, C4.WHEEL_COMPLETE_ANIMALS, c, h0_map[c]) for c in C4.REAL3_REVAL_CONDS}
    reval_tp = {c: _reval_curve_table(ao, C4.TARGET_PAIR, c, h0_map[c]) for c in C4.REAL3_REVAL_CONDS}
    reval_opt_d = {c: _opt_d_reval(ao, c) for c in C4.REAL3_REVAL_CONDS}

    # DY_009 P2_B_M16_Reg before (Phase 3 Gaussian proposal) vs after (Phase 4 Defensive Mixture)
    dy_before_after = {}
    for d in C4.DIMS:
        de = ao["DY_009"]["real3_reval"]["P2_B_M16_Reg"]["by_d"][str(d)]
        ev = de["eval"]
        dy_before_after[str(d)] = {
            "phase3_nll": de["phase3_eval_nll"],
            "phase3_abs_diff": de["phase3_smc_abs_diff"],
            "phase3_min_ess": de["phase3_smc_min_ess"],
            "phase4_nll_2048": ev["eval_nll"],
            "phase4_nll_4096": ev["eval_nll_4096"],
            "phase4_abs_diff": ev["smc_abs_diff_4096_vs_2048"],
            "phase4_min_ess": ev["smc_min_ess"],
            "phase4_mean_ess": ev["smc_mean_ess"],
            "delta_nll_p4_minus_p3": ev["eval_nll"] - de["phase3_eval_nll"],
        }

    hdr = C4.artifact_header(C4.SCHEMA_SCORE, pctx)
    payload = {
        **hdr,
        "gates": gates,
        "all_gates_pass": all_pass,
        "factorial_4x4_all_7": fact_all7,
        "factorial_4x4_wheel_3": fact_wc3,
        "factorial_4x4_target_pair": fact_tp,
        "factorial_4x4_pl050": fact_pl50,
        "crn_paired_deltas": crn_deltas,
        "real3_reval_all_7": reval_all7,
        "real3_reval_wheel_3": reval_wc3,
        "real3_reval_target_pair": reval_tp,
        "real3_reval_opt_d": reval_opt_d,
        "dy009_m16_before_after": dy_before_after,
        "smc_diagnostics": val["smc_stability"],
        "all_finite": True,
    }
    C4.write_json_strict_atomic(C4.SCORE_PATH, payload)

    print(f"SCORE all_gates_pass={all_pass} gates={gates}", flush=True)
    print("\n=== ALL 7 MICE: 4x4 FACTORIAL (d=2, M=8) ===", flush=True)
    for T_s in C4.TRAIN_WINDOWS_S:
        for reg in C4.FACTORIAL_REGIMES:
            r = fact_all7[str(T_s)][reg]
            tag = "*" if r["is_alias_T110"] else " "
            da = f"{r['drift_amp_max_med']:.2f}" if r["drift_amp_max_med"] is not None else " —  "
            print(
                f"  T{T_s}{tag} {reg:16s} | nll1={r['nll1_mean']:.4f} nll8={r['nll8_mean']:.4f} | "
                f"stat={r['stat_cov_med']:.3f} off={r['stat_off_med']:.3f} vrm={r['vrmax_med']:.2f} roll={r['roll_cov_med']:.3f} | "
                f"c8={r['cum8_cov_med']:.3f} c8u={r['cum8_unc_cov_med']:.3f} b8={r['cum8_bias_frac_med']:.3f} | "
                f"drift={da} rhi={r['n_r_at_hi_total']} h8ESS={r['h8_path_ess_med']:.1f}",
                flush=True,
            )
    print("\n=== PL050: 4x4 FACTORIAL ===", flush=True)
    for T_s in C4.TRAIN_WINDOWS_S:
        for reg in C4.FACTORIAL_REGIMES:
            r = fact_pl50[str(T_s)][reg]
            da = f"{r['drift_amp_max_med']:.2f}" if r["drift_amp_max_med"] is not None else " —  "
            print(
                f"  T{T_s} {reg:16s} | nll1={r['nll1_mean']:.4f} stat={r['stat_cov_med']:.3f} "
                f"vrm={r['vrmax_med']:.2f} roll={r['roll_cov_med']:.3f} c8u={r['cum8_unc_cov_med']:.3f} b8={r['cum8_bias_frac_med']:.3f} drift={da}",
                flush=True,
            )
    print("\n=== CLEAN OFFICIAL DEF-SMC PHASE 3 REVAL (ALL 7 MICE) ===", flush=True)
    for cname in C4.REAL3_REVAL_CONDS:
        print(f"  -- {cname} --", flush=True)
        for ds in ("0", "1", "2", "4", "8"):
            r = reval_all7[cname][ds]
            n8 = f"{r['nll8_mean']:.4f}" if r["nll8_mean"] is not None else "  —   "
            rc = f"{r['roll_cov_med']:.3f}" if r["roll_cov_med"] is not None else "  —  "
            df = f"{r['smc_abs_diff_max']:.5f}" if r["smc_abs_diff_max"] is not None else "   —   "
            print(f"    d={ds} | nll1={r['nll1_mean']:.4f} nll8={n8} | stat={r['stat_cov_med']:.3f} roll={rc} | max|4k-2k|={df} PR={r['eff_rank_pr_med']:.2f}", flush=True)
        print(f"    SEP: {reval_opt_d[cname]}", flush=True)
    print("\n=== DY_009 P2_B_M16_Reg BEFORE vs AFTER ===", flush=True)
    for ds, row in dy_before_after.items():
        print(f"  d={ds}: P3={row['phase3_nll']:.5f}(diff={row['phase3_abs_diff']:.5f}) -> P4={row['phase4_nll_2048']:.5f}(diff={row['phase4_abs_diff']:.5f}) delta={row['delta_nll_p4_minus_p3']:+.5f}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

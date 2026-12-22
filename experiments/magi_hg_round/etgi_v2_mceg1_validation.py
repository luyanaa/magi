"""Independent verification audit for ETGI v2 MCEG1 (etgi_v2_mceg1)."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import etgi_v2_mceg1_common as CM
from experiments.magi_hg_round import etgi_v2_mceg1_engine as MCE


def main() -> None:
    prereq = CM.check_prerequisites()
    pctx = CM.check_protocol()
    pbad = CM.scan_json_nonfinite_tokens(CM.PROTOCOL_PATH) if CM.PROTOCOL_PATH.is_file() else ["missing"]
    rbad = CM.scan_json_nonfinite_tokens(CM.RESULT_PATH) if CM.RESULT_PATH.is_file() else ["missing"]
    res = CM.load_json(CM.RESULT_PATH)

    anom = 0
    cert_fail = []
    feas_fail = []
    rinf_fail = []
    n_fits = 0
    n_evals = 0
    by_slice_counts: dict[str, dict[str, int]] = {}
    smc_max = 0.0
    h8_seq_max = 0.0
    smc_bad = []
    h8_bad = []
    min_ess_all = float("inf")
    h8_ess_min_all = float("inf")
    h8_ess_med_min = float("inf")
    cap_lik_tot = 0
    cap_mom_tot = 0
    cap_unified_ok = True
    max_al_viol_constrained = 0.0

    for sname, snode in res["slices"].items():
        sf = 0; se = 0
        for an in CM.SLICES[sname]["animals"]:
            ad = snode["animals"][an]
            for ds, dm in ad["by_d"].items():
                for arm, ae in dm.items():
                    n_fits += len(ae["all_starts"])
                    sf += len(ae["all_starts"])
                    for st in ae["all_starts"]:
                        if st["positive_count_ll_anomaly"]:
                            anom += 1
                        if not (st["ok"] and st["cert_ok"]):
                            cert_fail.append(f"{sname}:{an}:d{ds}:{arm}:s{st['start_idx']}")
                    w = ae["winner"]
                    if w is None:
                        continue
                    n_evals += 1
                    se += 1
                    tag = f"{sname}:{an}:d{ds}:{arm}"
                    if arm in CM.CONSTRAINED_ARMS:
                        viol = float(w["al_max_violation"])
                        max_al_viol_constrained = max(max_al_viol_constrained, viol)
                        if viol > CM.FEAS_HARD_GATE_TOL:
                            feas_fail.append({"tag": tag, "al_max_violation": viol})
                    if arm in CM.FANO_CONSTRAINED_ARMS:
                        if int(w["n_r_infeasible_final"]) != 0:
                            rinf_fail.append({"tag": tag, "n_r_infeasible_final": int(w["n_r_infeasible_final"])})
                    ev = w["eval"]
                    d1 = float(ev["smc_abs_diff_4096_vs_2048"])
                    d8 = float(ev["h8_seq_abs_diff_4096_vs_2048"])
                    smc_max = max(smc_max, d1)
                    h8_seq_max = max(h8_seq_max, d8)
                    min_ess_all = min(min_ess_all, float(ev["smc_min_ess"]))
                    h8_ess_min_all = min(h8_ess_min_all, float(ev["h8_seq_ess_min"]))
                    h8_ess_med_min = min(h8_ess_med_min, float(ev["h8_seq_ess_med"]))
                    cap_lik_tot += int(ev["smc_n_cap_hit_lik"])
                    cap_mom_tot += int(ev["smc_n_cap_hit_mom"])
                    if float(ev["smc_log_rate_cap_unified"]) != CM.SMC_LOG_RATE_CAP:
                        cap_unified_ok = False
                    if d1 > CM.SMC_STABILITY_TOL:
                        smc_bad.append({"tag": tag, "diff": d1})
                    if d8 > CM.H8_SEQ_STABILITY_TOL:
                        h8_bad.append({"tag": tag, "diff": d8})
        by_slice_counts[sname] = {"fits": sf, "winners_evals": se}

    counts_ok = (
        n_fits == CM.EXPECTED_TOTAL_FITS
        and n_evals == CM.EXPECTED_TOTAL_EVALS
        and all(
            by_slice_counts.get(s, {}).get("fits") == CM.EXPECTED_SLICE_FITS[s]
            and by_slice_counts.get(s, {}).get("winners_evals") == CM.EXPECTED_SLICE_WINNERS[s]
            for s in CM.SLICES
        )
    )

    # 6 fitted-endpoint dense PyTorch AD spot checks using saved al_lam/al_rho (T=24 slice)
    ext_man = CM.load_json(CM.EXT1_MANIFEST_PATH)
    dev_man = CM.load_json(CM.M8_MANIFEST_PATH)
    spot_targets = [
        ("ext6_M8_d2_d8", "CSH_ZAD_029", 2, "M1_K_Hard"),
        ("ext6_M8_d2_d8", "CSH_ZAD_029", 8, "M2_Fano_Hard"),
        ("ext6_M8_d2_d8", "ZM_2240", 2, "M3_Var_Soft"),
        ("ext6_M16_d2", "CSH_ZAD_029", 2, "M4_MeanFano_Hard"),
        ("ext6_M16_d2", "KS094", 2, "M5_MultiObj"),
        ("dev7_M8_d2", "DY_009", 2, "M5_MultiObj"),
    ]
    spot_checks = []
    spot_max = 0.0
    spot_ok = True
    for sname, an, d, arm in spot_targets:
        scfg = CM.SLICES[sname]
        pd = CM.load_slice_panel(scfg["cohort"], an, int(scfg["M"]), ext_man, dev_man)
        Yf = pd["Y_fit"]
        budget = CM.compute_training_moment_budget(Yf, scfg["cohort"], an, int(scfg["M"]))
        Ys = Yf[:24]
        w = res["slices"][sname]["animals"][an]["by_d"][str(d)][arm]["winner"]
        xf = np.asarray(w["raw_final"], dtype=np.float64)
        al_lam = np.asarray(w["al_lam"], dtype=np.float64) if w["al_lam"] else None
        al_rho = float(w["al_rho"])
        mod = MCE.E4.ModelNDLap2Grad(Ys, d, "nb", CM.DT_250MS)
        ev = MCE.eval_mceg_obj_grad(mod, xf, arm, budget, al_lam=al_lam, al_rho=al_rho, warm=False)
        gt = MCE.torch_dense_mceg_grad_nd(Ys, d, xf, CM.DT_250MS, ev["ev"]["z_mode"], arm, budget, al_lam, al_rho)
        err = MCE.E4._rel_err(ev["grad_scaled_al"], gt)
        spot_max = max(spot_max, err)
        ok_i = bool(err <= CM.ORACLE_TORCH_REL_TOL)
        spot_ok = spot_ok and ok_i
        spot_checks.append({
            "tag": f"{sname}:{an}:d{d}:{arm}:T24",
            "al_rho": al_rho,
            "al_max_violation": float(w["al_max_violation"]),
            "rel_err_vs_torch": float(err),
            "ok": ok_i,
        })

    checks = {
        "preserve_12layer_and_data_pins_ok": bool(prereq["ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "result_protocol_sha_match": res.get("protocol_sha256") == pctx["protocol_sha256"],
        "strict_finite_raw_ok": bool(len(pbad) == 0 and len(rbad) == 0 and CM.all_finite_obj(res)),
        "mceg_oracle_engine_ok": bool(res["oracle_engine"]["all_ok"]),
        "mceg_oracle_smc_ok": bool(res["oracle_smc"]["all_ok"]),
        "count_ll_sanity_and_certs_ok": bool(anom == 0 and len(cert_fail) == 0),
        "complete_300_fits_and_150_evals": bool(counts_ok),
        "fitted_endpoint_torch_ad_ok": bool(spot_ok),
        "constrained_feasibility_and_r_ok": bool(len(feas_fail) == 0 and len(rinf_fail) == 0),
        "def_smc_1step_stability_ok": bool(n_evals == CM.EXPECTED_TOTAL_EVALS and len(smc_bad) == 0),
        "def_smc_h8seq_stability_ok": bool(n_evals == CM.EXPECTED_TOTAL_EVALS and len(h8_bad) == 0),
        "unified_cap_20_ok": bool(cap_unified_ok),
    }
    all_pass = bool(all(checks.values()))
    hdr = CM.artifact_header(CM.SCHEMA_VALIDATION, pctx)
    payload = {
        **hdr,
        "checks": checks,
        "all_pass": all_pass,
        "positive_count_ll_anomalies": int(anom),
        "cert_failures": cert_fail,
        "feasibility": {
            "tol": CM.FEAS_HARD_GATE_TOL,
            "max_al_violation_constrained": float(max_al_viol_constrained),
            "al_violations": feas_fail,
            "r_infeasible_final_violations": rinf_fail,
        },
        "fit_counts": {"by_slice": by_slice_counts, "total_fits": n_fits, "total_evals": n_evals},
        "fitted_endpoint_spot": {"tol": CM.ORACLE_TORCH_REL_TOL, "max_rel_err": float(spot_max), "checks": spot_checks},
        "smc_stability": {
            "n_models": int(n_evals),
            "tol_1step": CM.SMC_STABILITY_TOL,
            "tol_h8_seq": CM.H8_SEQ_STABILITY_TOL,
            "max_abs_diff_1step": float(smc_max),
            "max_abs_diff_h8_seq": float(h8_seq_max),
            "min_ess_across_all": float(min_ess_all),
            "h8_seq_ess_min_across_all": float(h8_ess_min_all),
            "h8_seq_ess_med_min_across_all": float(h8_ess_med_min),
            "cap_unified_val": CM.SMC_LOG_RATE_CAP,
            "cap_hit_lik_total": int(cap_lik_tot),
            "cap_hit_mom_total": int(cap_mom_tot),
            "violations_1step": smc_bad,
            "violations_h8_seq": h8_bad,
        },
        "raw_nonfinite_tokens": {"protocol": len(pbad), "results": len(rbad)},
        "prerequisite_errors": prereq["errors"],
        "protocol_errors": pctx["errors"],
        "all_finite": True,
    }
    CM.write_json_strict_atomic(CM.VALIDATION_PATH, payload)
    print(f"VALIDATION all_pass={all_pass} checks={checks}", flush=True)
    print(
        f"TORCH_MAX_ERR={spot_max:.3e} | MAX_VIOL={max_al_viol_constrained:.2e} | "
        f"SMC_1S={smc_max:.5f} | H8_SEQ={h8_seq_max:.5f} | H8_ESS(min/med_min)={h8_ess_min_all:.1f}/{h8_ess_med_min:.1f} | "
        f"CAP(lik/mom)={cap_lik_tot}/{cap_mom_tot} | ANOM={anom}",
        flush=True,
    )
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

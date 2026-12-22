"""Independent verification audit for ETGI v2 External Mouse Confirmation (etgi_v2_ext1)."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import etgi_v2_ext1_common as CE
from experiments.magi_hg_round import etgi_v2_real4_engine as E4


def main() -> None:
    prereq = CE.check_prerequisites()
    pctx = CE.check_protocol()
    pbad = CE.scan_json_nonfinite_tokens(CE.PROTOCOL_PATH) if CE.PROTOCOL_PATH.is_file() else ["missing"]
    rbad = CE.scan_json_nonfinite_tokens(CE.RESULT_PATH) if CE.RESULT_PATH.is_file() else ["missing"]
    res = CE.load_json(CE.RESULT_PATH)

    anom = 0
    cert_fail = []
    n_fits = 0
    n_winners = 0
    n_gap240 = 0
    smc_max = 0.0
    h8_max = 0.0
    smc_bad = []
    min_ess_all = float("inf")
    h8_ess_min_all = float("inf")
    cap_lik_tot = 0
    cap_mom_tot = 0
    cap_unified_ok = True

    def _audit_eval(tag: str, ev: dict) -> None:
        nonlocal smc_max, h8_max, min_ess_all, h8_ess_min_all, cap_lik_tot, cap_mom_tot, cap_unified_ok
        df = float(ev["smc_abs_diff_4096_vs_2048"])
        dh8 = float(ev["h8_abs_diff_4096_vs_2048"])
        smc_max = max(smc_max, df)
        h8_max = max(h8_max, dh8)
        min_ess_all = min(min_ess_all, float(ev["smc_min_ess"]))
        h8_ess_min_all = min(h8_ess_min_all, float(ev["h8_path_ess_min"]))
        cap_lik_tot += int(ev["smc_n_cap_hit_lik"])
        cap_mom_tot += int(ev["smc_n_cap_hit_mom"])
        if float(ev["smc_log_rate_cap_unified"]) != CE.SMC_LOG_RATE_CAP:
            cap_unified_ok = False
        if df > CE.SMC_STABILITY_TOL:
            smc_bad.append({"tag": tag, "diff": df})

    for an in CE.EXT_ANIMALS:
        ad = res["animals"][an]
        for cname, centry in ad["conditions"].items():
            for ds, de in centry["by_d"].items():
                n_fits += len(de["all_starts"])
                for st in de["all_starts"]:
                    if st["positive_count_ll_anomaly"]:
                        anom += 1
                    if not (st["ok"] and st["cert_ok"]):
                        cert_fail.append(f"{an}:{cname}:d{ds}:s{st['start_idx']}")
                if de["winner"] is not None:
                    n_winners += 1
                    _audit_eval(f"{an}:{cname}:d{ds}:gap60", de["winner"]["eval"])
        for ds, ge in ad["ext_a_reg_gap240"].items():
            n_gap240 += 1
            _audit_eval(f"{an}:Ext_A_Reg:d{ds}:gap240", ge["eval"])

    counts_ok = (
        n_fits == CE.EXPECTED_TOTAL_FITS
        and n_winners == CE.EXPECTED_WINNERS
        and n_gap240 == CE.EXPECTED_GAP240_EVALS
        and (n_winners + n_gap240) == CE.EXPECTED_TOTAL_EVALS
    )

    # Independent dense PyTorch float64 AD spot checks (T=24 slice, 1 per external mouse)
    man = CE.load_json(CE.EXT1_MANIFEST_PATH)
    spot_targets = [
        ("ZM_2240", "Ext_A_Unreg", 2),
        ("ZFM-02373", "Ext_A_Reg", 4),
        ("UCLA034", "Ext_B_M16_Reg", 8),
        ("ZM_2241", "Ext_A_Unreg", 8),
        ("CSH_ZAD_029", "Ext_A_Reg", 1),
        ("KS094", "Ext_B_M16_Reg", 4),
    ]
    spot_checks = []
    spot_max = 0.0
    spot_ok = True
    for an, cname, d in spot_targets:
        cfg = CE.EXT_CONDITIONS[cname]
        pd = CE.load_ext_mouse_panel_M(an, int(cfg["M"]), man)
        Ys = pd["Y_fit_T110"][:24]
        w = res["animals"][an]["conditions"][cname]["by_d"][str(d)]["winner"]
        x = np.asarray(w["raw_final"], dtype=np.float64)
        mod = E4.ModelNDLap2Grad(Ys, d, "nb", CE.DT_250MS)
        ev = mod.eval_obj_grad(x, order=2, reg_cfg=None)
        gt = E4.torch_dense_lap2_grad_nd(Ys, d, x, "nb", CE.DT_250MS, ev["z_mode"], order=2)
        err = E4._rel_err(ev["grad_raw"], gt)
        spot_max = max(spot_max, err)
        ok_i = bool(err <= CE.ORACLE_TORCH_REL_TOL)
        spot_ok = spot_ok and ok_i
        spot_checks.append({
            "tag": f"{an}:{cname}:d{d}:T24_slice",
            "max_r": float(max(w["params"]["r"])),
            "rel_err_vs_torch": err,
            "ok": ok_i,
        })

    checks = {
        "preserve_11layer_and_ext_pins_ok": bool(prereq["ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "result_protocol_sha_match": res.get("protocol_sha256") == pctx["protocol_sha256"],
        "strict_finite_raw_ok": bool(len(pbad) == 0 and len(rbad) == 0 and CE.all_finite_obj(res)),
        "ext1_oracle_reverify_ok": bool(res["ext1_oracle"]["all_ok"]),
        "count_ll_sanity_and_certs_ok": bool(anom == 0 and len(cert_fail) == 0),
        "complete_144_fits_and_96_evals": bool(counts_ok),
        "fitted_endpoint_torch_ad_ok": bool(spot_ok),
        "def_smc_stability_ok": bool((n_winners + n_gap240) == CE.EXPECTED_TOTAL_EVALS and len(smc_bad) == 0),
        "unified_cap_20_ok": bool(cap_unified_ok),
    }
    all_pass = bool(all(checks.values()))
    hdr = CE.artifact_header(CE.SCHEMA_VALIDATION, pctx)
    payload = {
        **hdr,
        "checks": checks,
        "all_pass": all_pass,
        "positive_count_ll_anomalies": int(anom),
        "cert_failures": cert_fail,
        "fit_counts": {
            "total_fits": n_fits,
            "winners": n_winners,
            "gap240_evals": n_gap240,
            "total_evals": n_winners + n_gap240,
        },
        "fitted_endpoint_spot": {"tol": CE.ORACLE_TORCH_REL_TOL, "max_rel_err": spot_max, "checks": spot_checks},
        "smc_stability": {
            "n_models": n_winners + n_gap240,
            "tol": CE.SMC_STABILITY_TOL,
            "max_abs_diff": smc_max,
            "h8_max_abs_diff": h8_max,
            "min_ess_across_all": float(min_ess_all),
            "h8_path_ess_min_across_all": float(h8_ess_min_all),
            "cap_unified_val": CE.SMC_LOG_RATE_CAP,
            "cap_hit_lik_total": int(cap_lik_tot),
            "cap_hit_mom_total": int(cap_mom_tot),
            "violations": smc_bad,
        },
        "raw_nonfinite_tokens": {"protocol": len(pbad), "results": len(rbad)},
        "prerequisite_errors": prereq["errors"],
        "protocol_errors": pctx["errors"],
        "all_finite": True,
    }
    CE.write_json_strict_atomic(CE.VALIDATION_PATH, payload)
    print(f"VALIDATION all_pass={all_pass} checks={checks}", flush=True)
    print(
        f"FITTED_TORCH_MAX_ERR={spot_max:.3e} | SMC_MAX_DIFF={smc_max:.5f} | H8_MAX_DIFF={h8_max:.5f} | "
        f"MIN_ESS={min_ess_all:.1f} | H8_ESS_MIN={h8_ess_min_all:.1f} | CAP(lik/mom)={cap_lik_tot}/{cap_mom_tot} | ANOM={anom}",
        flush=True,
    )
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

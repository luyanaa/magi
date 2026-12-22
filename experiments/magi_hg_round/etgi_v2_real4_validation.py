"""Independent verification audit for ETGI v2 Real-Mouse Phase 4 (etgi_v2_real4)."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import etgi_v2_real4_common as C4
from experiments.magi_hg_round import etgi_v2_real4_engine as EN


def main() -> None:
    prereq = C4.check_prerequisites()
    pctx = C4.check_protocol()
    pbad = C4.scan_json_nonfinite_tokens(C4.PROTOCOL_PATH) if C4.PROTOCOL_PATH.is_file() else ["missing"]
    rbad = C4.scan_json_nonfinite_tokens(C4.RESULT_PATH) if C4.RESULT_PATH.is_file() else ["missing"]
    res = C4.load_json(C4.RESULT_PATH)

    anom = 0
    cert_fail = []
    n_fits = 0
    n_winners = 0
    n_revals = 0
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
        if float(ev["smc_log_rate_cap_unified"]) != C4.SMC_LOG_RATE_CAP:
            cap_unified_ok = False
        if df > C4.SMC_STABILITY_TOL:
            smc_bad.append({"tag": tag, "diff": df})

    for an in C4.ANIMALS:
        ad = res["animals"][an]
        for cname, centry in ad["factorial"].items():
            n_fits += len(centry["all_starts"])
            for st in centry["all_starts"]:
                if st["positive_count_ll_anomaly"]:
                    anom += 1
                if not (st["ok"] and st["cert_ok"]):
                    cert_fail.append(f"{an}:{cname}:s{st['start_idx']}")
            w = centry["winner"]
            if w is not None:
                n_winners += 1
                _audit_eval(f"fact:{an}:{cname}", w["eval"])
        for cname, rvc in ad["real3_reval"].items():
            for ds, de in rvc["by_d"].items():
                n_revals += 1
                _audit_eval(f"r3reval:{an}:{cname}:d{ds}", de["eval"])

    counts_ok = (
        n_fits == C4.EXPECTED_TOTAL_FITS
        and n_winners == C4.EXPECTED_FACTORIAL_WINNERS
        and n_revals == C4.EXPECTED_REAL3_REVALS
        and (n_winners + n_revals) == C4.EXPECTED_TOTAL_EVALS
    )

    # Independent dense PyTorch float64 AD spot checks on 7 actual Phase 4 fitted endpoints (T=24 slice)
    man = C4.load_json(C4.M8_MANIFEST_PATH)
    spot_targets = [
        ("CSH_ZAD_025", "T110_FixedReg"),
        ("CSH_ZAD_025", "T880_Drift_TscaledReg"),
        ("PL050", "T880_FixedReg"),
        ("PL050", "T880_TscaledReg"),
        ("PL050", "T880_Drift_FixedReg"),
        ("PL050", "T880_Drift_TscaledReg"),
        ("DY_009", "T440_Drift_FixedReg"),
    ]
    spot_checks = []
    spot_max = 0.0
    spot_ok = True
    for an, cname in spot_targets:
        cfg = C4.FACTORIAL_CELLS[cname]
        T_s = int(cfg["T_s"]); M = int(cfg["M"]); d = int(cfg["d"])
        pd = C4.load_multiwindow_mouse_panel_M(an, M, man)
        Yf_full = pd["Y_fit_by_T"][T_s]
        Ys = Yf_full[:24]
        if cfg["use_drift"]:
            Psi_full, wp = C4.make_drift_basis(Yf_full.shape[0], T_s)
            Psi_s = np.ascontiguousarray(Psi_full[:24], dtype=np.float64)
        else:
            Psi_s = wp = None
        w = res["animals"][an]["factorial"][cname]["winner"]
        x = np.asarray(w["raw_final"], dtype=np.float64)
        mod = EN.ModelNDLap2Grad(Ys, d, "nb", C4.DT_250MS, Psi=Psi_s, w_phys=wp)
        ev = mod.eval_obj_grad(x, order=2, reg_cfg=None)
        gt = EN.torch_dense_lap2_grad_nd(Ys, d, x, "nb", C4.DT_250MS, ev["z_mode"], order=2, Psi=Psi_s)
        err = EN._rel_err(ev["grad_raw"], gt)
        spot_max = max(spot_max, err)
        ok_i = bool(err <= C4.ORACLE_TORCH_REL_TOL)
        spot_ok = spot_ok and ok_i
        spot_checks.append({
            "tag": f"{an}:{cname}:T24_slice",
            "K": int(cfg["K"]),
            "max_r": float(max(w["params"]["r"])),
            "rel_err_vs_torch": err,
            "ok": ok_i,
        })

    checks = {
        "preserve_10layer_and_m8_35_ok": bool(prereq["ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "result_protocol_sha_match": res.get("protocol_sha256") == pctx["protocol_sha256"],
        "strict_finite_raw_ok": bool(len(pbad) == 0 and len(rbad) == 0 and C4.all_finite_obj(res)),
        "p4_oracle_nb_stab_and_drift_ok": bool(res["p4_oracle_nb_stab"]["all_ok"]),
        "p4_oracle_def_smc_ok": bool(res["p4_oracle_def_smc"]["all_ok"]),
        "count_ll_sanity_and_certs_ok": bool(anom == 0 and len(cert_fail) == 0),
        "complete_196_fits_and_154_evals": bool(counts_ok),
        "fitted_endpoint_torch_spot_ok": bool(spot_ok),
        "smc_stability_ok": bool((n_winners + n_revals) == C4.EXPECTED_TOTAL_EVALS and len(smc_bad) == 0),
        "unified_cap_20_ok": bool(cap_unified_ok),
    }
    all_pass = bool(all(checks.values()))
    hdr = C4.artifact_header(C4.SCHEMA_VALIDATION, pctx)
    payload = {
        **hdr,
        "checks": checks,
        "all_pass": all_pass,
        "positive_count_ll_anomalies": int(anom),
        "cert_failures": cert_fail,
        "fit_counts": {
            "P4_FACTORIAL": n_fits,
            "factorial_winners": n_winners,
            "real3_revals": n_revals,
            "total_evals": n_winners + n_revals,
        },
        "fitted_endpoint_spot": {"tol": C4.ORACLE_TORCH_REL_TOL, "max_rel_err": spot_max, "checks": spot_checks},
        "smc_stability": {
            "n_models": n_winners + n_revals,
            "tol": C4.SMC_STABILITY_TOL,
            "max_abs_diff": smc_max,
            "h8_max_abs_diff": h8_max,
            "min_ess_across_all": float(min_ess_all),
            "h8_path_ess_min_across_all": float(h8_ess_min_all),
            "cap_unified_val": C4.SMC_LOG_RATE_CAP,
            "cap_hit_lik_total": int(cap_lik_tot),
            "cap_hit_mom_total": int(cap_mom_tot),
            "violations": smc_bad,
        },
        "raw_nonfinite_tokens": {"protocol": len(pbad), "results": len(rbad)},
        "prerequisite_errors": prereq["errors"],
        "protocol_errors": pctx["errors"],
        "all_finite": True,
    }
    C4.write_json_strict_atomic(C4.VALIDATION_PATH, payload)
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

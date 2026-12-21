"""Independent verification audit for ETGI v2 Real-Mouse Phase 3 (etgi_v2_real3)."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import etgi_v2_real3_common as RC
from experiments.magi_hg_round import etgi_v2_real3_engine as EN


def main() -> None:
    prereq = RC.check_prerequisites()
    pctx = RC.check_protocol()
    pbad = RC.scan_json_nonfinite_tokens(RC.PROTOCOL_PATH) if RC.PROTOCOL_PATH.is_file() else ["missing"]
    rbad = RC.scan_json_nonfinite_tokens(RC.RESULT_PATH) if RC.RESULT_PATH.is_file() else ["missing"]
    res = RC.load_json(RC.RESULT_PATH)

    anom = 0
    cert_fail = []
    counts = {"P2_A": 0, "P2_B": 0, "P2_C": 0}
    n_winners = 0
    smc_max = 0.0
    smc_bad = []
    min_ess_all = float("inf")

    for an in RC.ANIMALS:
        for cname, centry in res["animals"][an]["conditions"].items():
            grp = str(centry["config"]["group"])
            for ds, de in centry["by_d"].items():
                counts[grp] += len(de["all_starts"])
                for st in de["all_starts"]:
                    if st["positive_count_ll_anomaly"]:
                        anom += 1
                    if not (st["ok"] and st["cert_ok"]):
                        cert_fail.append(f"{an}:{cname}:d{ds}:s{st['start_idx']}")
                w = de["winner"]
                if w is not None:
                    n_winners += 1
                    df = float(w["eval"]["smc_abs_diff_4096_vs_2048"])
                    smc_max = max(smc_max, df)
                    min_ess_all = min(min_ess_all, float(w["eval"]["smc_min_ess"]))
                    if df > RC.SMC_STABILITY_TOL:
                        smc_bad.append({"animal": an, "cond": cname, "d": ds, "diff": df})

    counts_ok = (
        counts["P2_A"] == RC.EXPECTED_COUNTS["P2_A"]
        and counts["P2_B"] == RC.EXPECTED_COUNTS["P2_B"]
        and counts["P2_C"] == RC.EXPECTED_COUNTS["P2_C"]
        and sum(counts.values()) == RC.EXPECTED_TOTAL_FITS
        and n_winners == RC.EXPECTED_WINNERS
    )

    # Independent dense PyTorch float64 AD spot checks on actual fitted endpoints (T=24 slice)
    # Covers CSH_ZAD_025 P2_A_Unreg d in {1,2,4,8} (high-r up to 1e5!) and PL050 P2_C d in {2,4,8}
    man = RC.load_json(RC.M8_MANIFEST_PATH)
    spot_checks = []
    spot_max = 0.0
    spot_ok = True
    spot_targets = [
        ("CSH_ZAD_025", "P2_A_Unreg", 1),
        ("CSH_ZAD_025", "P2_A_Unreg", 2),
        ("CSH_ZAD_025", "P2_A_Unreg", 4),
        ("CSH_ZAD_025", "P2_A_Unreg", 8),
        ("PL050", "P2_C_T880_RegTscaled", 2),
        ("PL050", "P2_C_T880_RegTscaled", 4),
        ("PL050", "P2_C_T880_RegTscaled", 8),
    ]
    for an, cname, d in spot_targets:
        cfg = RC.P2_CONDITIONS[cname]
        pd = RC.load_multiwindow_mouse_panel_M(an, int(cfg["M"]), man)
        Ys = pd["Y_fit_by_T"][int(cfg["T_s"])][:24]
        w = res["animals"][an]["conditions"][cname]["by_d"][str(d)]["winner"]
        x = np.asarray(w["raw_final"], dtype=np.float64)
        mod = EN.ModelNDLap2Grad(Ys, d, "nb", RC.DT_250MS)
        ev = mod.eval_obj_grad(x, order=2, reg_cfg=None)
        gt = EN.torch_dense_lap2_grad_nd(Ys, d, x, "nb", RC.DT_250MS, ev["z_mode"], order=2)
        err = EN._rel_err(ev["grad_raw"], gt)
        spot_max = max(spot_max, err)
        ok_i = bool(err <= RC.ORACLE_TORCH_REL_TOL)
        spot_ok = spot_ok and ok_i
        spot_checks.append({
            "tag": f"{an}:{cname}:d{d}:T24_slice",
            "max_r": float(max(w["params"]["r"])),
            "rel_err_vs_torch": err,
            "ok": ok_i,
        })

    checks = {
        "preserve_9layer_and_m8_35_ok": bool(prereq["ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "result_protocol_sha_match": res.get("protocol_sha256") == pctx["protocol_sha256"],
        "strict_finite_raw_ok": bool(len(pbad) == 0 and len(rbad) == 0 and RC.all_finite_obj(res)),
        "p3_oracle_grad_and_high_r_ok": bool(res["p3_oracle_grad"]["all_ok"]),
        "p3_oracle_smc_ok": bool(res["p3_oracle_smc"]["all_ok"]),
        "count_ll_sanity_and_certs_ok": bool(anom == 0 and len(cert_fail) == 0),
        "complete_224_fits": bool(counts_ok),
        "fitted_endpoint_torch_spot_ok": bool(spot_ok),
        "smc_stability_ok": bool(n_winners == RC.EXPECTED_WINNERS and len(smc_bad) == 0),
    }
    all_pass = bool(all(checks.values()))
    hdr = RC.artifact_header(RC.SCHEMA_VALIDATION, pctx)
    payload = {
        **hdr,
        "checks": checks,
        "all_pass": all_pass,
        "positive_count_ll_anomalies": int(anom),
        "cert_failures": cert_fail,
        "fit_counts": {**counts, "total": sum(counts.values()), "winners": n_winners},
        "fitted_endpoint_spot": {"tol": RC.ORACLE_TORCH_REL_TOL, "max_rel_err": spot_max, "checks": spot_checks},
        "smc_stability": {
            "n_models": n_winners,
            "tol": RC.SMC_STABILITY_TOL,
            "max_abs_diff": smc_max,
            "min_ess_across_all": float(min_ess_all),
            "violations": smc_bad,
        },
        "raw_nonfinite_tokens": {"protocol": len(pbad), "results": len(rbad)},
        "prerequisite_errors": prereq["errors"],
        "protocol_errors": pctx["errors"],
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.VALIDATION_PATH, payload)
    print(f"VALIDATION all_pass={all_pass} checks={checks}", flush=True)
    print(f"FITTED_TORCH_MAX_ERR={spot_max:.3e} | SMC_MAX_DIFF={smc_max:.5f} | MIN_ESS={min_ess_all:.1f} | ANOM={anom}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

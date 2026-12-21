"""Independent verification audit for ETGI v2 Real-Mouse Phase 2 (etgi_v2_real2)."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as RC
from experiments.magi_hg_round import etgi_v2_real2_lap2_grad as LG


def main() -> None:
    prereq = RC.check_prerequisites()
    pctx = RC.check_protocol()
    pbad = RC.scan_json_nonfinite_tokens(RC.PROTOCOL_PATH) if RC.PROTOCOL_PATH.is_file() else ["missing"]
    rbad = RC.scan_json_nonfinite_tokens(RC.RESULT_PATH) if RC.RESULT_PATH.is_file() else ["missing"]
    res = RC.load_json(RC.RESULT_PATH)

    # Fit count, cert, and count-LL positivity sanity audit
    anom = 0
    cert_fail = []
    p1_pri = p1_sens = 0
    smc_max = 0.0; smc_bad = []; n_p1_winners = 0

    for an in RC.ANIMALS:
        for k in ("lap1_2d", "lap2_2d"):
            for st in res["p0_poisson_fix"]["animals"][an][k]["all_starts"]:
                if st["positive_count_ll_anomaly"]: anom += 1
                if not (st["ok"] and st["cert_ok"]): cert_fail.append(f"pois:{an}:{k}:s{st['start_idx']}")
        for k in ("lap1_1d", "lap2_1d"):
            for st in res["p0_1d_plateau"]["animals"][an][k]["all_starts"]:
                if st["positive_count_ll_anomaly"]: anom += 1
                if not (st["ok"] and st["cert_ok"]): cert_fail.append(f"plat:{an}:{k}:s{st['start_idx']}")
        arms = res["p1_animals"][an]["arms"]
        for arm_name, entry in arms.items():
            if arm_name in RC.PRIMARY_ARMS:
                p1_pri += len(entry["all_starts"])
            else:
                p1_sens += len(entry["all_starts"])
            for st in entry["all_starts"]:
                if st["positive_count_ll_anomaly"]: anom += 1
                if not (st["ok"] and st["cert_ok"]): cert_fail.append(f"p1:{an}:{arm_name}:s{st['start_idx']}")
            w = entry["winner"]
            n_p1_winners += 1
            d = float(w["eval"]["smc_abs_diff_4096_vs_2048"])
            smc_max = max(smc_max, d)
            if d > RC.SMC_STABILITY_TOL:
                smc_bad.append({"animal": an, "arm": arm_name, "diff": d})

    counts_ok = (
        res["p0_poisson_fix"]["n_total"] == RC.EXPECTED_COUNTS["P0_POISSON_OPT_FIX"]
        and res["p0_1d_plateau"]["n_total"] == RC.EXPECTED_COUNTS["P0_1D_PLATEAU"]
        and p1_pri == RC.EXPECTED_COUNTS["P1_PRIMARY"]
        and p1_sens == RC.EXPECTED_COUNTS["P1_SENS"]
        and (res["p0_poisson_fix"]["n_total"] + res["p0_1d_plateau"]["n_total"] + p1_pri + p1_sens) == RC.EXPECTED_TOTAL_FITS
    )

    # Independent PyTorch float64 AD spot check on actual fitted G0 & G5_T880 endpoints of target pair!
    man = RC.load_json(RC.M8_MANIFEST_PATH)
    spot_checks = []
    spot_max_err = 0.0
    spot_ok = True
    for an in RC.TARGET_PAIR:
        pd = RC.load_multiwindow_mouse_panel(an, man)
        for arm_name in ("G0", "G5_T880"):
            T_s = int(RC.PRIMARY_ARMS[arm_name]["T_s"])
            Yf = pd["Y_fit_by_T"][T_s]
            # Use first 60 bins for dense PyTorch AD (exact same parameters, fast O(60^3) check)
            Ys = Yf[:60]
            w = res["p1_animals"][an]["arms"][arm_name]["winner"]
            mod = LG.Model2DLap2Grad(Ys, "nb", RC.DT_250MS, gauge="pinf_orth")
            x = RM1.encode_2d_pinf(w["params"], mod.blocks, mod.bounds)
            ev = mod.eval_obj_grad(x, order=2, reg_cfg=None)
            gt = LG.torch_dense_lap2_grad_2d(Ys, x, "nb", RC.DT_250MS, "pinf_orth", ev["z_mode"])
            err = LG._rel_err(ev["grad_raw"], gt)
            spot_max_err = max(spot_max_err, err)
            ok_i = bool(err <= RC.P0_TORCH_REL_TOL)
            spot_ok = spot_ok and ok_i
            spot_checks.append({"tag": f"{an}:{arm_name}:T60_slice", "rel_err_vs_torch": err, "ok": ok_i})

    checks = {
        "preserve_8layer_and_m8_35_ok": bool(prereq["ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "result_protocol_sha_match": res.get("protocol_sha256") == pctx["protocol_sha256"],
        "strict_finite_raw_ok": bool(len(pbad) == 0 and len(rbad) == 0 and RC.all_finite_obj(res)),
        "p0_grad_verify_ok": bool(res["p0_grad_verify"]["all_ok"]),
        "p0_poisson_opt_fix_ok": bool(res["p0_poisson_fix"]["all_ok"]),
        "count_ll_sanity_and_certs_ok": bool(anom == 0 and len(cert_fail) == 0),
        "complete_212_fits": bool(counts_ok),
        "fitted_endpoint_torch_spot_ok": bool(spot_ok),
        "smc_stability_ok": bool(n_p1_winners == 71 and len(smc_bad) == 0),
    }
    all_pass = bool(all(checks.values()))
    hdr = RC.artifact_header(RC.SCHEMA_VALIDATION, pctx)
    payload = {
        **hdr,
        "checks": checks,
        "all_pass": all_pass,
        "positive_count_ll_anomalies": int(anom),
        "cert_failures": cert_fail,
        "fit_counts": {"P0_POISSON_OPT_FIX": res["p0_poisson_fix"]["n_total"], "P0_1D_PLATEAU": res["p0_1d_plateau"]["n_total"], "P1_PRIMARY": p1_pri, "P1_SENS": p1_sens},
        "fitted_endpoint_spot": {"tol": RC.P0_TORCH_REL_TOL, "max_rel_err": spot_max_err, "checks": spot_checks},
        "smc_stability": {"n_models": n_p1_winners, "tol": RC.SMC_STABILITY_TOL, "max_abs_diff": smc_max, "violations": smc_bad},
        "raw_nonfinite_tokens": {"protocol": len(pbad), "results": len(rbad)},
        "prerequisite_errors": prereq["errors"],
        "protocol_errors": pctx["errors"],
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.VALIDATION_PATH, payload)
    print(f"VALIDATION all_pass={all_pass} checks={checks}", flush=True)
    print(f"FITTED_TORCH_MAX_ERR={spot_max_err:.3e} | SMC_MAX_DIFF={smc_max:.5f} | ANOM={anom}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

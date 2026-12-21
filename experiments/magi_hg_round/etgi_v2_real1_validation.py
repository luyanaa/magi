"""Independent verification audit for ETGI v2 Real-Mouse Phase 1 (etgi_v2_real1)."""
from __future__ import annotations

from typing import Any

from experiments.magi_hg_round import etgi_v2_real1_common as RC
from experiments.magi_hg_round import etgi_v2_real1_models as RM

SPOT_ANIMALS = ("DY_009", "UCLA048")
SPOT_TOL = 1.0e-10


def main() -> None:
    prereq = RC.check_prerequisites()
    pctx = RC.check_protocol()
    proto_bad_tokens = RC.scan_json_nonfinite_tokens(RC.PROTOCOL_PATH) if RC.PROTOCOL_PATH.is_file() else ["missing"]
    res_bad_tokens = RC.scan_json_nonfinite_tokens(RC.RESULT_PATH) if RC.RESULT_PATH.is_file() else ["missing"]
    res = RC.load_json(RC.RESULT_PATH)

    # Counts and concave mode certificate audit
    c_a = c_b = c_c = 0
    conc_total = 0
    conc_ok = 0
    conc_fails: list[str] = []
    for an in RC.ANIMALS:
        ad = res["animals"][an]
        for reg, rdict in ad["R1_A"].items():
            for fam, fdict in rdict.items():
                for eng, edict in fdict.items():
                    c_a += len(edict["all_starts"])
                    if eng in ("lap1", "lap2"):
                        for st in edict["all_starts"]:
                            conc_total += 1
                            if st.get("ok") and st.get("cert_ok"):
                                conc_ok += 1
                            else:
                                conc_fails.append(f"R1A:{an}:{reg}:{fam}:{eng}:s{st['start_idx']}")
        for fam, fdict in ad["R1_B"].items():
            for eng, edict in fdict.items():
                c_b += len(edict["all_starts"])
                for st in edict["all_starts"]:
                    conc_total += 1
                    if st.get("ok") and st.get("cert_ok"):
                        conc_ok += 1
                    else:
                        conc_fails.append(f"R1B:{an}:{fam}:{eng}:s{st['start_idx']}")
        for reg, rdict in ad["R1_C"].items():
            for lnk, ldict in rdict.items():
                for eng, edict in ldict.items():
                    c_c += len(edict["all_starts"])

    counts_ok = (
        set(res["animals"].keys()) == set(RC.ANIMALS)
        and c_a == RC.EXPECTED_COUNTS["R1_A"]
        and c_b == RC.EXPECTED_COUNTS["R1_B"]
        and c_c == RC.EXPECTED_COUNTS["R1_C"]
        and (c_a + c_b + c_c) == RC.EXPECTED_TOTAL_FITS
    )
    conc_ok_all = (conc_total == RC.EXPECTED_CONCAVE_CERT_FITS and conc_ok == conc_total and not conc_fails)

    # Independent spot replay on DY_009 and UCLA048
    man = RC.load_json(RC.M8_MANIFEST_PATH)
    spot_max_diff = 0.0
    spot_checks: list[dict[str, Any]] = []
    spot_ok = True
    for an in SPOT_ANIMALS:
        pd = RC.load_sealed_mouse_panel(an, man)
        ad = res["animals"][an]
        for reg in RC.REGIMES_R1A:
            rd = pd["regimes"][reg]
            h0_re = RC.fit_eval_h0_baselines(rd["Y_fit"], rd["Y_eval"], rd["dt"], rd["tail_ks"])
            for hk in ("H0_Pois", "H0_NB"):
                diff = abs(float(h0_re[hk]["eval_nll"]) - float(ad["H0"][reg][hk]["eval_nll"]))
                spot_max_diff = max(spot_max_diff, diff)
                ok_i = diff <= SPOT_TOL
                spot_ok = spot_ok and ok_i
                spot_checks.append({"tag": f"{an}:{reg}:{hk}", "abs_diff": diff, "ok": ok_i})
            for fam in RC.FAMILIES:
                for eng in ("grid", "lap2"):
                    w = ad["R1_A"][reg][fam][eng]["winner"]
                    re_ev = RM.eval_1d_grid_ll_only(rd["Y_eval"], w["params"], fam, rd["dt"])
                    diff = abs(float(re_ev["nll_per_cell"]) - float(w["eval"]["eval_nll"]))
                    spot_max_diff = max(spot_max_diff, diff)
                    ok_i = diff <= SPOT_TOL
                    spot_ok = spot_ok and ok_i
                    spot_checks.append({"tag": f"{an}:{reg}:{fam}:{eng}", "abs_diff": diff, "ok": ok_i})
        for reg in RC.REGIMES_R1C:
            rd = pd["regimes"][reg]
            for lnk in RC.LINKS_R1C:
                w = ad["R1_C"][reg][lnk]["exact_grid"]["winner"]
                re_ev = RM.eval_r5_grid_ll_only(rd["Y_eval"], w["params"], lnk, rd["dt"])
                diff = abs(float(re_ev["nll_per_cell"]) - float(w["eval"]["eval_nll"]))
                spot_max_diff = max(spot_max_diff, diff)
                ok_i = diff <= SPOT_TOL
                spot_ok = spot_ok and ok_i
                spot_checks.append({"tag": f"{an}:{reg}:{lnk}:exact_grid", "abs_diff": diff, "ok": ok_i})

    # R1-B SMC stability audit (all 28 winning models)
    smc_diffs = []
    smc_bad = []
    for an in RC.ANIMALS:
        for fam in RC.FAMILIES:
            for eng in RC.ENGINES_R1B:
                w = res["animals"][an]["R1_B"][fam][eng]["winner"]
                d = float(w["eval"]["smc_abs_diff_4096_vs_2048"])
                smc_diffs.append(d)
                if d > RC.SMC_STABILITY_TOL:
                    smc_bad.append({"animal": an, "family": fam, "engine": eng, "diff": d})
    smc_ok = (len(smc_diffs) == 28 and len(smc_bad) == 0)

    checks = {
        "preserve_7layer_and_m8_ok": bool(prereq["ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "result_protocol_sha_match": res.get("protocol_sha256") == pctx["protocol_sha256"],
        "strict_finite_raw_ok": bool(len(proto_bad_tokens) == 0 and len(res_bad_tokens) == 0 and RC.all_finite_obj(res)),
        "r0_oracle_ok": bool(res["r0_oracle"]["all_ok"]),
        "complete_546_ok": bool(counts_ok),
        "concave_mode_certs_ok": bool(conc_ok_all),
        "spot_replay_ok": bool(spot_ok),
        "smc_stability_ok": bool(smc_ok),
    }
    all_pass = bool(all(checks.values()))
    hdr = RC.artifact_header(RC.SCHEMA_VALIDATION, pctx)
    payload = {
        **hdr,
        "checks": checks,
        "all_pass": all_pass,
        "fit_counts": {"R1_A": c_a, "R1_B": c_b, "R1_C": c_c, "total": c_a + c_b + c_c},
        "concave_certs": {"total": conc_total, "ok": conc_ok, "failures": conc_fails},
        "spot_replay": {"tol": SPOT_TOL, "n_checks": len(spot_checks), "max_abs_diff": spot_max_diff, "checks": spot_checks},
        "smc_stability": {
            "n_models": len(smc_diffs),
            "tol": RC.SMC_STABILITY_TOL,
            "max_abs_diff_4096_vs_2048": float(max(smc_diffs)) if smc_diffs else None,
            "violations": smc_bad,
        },
        "raw_nonfinite_tokens": {"protocol": len(proto_bad_tokens), "results": len(res_bad_tokens)},
        "prerequisite_errors": prereq["errors"],
        "protocol_errors": pctx["errors"],
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.VALIDATION_PATH, payload)
    print(f"VALIDATION all_pass={all_pass} checks={checks}", flush=True)
    print(f"SPOT n={len(spot_checks)} max_diff={spot_max_diff:.3e} | SMC max_diff={max(smc_diffs):.5f} violations={len(smc_bad)}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

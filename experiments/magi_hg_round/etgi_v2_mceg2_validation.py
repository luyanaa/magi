"""Independent G1-G7 validation suite for ETGI v2 MCEG2 Stage 1A."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_mceg1_engine as MCE1
from experiments.magi_hg_round import etgi_v2_mceg2_common as CM2
from experiments.magi_hg_round import etgi_v2_mceg2_engine as MCE2
from experiments.magi_hg_round import etgi_v2_real4_engine as E4


def main() -> int:
    torch.set_num_threads(1)
    prereq = CM2.check_prerequisites()
    pctx = CM2.check_protocol()
    raw_bad_res = CM2.scan_json_nonfinite_tokens(CM2.RESULT_PATH) if CM2.RESULT_PATH.is_file() else ["missing_results"]
    res = CM2.load_json(CM2.RESULT_PATH)
    ext_man = CM2.load_json(CM2.EXT1_MANIFEST_PATH)
    dev_man = CM2.load_json(CM2.M8_MANIFEST_PATH)

    gates: dict[str, dict[str, Any]] = {}

    # G1
    gates["G1_preserve_13layer_and_data_pins_ok"] = {
        "pass": bool(prereq["ok"]),
        "n_errors": len(prereq["errors"]),
        "errors": prereq["errors"][:10],
    }

    # G2
    g2_ok = bool(
        pctx["ok"]
        and not raw_bad_res
        and res.get("protocol_sha256") == pctx["protocol_sha256"]
        and res.get("all_finite") is True
        and CM2.all_finite_obj(res)
    )
    gates["G2_protocol_and_strict_finite_ok"] = {
        "pass": g2_ok,
        "protocol_ok": bool(pctx["ok"]),
        "raw_nonfinite_count": len(raw_bad_res),
    }

    # G3
    oe = res.get("oracle_engine", {})
    osmc = res.get("oracle_smc", {})
    gates["G3_mceg2_oracle_all_ok"] = {
        "pass": bool(oe.get("all_ok") and osmc.get("all_ok")),
        "engine_all_ok": bool(oe.get("all_ok")),
        "smc_all_ok": bool(osmc.get("all_ok")),
        "lag_mc_max_rel_err": oe.get("closed_form_lag_mc_200k", {}).get("max_rel_frob_err"),
        "gh61_tail_max_abs_err": oe.get("gh61_marginal_tail_mc_200k", {}).get("max_abs_err"),
        "t8_grid_1step_diff": osmc.get("m16_to_t8_grid_oracle", {}).get("abs_diff_t8_1step"),
        "t8_grid_h8_diff": osmc.get("m16_to_t8_grid_oracle", {}).get("abs_diff_t8_h8_seq"),
    }

    # G4 & G5 & G6 & G7 traversal
    n_c1_ext_fits = n_c1_ext_ev = 0
    n_c1_dev_fits = n_c1_dev_ev = 0
    n_c3_ext_fits = n_c3_ext_ev = 0
    n_c3_dev_fits = n_c3_dev_ev = 0
    n_c4_fits = 0
    n_anom = 0
    n_cert_fail = 0
    max_viol = 0.0
    n_rinf_final = 0
    max_diff_1 = 0.0
    max_diff_h8 = 0.0
    max_diff_t8_1 = 0.0
    max_diff_t8_h8 = 0.0
    mceg_cap_lik = 0
    mceg_cap_mom = 0

    def _audit_real_map(cmap: dict[str, Any], expected_arms: tuple[str, ...], is_c3: bool) -> tuple[int, int]:
        nonlocal n_anom, n_cert_fail, max_viol, n_rinf_final
        nonlocal max_diff_1, max_diff_h8, max_diff_t8_1, max_diff_t8_h8, mceg_cap_lik, mceg_cap_mom
        nf = ne = 0
        for _, aval in cmap.items():
            for d in CM2.DIMS:
                dmap = aval["by_d"][str(d)]
                for arm in expected_arms:
                    ent = dmap[arm]
                    for st in ent["all_starts"]:
                        nf += 1
                        if st["positive_count_ll_anomaly"]:
                            n_anom += 1
                        if not st["cert_ok"]:
                            n_cert_fail += 1
                    w = ent["winner"]
                    if w is not None:
                        ne += 1
                        if arm in CM2.CONSTRAINED_ARMS:
                            max_viol = max(max_viol, float(w["al_max_violation"]))
                        if arm in CM2.FANO_CONSTRAINED_ARMS:
                            n_rinf_final += int(w["n_r_infeasible_final"])
                        ev = w["eval"]
                        if not is_c3:
                            max_diff_1 = max(max_diff_1, float(ev["smc_abs_diff_4096_vs_2048"]))
                            max_diff_h8 = max(max_diff_h8, float(ev["h8_seq_abs_diff_4096_vs_2048"]))
                            if arm != "M0_G5":
                                mceg_cap_lik += int(ev["smc_n_cap_hit_lik"])
                                mceg_cap_mom += int(ev["smc_n_cap_hit_mom"])
                        else:
                            o8 = ev["m16_obs8_to_t8"]
                            o16 = ev["m16_obs16_to_t8"]
                            max_diff_1 = max(max_diff_1, float(o8["smc_abs_diff_4096_vs_2048"]))
                            max_diff_h8 = max(max_diff_h8, float(o8["h8_seq_abs_diff_4096_vs_2048"]))
                            max_diff_t8_1 = max(max_diff_t8_1, float(o16["t8_nll1_abs_diff_4096_vs_2048"]))
                            max_diff_t8_h8 = max(max_diff_t8_h8, float(o16["t8_h8_seq_abs_diff_4096_vs_2048"]))
                            if arm != "M0_G5":
                                mceg_cap_lik += int(o8["smc_n_cap_hit_lik"]) + int(o16["smc_n_cap_hit_lik"])
                                mceg_cap_mom += int(o8["smc_n_cap_hit_mom"]) + int(o16["smc_n_cap_hit_mom"])
        return nf, ne

    n_c1_ext_fits, n_c1_ext_ev = _audit_real_map(res["c1_ext6"], CM2.ARMS, False)
    n_c1_dev_fits, n_c1_dev_ev = _audit_real_map(res["c1_dev7"], CM2.ARMS, False)
    n_c3_ext_fits, n_c3_ext_ev = _audit_real_map(res["c3_m16_ext6"], CM2.C3_ARMS, True)
    n_c3_dev_fits, n_c3_dev_ev = _audit_real_map(res["c3_m16_dev7"], CM2.C3_ARMS, True)

    for _, cval in res["c4_synth"].items():
        for arm in CM2.ARMS:
            ent = cval["by_arm"][arm]
            for st in ent["all_starts"]:
                n_c4_fits += 1
                if st["positive_count_ll_anomaly"]:
                    n_anom += 1
                if not st["cert_ok"]:
                    n_cert_fail += 1
            rec = ent["recovery"]
            if rec.get("ok"):
                if arm in CM2.CONSTRAINED_ARMS:
                    max_viol = max(max_viol, float(rec["al_max_violation"]))
                if arm in CM2.FANO_CONSTRAINED_ARMS:
                    n_rinf_final += int(rec["n_r_infeasible_final"])

    gates["G4_count_ll_sanity_and_certs_ok"] = {
        "pass": bool(n_anom == 0 and n_cert_fail == 0),
        "n_positive_count_ll_anomaly": int(n_anom),
        "n_cert_fail": int(n_cert_fail),
    }

    tot_fits = n_c1_ext_fits + n_c1_dev_fits + n_c3_ext_fits + n_c3_dev_fits + n_c4_fits
    tot_evals = n_c1_ext_ev + n_c1_dev_ev + n_c3_ext_ev + n_c3_dev_ev
    g5_ok = bool(
        tot_fits == CM2.EXPECTED_TOTAL_FITS
        and tot_evals == CM2.EXPECTED_TOTAL_REAL_EVALS
        and len(res["c1_ext6"]) == CM2.EXPECTED_COUNTS["c1_ext6_d0"]
        and len(res["c1_dev7"]) == CM2.EXPECTED_COUNTS["c1_dev7_d0"]
    )
    gates["G5_complete_968_fits_and_364_evals"] = {
        "pass": g5_ok,
        "total_fits": int(tot_fits),
        "expected_fits": int(CM2.EXPECTED_TOTAL_FITS),
        "total_real_evals": int(tot_evals),
        "expected_real_evals": int(CM2.EXPECTED_TOTAL_REAL_EVALS),
        "c1_ext6_d0": len(res["c1_ext6"]),
        "c1_dev7_d0": len(res["c1_dev7"]),
    }

    # G6: independent PyTorch float64 AD replay on 8 fitted endpoints (saved al_lam / al_rho)
    ad_specs = [
        ("c1_ext6", "CSH_ZAD_029", 8, 1, "M5_MultiObj"),
        ("c1_ext6", "ZM_2240", 8, 4, "M4_MeanFano_Hard"),
        ("c1_ext6", "UCLA034", 8, 8, "M1_K_Hard"),
        ("c1_dev7", "DY_009", 8, 2, "M3_Var_Soft"),
        ("c1_dev7", "PL050", 8, 8, "M5_MultiObj"),
        ("c3_m16_ext6", "CSH_ZAD_029", 16, 4, "M5_MultiObj"),
        ("c3_m16_dev7", "KS043", 16, 2, "M0_G5"),
    ]
    ad_checks: list[dict[str, Any]] = []
    max_ad_err = 0.0
    for key, an, M, d, arm in ad_specs:
        coh = "ext6" if "ext6" in key else "dev7"
        pd = CM2.load_slice_panel_mceg2(coh, an, M, ext_man, dev_man)
        Ys = pd["Y_fit"][:24]
        bud = CM2.compute_training_moment_budget(pd["Y_fit"], coh, an, M)
        w = res[key][an]["by_d"][str(d)][arm]["winner"]
        raw = np.asarray(w["raw_final"], dtype=np.float64)
        lam = np.asarray(w["al_lam"], dtype=np.float64) if w["al_lam"] else None
        rho = float(w["al_rho"])
        mod = E4.ModelNDLap2Grad(Ys, d, "nb", CM2.DT_250MS)
        ev = MCE1.eval_mceg_obj_grad(mod, raw, arm, bud, al_lam=lam, al_rho=rho, warm=False)
        gt = MCE1.torch_dense_mceg_grad_nd(Ys, d, raw, CM2.DT_250MS, ev["ev"]["z_mode"], arm, bud, lam, rho)
        err = float(E4._rel_err(ev["grad_scaled_al"], gt))
        max_ad_err = max(max_ad_err, err)
        ad_checks.append({"tag": f"{key}:{an}:M{M}:d{d}:{arm}", "rel_err": err, "ok": bool(err <= CM2.ORACLE_TORCH_REL_TOL)})

    # 8th endpoint: C4 synthetic boundary_bursty d=2 T=440 M5_MultiObj
    syn = MCE2.generate_synthetic_c4("boundary_bursty", 2, 440)
    Ys_c4 = syn["Y"][:24]
    bud_c4 = CM2.compute_training_moment_budget(syn["Y"], "c4_synth", "boundary_bursty_d2_T440", CM2.C4_M)
    c4_ent = res["c4_synth"]["boundary_bursty__d2__T440"]["by_arm"]["M5_MultiObj"]
    raw_c4 = np.asarray(c4_ent["winner_raw_final"], dtype=np.float64)
    lam_c4 = np.asarray(c4_ent["winner_al_lam"], dtype=np.float64)
    rho_c4 = float(c4_ent["winner_al_rho"])
    mod_c4 = E4.ModelNDLap2Grad(Ys_c4, 2, "nb", CM2.DT_250MS)
    ev_c4 = MCE1.eval_mceg_obj_grad(mod_c4, raw_c4, "M5_MultiObj", bud_c4, al_lam=lam_c4, al_rho=rho_c4, warm=False)
    gt_c4 = MCE1.torch_dense_mceg_grad_nd(Ys_c4, 2, raw_c4, CM2.DT_250MS, ev_c4["ev"]["z_mode"], "M5_MultiObj", bud_c4, lam_c4, rho_c4)
    err_c4 = float(E4._rel_err(ev_c4["grad_scaled_al"], gt_c4))
    max_ad_err = max(max_ad_err, err_c4)
    ad_checks.append({"tag": "c4:boundary_bursty:d2:T440:M5_MultiObj", "rel_err": err_c4, "ok": bool(err_c4 <= CM2.ORACLE_TORCH_REL_TOL)})

    g6_ok = bool(
        all(x["ok"] for x in ad_checks)
        and max_viol <= CM2.FEAS_HARD_GATE_TOL
        and n_rinf_final == 0
    )
    gates["G6_fitted_endpoint_torch_ad_and_feasibility_ok"] = {
        "pass": g6_ok,
        "max_torch_ad_rel_err": float(max_ad_err),
        "tol": float(CM2.ORACLE_TORCH_REL_TOL),
        "max_al_violation": float(max_viol),
        "feas_tol": float(CM2.FEAS_HARD_GATE_TOL),
        "n_r_infeasible_final": int(n_rinf_final),
        "checks": ad_checks,
    }

    g7_ok = bool(
        max_diff_1 <= CM2.SMC_STABILITY_TOL
        and max_diff_h8 <= CM2.H8_SEQ_STABILITY_TOL
        and max_diff_t8_1 <= CM2.SMC_STABILITY_TOL
        and max_diff_t8_h8 <= CM2.H8_SEQ_STABILITY_TOL
        and mceg_cap_lik == 0
        and mceg_cap_mom == 0
    )
    gates["G7_def_smc_main_and_t8_stability_ok"] = {
        "pass": g7_ok,
        "max_abs_diff_1step": float(max_diff_1),
        "max_abs_diff_h8_seq": float(max_diff_h8),
        "max_abs_diff_t8_1step": float(max_diff_t8_1),
        "max_abs_diff_t8_h8_seq": float(max_diff_t8_h8),
        "mceg_cap_hit_lik": int(mceg_cap_lik),
        "mceg_cap_hit_mom": int(mceg_cap_mom),
    }

    all_pass = all(bool(g["pass"]) for g in gates.values())
    hdr = CM2.artifact_header(CM2.SCHEMA_VALIDATION, proto_ctx=pctx)
    val_out = {
        **hdr,
        "results_sha256": CM2.sha_file(CM2.RESULT_PATH),
        "all_pass": bool(all_pass),
        "n_gates_pass": int(sum(1 for g in gates.values() if g["pass"])),
        "n_gates_total": int(len(gates)),
        "gates": gates,
        "all_finite": True,
    }
    CM2.write_json_strict_atomic(CM2.VALIDATION_PATH, val_out)
    print(f"validation all_pass={all_pass} ({val_out['n_gates_pass']}/{val_out['n_gates_total']}) sha256={CM2.sha_file(CM2.VALIDATION_PATH)}")
    for gk, gv in gates.items():
        print(f"  {gk}: {'PASS' if gv['pass'] else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

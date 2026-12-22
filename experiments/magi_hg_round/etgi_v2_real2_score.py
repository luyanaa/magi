"""Scoring & generative-covariance attribution summary for ETGI v2 Real-Mouse Phase 2."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real2_common as RC


def _med(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _arm_table(p1_animals: dict[str, Any], subset: tuple[str, ...], arm_names: tuple[str, ...]) -> dict[str, Any]:
    out = {}
    for arm in arm_names:
        nll1, nll4, nll8 = [], [], []
        cov_s, off_s, var_max, fano_s, l1_s, z0_s, t10_s = [], [], [], [], [], [], []
        ccov, cvar, czvar, cum8, pks, ph1, pc90, cz0, ct10 = [], [], [], [], [], [], [], [], []
        rcov, roff, rl1, rfano, rpsd, ev95, eo95, rcap = [], [], [], [], [], [], [], 0
        s1s, s2s, r_his = [], [], 0
        for a in subset:
            w = p1_animals[a]["arms"][arm]["winner"]
            ev = w["eval"]; pp = ev["predictive_and_pit"]; st = ev["stationary"]; rl = ev["rollout"]
            nll1.append(ev["eval_nll"])
            nll4.append(pp["multistep_nll"]["4"])
            nll8.append(pp["multistep_nll"]["8"])
            cov_s.append(st["cov_frob_rel_eval"])
            off_s.append(st["offdiag_cov_frob_rel_eval"])
            var_max.append(st["var_ratio_max_vs_eval"])
            fano_s.append(st["fano_med_rel_eval"])
            l1_s.append(st["lag_cov_frob_rel_eval"]["1"])
            z0_s.append(st["zero_rate_mae_eval"])
            t10_s.append(st["tail_mae_eval"]["10"])
            ccov.append(pp["cond_cov_frob_rel"])
            cvar.append(pp["cond_var_ratio_med"])
            czvar.append(pp["cond_zscore_var_med"])
            cum8.append(pp["cum8_cov_frob_rel"])
            pks.append(pp["pit_ks_stat"])
            ph1.append(pp["pit_hist10_l1"])
            pc90.append(pp["pit_cov90"])
            cz0.append(pp["cond_zero_rate_mae"])
            ct10.append(pp["cond_tail_mae"]["10"])
            rcov.append(rl["roll_cov_frob_med"])
            roff.append(rl["roll_offdiag_frob_med"])
            rl1.append(rl["roll_lag1_frob_med"])
            rfano.append(rl["roll_fano_med_rel"])
            rpsd.append(rl["roll_psd_log_mae_med"])
            ev95.append(rl["env95_var_cov"])
            eo95.append(rl["env95_offdiag_cov"])
            rcap += int(rl["rollout_n_rate_capped"])
            s1s.append(max(abs(w["params"]["s1"]), abs(w["params"]["s2"])))
            s2s.append(min(abs(w["params"]["s1"]), abs(w["params"]["s2"])))
            r_his += int(w["n_r_at_hi"])
        out[arm] = {
            "eval_nll_1_mean": _mean(nll1), "eval_nll_4_mean": _mean(nll4), "eval_nll_8_mean": _mean(nll8),
            "stat_cov_frob_med": _med(cov_s), "stat_offdiag_frob_med": _med(off_s),
            "stat_var_ratio_max_med": _med(var_max), "stat_fano_med_rel": _med(fano_s),
            "stat_lag1_frob_med": _med(l1_s), "stat_zero_mae_med": _med(z0_s), "stat_tail10_mae_med": _med(t10_s),
            "cond_cov_frob_med": _med(ccov), "cond_var_ratio_med": _med(cvar), "cond_zscore_var_med": _med(czvar),
            "cum8_cov_frob_med": _med(cum8),
            "pit_ks_med": _med(pks), "pit_hist10_l1_med": _med(ph1), "pit_cov90_med": _med(pc90),
            "cond_zero_mae_med": _med(cz0), "cond_tail10_mae_med": _med(ct10),
            "roll_cov_frob_med": _med(rcov), "roll_offdiag_frob_med": _med(roff),
            "roll_lag1_frob_med": _med(rl1), "roll_fano_med_rel": _med(rfano),
            "roll_psd_log_mae_med": _med(rpsd), "env95_var_cov_mean": _mean(ev95),
            "env95_offdiag_cov_mean": _mean(eo95), "rollout_rate_capped_total": rcap,
            "s_max_med": _med(s1s), "s_min_med": _med(s2s), "n_r_at_hi_total": r_his,
        }
    return out


def main() -> None:
    pctx = RC.check_protocol()
    res = RC.load_json(RC.RESULT_PATH)
    val = RC.load_json(RC.VALIDATION_PATH)
    vc = val["checks"]

    gates = {
        "G1_preserve_8layer_and_m8_35_ok": bool(vc["preserve_8layer_and_m8_35_ok"]),
        "G2_protocol_and_strict_finite_ok": bool(vc["protocol_ok"] and vc["result_protocol_sha_match"] and vc["strict_finite_raw_ok"]),
        "G3_p0_grad_verify_ok": bool(vc["p0_grad_verify_ok"]),
        "G4_p0_poisson_opt_fix_ok": bool(vc["p0_poisson_opt_fix_ok"]),
        "G5_count_ll_sanity_and_certs_ok": bool(vc["count_ll_sanity_and_certs_ok"]),
        "G6_complete_212_fits": bool(vc["complete_212_fits"]),
        "G7_independent_validation_ok": bool(val["all_pass"] and vc["fitted_endpoint_torch_spot_ok"] and vc["smc_stability_ok"]),
    }
    all_pass = bool(all(gates.values()))

    pri_names = tuple(RC.PRIMARY_ARMS.keys())
    all_target_names = pri_names + tuple(RC.TARGET_SENS_ARMS.keys())
    p1 = res["p1_animals"]

    summary_target = _arm_table(p1, RC.TARGET_PAIR, all_target_names)
    summary_all7 = _arm_table(p1, RC.ANIMALS, pri_names)
    summary_wc3 = _arm_table(p1, RC.WHEEL_COMPLETE_ANIMALS, pri_names)

    # P0 plateau summary
    plat_hi = {"lap1": 0, "lap2_exact_grad": 0, "real1_grid": 0}
    for an in RC.ANIMALS:
        pa = res["p0_1d_plateau"]["animals"][an]
        plat_hi["lap1"] += int(pa["lap1_1d"]["winner_n_r_at_hi"])
        plat_hi["lap2_exact_grad"] += int(pa["lap2_1d"]["winner_n_r_at_hi"])
        plat_hi["real1_grid"] += int(pa["lap2_1d"]["real1_grid_n_r_at_hi"])

    hdr = RC.artifact_header(RC.SCHEMA_SCORE, pctx)
    payload = {
        **hdr,
        "gates": gates,
        "all_gates_pass": all_pass,
        "p0_plateau_r_hi": plat_hi,
        "p0_plateau_pl050_j4": res["p0_1d_plateau"]["pl050_j4_check"],
        "target_pair": summary_target,
        "all_7": summary_all7,
        "wheel_complete_3": summary_wc3,
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.SCORE_PATH, payload)

    print(f"SCORE all_gates_pass={all_pass} gates={gates}", flush=True)
    print(f"P0_PLATEAU r>=9.5e4: {plat_hi} | PL050 j=4: {payload['p0_plateau_pl050_j4']}", flush=True)
    print("\n=== ALL 7 MICE: G0-G5 ===")
    for arm, d in summary_all7.items():
        print(
            f"  {arm:8s} | nll1={d['eval_nll_1_mean']:.4f} nll8={d['eval_nll_8_mean']:.4f} | "
            f"stat_cov={d['stat_cov_frob_med']:.3f} off={d['stat_offdiag_frob_med']:.3f} vrmax={d['stat_var_ratio_max_med']:.2f} | "
            f"roll_cov={d['roll_cov_frob_med']:.3f} psd={d['roll_psd_log_mae_med']:.3f} envV={d['env95_var_cov_mean']:.2f} | "
            f"cond_cov={d['cond_cov_frob_med']:.3f} pit_ks={d['pit_ks_med']:.3f} s_max={d['s_max_med']:.3f} r_hi={d['n_r_at_hi_total']}",
            flush=True,
        )
    print("\n=== TARGET PAIR (CSH_ZAD_025, DY_009) ===")
    for arm, d in summary_target.items():
        print(
            f"  {arm:10s} | nll1={d['eval_nll_1_mean']:.4f} stat_cov={d['stat_cov_frob_med']:.3f} off={d['stat_offdiag_frob_med']:.3f} "
            f"vrmax={d['stat_var_ratio_max_med']:.2f} roll_cov={d['roll_cov_frob_med']:.3f} psd={d['roll_psd_log_mae_med']:.3f} "
            f"envV={d['env95_var_cov_mean']:.2f} pit_ks={d['pit_ks_med']:.3f} s_max={d['s_max_med']:.3f}",
            flush=True,
        )
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

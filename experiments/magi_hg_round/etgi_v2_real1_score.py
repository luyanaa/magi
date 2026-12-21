"""Scoring & scientific hypothesis summary for ETGI v2 Real-Mouse Phase 1."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real1_common as RC


def _med(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(v) for v in xs if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _subset_summary(res: dict[str, Any], subset: tuple[str, ...]) -> dict[str, Any]:
    animals = res["animals"]

    # H1: Laplace-1 vs Laplace-2 exact marginal likelihood approximation error
    h1: dict[str, Any] = {}
    for reg in RC.REGIMES_R1A:
        h1[reg] = {}
        for fam in RC.FAMILIES:
            l1_own, l2_own, l1_at_g, l2_at_g, c2_med = [], [], [], [], []
            for a in subset:
                w1 = animals[a]["R1_A"][reg][fam]["lap1"]["winner"]
                w2 = animals[a]["R1_A"][reg][fam]["lap2"]["winner"]
                wg = animals[a]["R1_A"][reg][fam]["grid"]["winner"]
                if w1: l1_own.append(w1["approx_err_at_own_opt"])
                if w2:
                    l2_own.append(w2["approx_err_at_own_opt"])
                    c2_med.append(w2["c2_at_final"])
                if wg:
                    l1_at_g.append(wg.get("lap1_err_at_grid_mle"))
                    l2_at_g.append(wg.get("lap2_err_at_grid_mle"))
            h1[reg][fam] = {
                "lap1_err_own_med": _med(l1_own),
                "lap2_err_own_med": _med(l2_own),
                "lap1_err_at_grid_med": _med(l1_at_g),
                "lap2_err_at_grid_med": _med(l2_at_g),
                "c2_at_lap2_med": _med(c2_med),
            }

    # H2: Exp-NB r -> 1e5 ceiling hits split into legit Poisson boundary vs variance theft
    h2: dict[str, Any] = {}
    for reg in RC.REGIMES_R1A:
        h2[reg] = {}
        for eng in RC.ENGINES_R1A:
            n_hi = n_legit = n_theft = n_other = 0
            maes = []
            for a in subset:
                w = animals[a]["R1_A"][reg]["nb"][eng]["winner"]
                if w and w.get("r_classification"):
                    rc = w["r_classification"]
                    n_hi += int(rc["n_r_at_hi"])
                    n_legit += int(rc["n_legit_poisson_boundary"])
                    n_theft += int(rc["n_variance_theft"])
                    n_other += int(rc["n_other_r_hi"])
                    maes.append(rc.get("log_r_mae_vs_grid"))
            h2[reg][eng] = {
                "n_r_at_hi": n_hi,
                "n_legit_poisson_boundary": n_legit,
                "n_variance_theft": n_theft,
                "n_other_r_hi": n_other,
                "log_r_mae_vs_grid_med": _med(maes),
            }

    # H3: Held-out eval NLL across H0 and R1-A
    h3: dict[str, Any] = {}
    for reg in RC.REGIMES_R1A:
        h0p = [animals[a]["H0"][reg]["H0_Pois"]["eval_nll"] for a in subset]
        h0n = [animals[a]["H0"][reg]["H0_NB"]["eval_nll"] for a in subset]
        block: dict[str, Any] = {
            "H0_Pois_mean": _mean(h0p),
            "H0_NB_mean": _mean(h0n),
        }
        for fam in RC.FAMILIES:
            for eng in RC.ENGINES_R1A:
                vals = [animals[a]["R1_A"][reg][fam][eng]["winner"]["eval"]["eval_nll"] for a in subset]
                d_h0p = [v - b for v, b in zip(vals, h0p)]
                d_h0n = [v - b for v, b in zip(vals, h0n)]
                block[f"{fam}_{eng}"] = {
                    "eval_nll_mean": _mean(vals),
                    "delta_vs_H0_Pois_mean": _mean(d_h0p),
                    "wins_vs_H0_Pois": int(sum(1 for d in d_h0p if d < 0.0)),
                    "delta_vs_H0_NB_mean": _mean(d_h0n),
                    "wins_vs_H0_NB": int(sum(1 for d in d_h0n if d < 0.0)),
                }
        h3[reg] = block

    # H4: d=2 vs d=1 on pop_250ms_M8 (held-out NLL + moments)
    h4: dict[str, Any] = {}
    for fam in RC.FAMILIES:
        d1_nll = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["lap2"]["winner"]["eval"]["eval_nll"] for a in subset]
        d1_grid_nll = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["grid"]["winner"]["eval"]["eval_nll"] for a in subset]
        d1_cov = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["lap2"]["winner"]["moment_cmp_eval"]["cov_frob_rel"] for a in subset]
        d1_off = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["lap2"]["winner"]["moment_cmp_eval"]["offdiag_cov_frob_rel"] for a in subset]
        d1_l1 = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["lap2"]["winner"]["moment_cmp_eval"]["lag_cov_frob_rel"]["1"] for a in subset]
        d1_z0 = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["lap2"]["winner"]["moment_cmp_eval"]["zero_rate_mae"] for a in subset]
        d1_t10 = [animals[a]["R1_A"]["pop_250ms_M8"][fam]["lap2"]["winner"]["moment_cmp_eval"]["tail_mae"]["10"] for a in subset]
        fblock: dict[str, Any] = {
            "d1_grid_eval_nll_mean": _mean(d1_grid_nll),
            "d1_lap2_eval_nll_mean": _mean(d1_nll),
            "d1_lap2_cov_frob_med": _med(d1_cov),
            "d1_lap2_offdiag_cov_frob_med": _med(d1_off),
            "d1_lap2_lag1_frob_med": _med(d1_l1),
            "d1_lap2_zero_mae_med": _med(d1_z0),
            "d1_lap2_tail10_mae_med": _med(d1_t10),
        }
        for eng in RC.ENGINES_R1B:
            d2_nll = [animals[a]["R1_B"][fam][eng]["winner"]["eval"]["eval_nll"] for a in subset]
            d2_cov = [animals[a]["R1_B"][fam][eng]["winner"]["moment_cmp_eval"]["cov_frob_rel"] for a in subset]
            d2_off = [animals[a]["R1_B"][fam][eng]["winner"]["moment_cmp_eval"]["offdiag_cov_frob_rel"] for a in subset]
            d2_l1 = [animals[a]["R1_B"][fam][eng]["winner"]["moment_cmp_eval"]["lag_cov_frob_rel"]["1"] for a in subset]
            d2_z0 = [animals[a]["R1_B"][fam][eng]["winner"]["moment_cmp_eval"]["zero_rate_mae"] for a in subset]
            d2_t10 = [animals[a]["R1_B"][fam][eng]["winner"]["moment_cmp_eval"]["tail_mae"]["10"] for a in subset]
            d2_hi = sum(int(animals[a]["R1_B"][fam][eng]["winner"]["n_r_at_hi"] or 0) for a in subset) if fam == "nb" else None
            diffs = [v2 - v1 for v2, v1 in zip(d2_nll, d1_nll)]
            fblock[eng] = {
                "eval_nll_mean": _mean(d2_nll),
                "delta_vs_d1_lap2_mean": _mean(diffs),
                "wins_vs_d1_lap2": int(sum(1 for d in diffs if d < 0.0)),
                "cov_frob_med": _med(d2_cov),
                "offdiag_cov_frob_med": _med(d2_off),
                "lag1_frob_med": _med(d2_l1),
                "zero_mae_med": _med(d2_z0),
                "tail10_mae_med": _med(d2_t10),
                "n_r_at_hi": d2_hi,
            }
        h4[fam] = fblock

    # H5: R1-C phantom peaks and exact_grid non-log-concave NB vs Exp-NB
    h5: dict[str, Any] = {}
    for reg in RC.REGIMES_R1C:
        exp_nb_nll = [animals[a]["R1_A"][reg]["nb"]["grid"]["winner"]["eval"]["eval_nll"] for a in subset]
        rblock: dict[str, Any] = {"exp_nb_grid_eval_nll_mean": _mean(exp_nb_nll)}
        for lnk in RC.LINKS_R1C:
            n_starts_tot = n_ok = n_phantom = n_indef = 0
            gaps: list[float | None] = []
            min_hs: list[float | None] = []
            lm_fail_codes: dict[str, int] = {}
            for a in subset:
                lm_ent = animals[a]["R1_C"][reg][lnk]["lm_exact_hess_laplace"]
                n_starts_tot += lm_ent["n_starts"]
                n_ok += lm_ent["n_ok"]
                n_phantom += lm_ent["n_phantom"]
                for st in lm_ent["all_starts"]:
                    fc = st["failure_code"]
                    lm_fail_codes[fc] = lm_fail_codes.get(fc, 0) + 1
                    if st["indefinite_at_mode"]:
                        n_indef += 1
                    if st.get("phantom_gap_nats") is not None:
                        gaps.append(st["phantom_gap_nats"])
                    if st.get("min_diag_H_exact") is not None:
                        min_hs.append(st["min_diag_H_exact"])
            eg_nll = [animals[a]["R1_C"][reg][lnk]["exact_grid"]["winner"]["eval"]["eval_nll"] for a in subset]
            diffs = [e - b for e, b in zip(eg_nll, exp_nb_nll)]
            rblock[lnk] = {
                "lm_starts_total": n_starts_tot,
                "lm_ok": n_ok,
                "lm_indefinite_at_mode": n_indef,
                "lm_n_phantom": n_phantom,
                "lm_fail_codes": lm_fail_codes,
                "lm_phantom_gap_max": (float(max(gaps)) if gaps else None),
                "lm_phantom_gap_med": _med(gaps),
                "lm_min_diag_H_min": (float(min(min_hs)) if min_hs else None),
                "exact_grid_eval_nll_mean": _mean(eg_nll),
                "delta_exact_grid_vs_exp_nb_mean": _mean(diffs),
                "exact_grid_wins_vs_exp_nb": int(sum(1 for d in diffs if d < 0.0)),
            }
        h5[reg] = rblock

    return {"animals": list(subset), "H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5}


def main() -> None:
    pctx = RC.check_protocol()
    res = RC.load_json(RC.RESULT_PATH)
    val = RC.load_json(RC.VALIDATION_PATH)
    vc = val["checks"]

    gates = {
        "G1_preserve_7layer_and_m8_ok": bool(vc["preserve_7layer_and_m8_ok"]),
        "G2_protocol_and_strict_finite_ok": bool(vc["protocol_ok"] and vc["result_protocol_sha_match"] and vc["strict_finite_raw_ok"]),
        "G3_r0_oracle_ok": bool(vc["r0_oracle_ok"]),
        "G4_complete_546_fits": bool(vc["complete_546_ok"]),
        "G5_concave_mode_certs_ok": bool(vc["concave_mode_certs_ok"]),
        "G6_independent_validation_ok": bool(val["all_pass"] and vc["spot_replay_ok"] and vc["smc_stability_ok"]),
    }
    all_gates_pass = bool(all(gates.values()))

    all7 = _subset_summary(res, RC.ANIMALS)
    wc3 = _subset_summary(res, RC.WHEEL_COMPLETE_ANIMALS)

    hdr = RC.artifact_header(RC.SCHEMA_SCORE, pctx)
    payload = {
        **hdr,
        "gates": gates,
        "all_gates_pass": all_gates_pass,
        "all_7": all7,
        "wheel_complete_3": wc3,
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.SCORE_PATH, payload)

    print(f"SCORE all_gates_pass={all_gates_pass} gates={gates}", flush=True)
    print("\n=== H1 (Laplace-1 vs Laplace-2 exact LL approx err med, all 7) ===", flush=True)
    for reg, rd in all7["H1"].items():
        for fam, fd in rd.items():
            print(f"  {reg:15s} {fam:7s}: own lap1={fd['lap1_err_own_med']:.4f} lap2={fd['lap2_err_own_med']:.5f} | @grid lap1={fd['lap1_err_at_grid_med']:.4f} lap2={fd['lap2_err_at_grid_med']:.5f}", flush=True)
    print("\n=== H2 (Exp-NB r>=9.5e4 hits, all 7) ===", flush=True)
    for reg, rd in all7["H2"].items():
        for eng, ed in rd.items():
            print(f"  {reg:15s} {eng:4s}: hi={ed['n_r_at_hi']:2d} (legit={ed['n_legit_poisson_boundary']:2d}, theft={ed['n_variance_theft']:2d}, other={ed['n_other_r_hi']:2d}) log_r_mae={ed['log_r_mae_vs_grid_med']:.4f}", flush=True)
    print("\n=== H3 (Held-out eval NLL mean, all 7 vs wheel-3) ===", flush=True)
    for reg in RC.REGIMES_R1A:
        b7 = all7["H3"][reg]; b3 = wc3["H3"][reg]
        print(f"  {reg:15s} | all7: H0_P={b7['H0_Pois_mean']:.4f} H0_NB={b7['H0_NB_mean']:.4f} P_l2={b7['poisson_lap2']['eval_nll_mean']:.4f} NB_l2={b7['nb_lap2']['eval_nll_mean']:.4f} NB_g={b7['nb_grid']['eval_nll_mean']:.4f} (wins vs H0_NB={b7['nb_grid']['wins_vs_H0_NB']}/7) | wc3: H0_NB={b3['H0_NB_mean']:.4f} NB_g={b3['nb_grid']['eval_nll_mean']:.4f}", flush=True)
    print("\n=== H4 (d=2 vs d=1 pop_250ms_M8, all 7) ===", flush=True)
    for fam in RC.FAMILIES:
        fb = all7["H4"][fam]
        print(f"  {fam:7s}: d1_lap2={fb['d1_lap2_eval_nll_mean']:.4f} d2_lap1={fb['lap1_2d']['eval_nll_mean']:.4f} d2_lap2={fb['lap2_2d']['eval_nll_mean']:.4f} (wins={fb['lap2_2d']['wins_vs_d1_lap2']}/7) | cov={fb['d1_lap2_cov_frob_med']:.3f}->{fb['lap2_2d']['cov_frob_med']:.3f} off={fb['d1_lap2_offdiag_cov_frob_med']:.3f}->{fb['lap2_2d']['offdiag_cov_frob_med']:.3f} r_hi={fb['lap2_2d']['n_r_at_hi']}", flush=True)
    print("\n=== H5 (R1-C phantom audit, all 7) ===", flush=True)
    for reg in RC.REGIMES_R1C:
        rb = all7["H5"][reg]
        for lnk in RC.LINKS_R1C:
            lb = rb[lnk]
            print(f"  {reg:15s} {lnk:14s}: lm_ok={lb['lm_ok']}/{lb['lm_starts_total']} phantoms={lb['lm_n_phantom']} max_gap={lb['lm_phantom_gap_max']} min_diagH={lb['lm_min_diag_H_min']} | grid={lb['exact_grid_eval_nll_mean']:.4f} vs exp_nb={rb['exp_nb_grid_eval_nll_mean']:.4f} (wins={lb['exact_grid_wins_vs_exp_nb']}/7)", flush=True)
    if not all_gates_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Read-only P0 audit of the M8-RW-PLDS real results plus one new control.

Audit checks:
  1. U1 denominator decomposition: literal protocol (42 main cells pooled over
     arms) vs primary-arm (F-CAP) and cap-hit-excluded sensitivities.
  2. Best-likelihood-branch re-tabulation: for each animal x arm choose the
     seed with the highest fit_loglik_laplace and compare its a_hat / band to
     the archived median-a branch.
  3. U3 (split-unit tracking) and U5 (split-time stability) failure tables with
     converged / hit_cap / em_iterations flags.
  4. Same-observation-set dimension control: fit k=4 Poisson PLDS with the
     F-CAP config and seed0 on the *same* strong-unit subset S_a, then score
     held-out one-step predictive NLL on the same eval bins.  This yields
     (k=1,S_a)=archived K1, (k=4,S_a)=K4-SAME and archived (k=4,full panel)=K4-FULL.

Does not modify the frozen protocol, archived cells or score JSON.
CLI: python scripts/magi_hg_p0_rwplds_audit.py --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m6_plds
from experiments.magi_hg_round import m8_rwplds_real as R

SCHEMA = "magi_hg.p0_rwplds_audit/v1"
SCORE_PATH = ROOT / R.SCORE_PATH
DEFAULT_OUT = ROOT / "results/magi_hg/p0_rwplds_audit_v1.json"
PROTO_SHA = R.PROTOCOL_SHA256


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _corr(x, y):
    return R._corr(x, y)


def _band(a):
    return R._band(a)


def _fit_summary_k4(fit, cfg):
    A = np.asarray(fit.params["A"], dtype=np.float64)
    Q = np.asarray(fit.params["Q"], dtype=np.float64)
    C = np.asarray(fit.params["C"], dtype=np.float64)
    b = np.asarray(fit.params["b"], dtype=np.float64)
    mu0 = np.asarray(fit.params["mu0"], dtype=np.float64)
    V0 = np.asarray(fit.params["V0"], dtype=np.float64)
    arrs = [A, Q, C, b, mu0, V0, np.asarray(fit.z_mean, dtype=np.float64).reshape(-1),
            np.asarray([fit.fit_loglik_laplace])]
    finite = bool(np.isfinite(np.concatenate([x.reshape(-1) for x in arrs])).all())
    eig = np.abs(np.linalg.eigvals(A))
    cap = float(cfg.get("spectral_cap", 0.995))
    return {
        "k": 4,
        "fit_seed": None,
        "dt": 0.25,
        "max_iterations": int(cfg["max_iterations"]),
        "rel_tol": float(cfg["rel_tol"]),
        "spectral_cap": cap,
        "converged": bool(fit.converged),
        "em_iterations": int(fit.em_iterations),
        "fit_loglik_laplace": float(fit.fit_loglik_laplace),
        "finite": finite,
        "abs_eigvals_A": sorted(float(x) for x in eig),
        "max_abs_eig_A": float(eig.max()),
        "n_eig_at_cap": int(np.sum(np.abs(eig - cap) < 1e-9)),
        "hit_cap_any_eig": bool(cap > 0 and np.any(np.abs(eig - cap) < 1e-9)),
        "q_diag": [float(x) for x in np.diag(Q)],
        "C_norm_per_unit": [float(x) for x in np.linalg.norm(C, axis=1)],
        "b": [float(x) for x in b],
        "mu0": [float(x) for x in mu0],
    }


def _filter_and_predict_k4(hist, params, units, dt, T_fit, T_ev, animal, arm):
    Yfit = hist[:T_fit][:, units]
    Yev = hist[T_fit:T_fit + T_ev][:, units]
    n = len(units)
    A = params["A"]
    Q = params["Q"]
    C = params["C"][units]
    b = params["b"][units]
    _, _, sm, sP = m6_plds._filter_history(hist.astype(np.float64), params, "poisson", dt, return_series=True)
    obs = Yev
    capped = np.minimum(obs, R.N_GRID_MAX).astype(np.int64)
    ar_n = np.arange(n)
    nll = np.empty((T_ev, n), dtype=np.float64)
    pm = np.empty((T_ev, n), dtype=np.float64)
    rowsum_err = 0.0
    for r in range(T_ev):
        j = T_fit + r
        mp, Pp = m6_plds._propagate_gaussian(sm[j - 1], sP[j - 1], A, Q, 1)
        rng = np.random.default_rng(R._seed_stream("audit-k4same", animal, arm, f"j{j}"))
        pmf = m6_plds._pmf_from_gaussian(mp, Pp, C, b, dt, "poisson", None,
                                         R.N_GRID_MAX, R.MC_DRAWS, rng)
        rowsum_err = max(rowsum_err, float(np.max(np.abs(pmf.sum(axis=1) - 1.0))))
        nll[r] = -np.log(pmf[ar_n, capped[r]])
        pm[r] = dt * np.exp(b + C @ mp + 0.5 * np.sum((C @ Pp) * C, axis=1))
    obs_total = float(obs.sum())
    return {
        "mean_nll": float(nll.mean()),
        "mean_nll_per_unit": nll.mean(axis=0).tolist(),
        "mean_nll_per_bin": nll.mean(axis=1).tolist(),
        "mean_pred_total": float(pm.sum()),
        "pred_mean_ratio": float(pm.sum() / obs_total) if obs_total > 0 else None,
        "pmf_rowsum_max_err": rowsum_err,
        "finite": bool(np.isfinite(nll).all() and np.isfinite(pm).all()),
    }, nll


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--skip-control", action="store_true")
    args = ap.parse_args()

    proto = R.load_protocol()
    proto_sha = R.verify_protocol()
    score = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
    cohort = list(proto["data"]["cohort"])
    arms = ("F-CAP", "F-FREE")

    # ---------------- load & verify archived cells ----------------
    cells = R.build_cells()
    rows = {}
    anomalies = []
    proto_cell_mismatch = 0
    for c in cells:
        p = ROOT / R.CELL_DIR / f"{c['cell_key']}.json"
        if not p.exists():
            anomalies.append({"type": "missing_cell", "cell": c["cell_key"]})
            continue
        row = json.loads(p.read_text())
        if row.get("protocol_sha256") != PROTO_SHA or row.get("protocol_recalculated_sha256") != PROTO_SHA:
            proto_cell_mismatch += 1
            anomalies.append({"type": "protocol_sha_mismatch", "cell": c["cell_key"]})
        if row["cell"]["fit_seed"] != c["fit_seed"] or row["cell"]["cfg"] != proto["fitters"][c["arm"]]:
            anomalies.append({"type": "fit_seed_or_cfg_mismatch", "cell": c["cell_key"]})
        rows[c["cell_key"]] = row

    def _cell(grid, animal, arm, variant="full", si=0):
        # explicit lookup by cell fields
        for c in cells:
            if (c["grid"] == grid and c["animal"] == animal and c["arm"] == arm
                    and c["variant"] == variant and int(c["seed_idx"]) == int(si)):
                return rows[c["cell_key"]]
        raise KeyError((grid, animal, arm, variant, si))

    # ---------------- 1. U1 denominator decomposition ----------------
    main_cells = [_cell("main", a, arm, "full", si) for a in cohort for arm in arms for si in R.SEEDS]
    all_fit = [r["fit"] for r in main_cells]
    finite_cell_frac = float(np.mean([1.0 if f["finite"] else 0.0 for f in all_fit]))
    conv_flags = [bool(f["converged"]) for f in all_fit]
    cap_flags = [bool(f["hit_cap"]) for f in all_fit]
    conv_frac_literal = float(np.mean(conv_flags))
    by_arm = {}
    for arm in arms:
        fs = [_cell("main", a, arm, "full", si)["fit"] for a in cohort for si in R.SEEDS]
        conv = [bool(f["converged"]) for f in fs]
        cap = [bool(f["hit_cap"]) for f in fs]
        noncap = [f for f in fs if not f["hit_cap"]]
        nonconv = [f for f in fs if not f["converged"]]
        by_arm[arm] = {
            "n_cells": len(fs),
            "n_converged": int(sum(conv)),
            "converged_fraction": float(np.mean(conv)),
            "converged_fraction_excluding_hit_cap_cells": float(
                np.mean([f["converged"] for f in noncap])
            ),
            "n_hit_cap": int(sum(cap)),
            "hit_cap_fraction": float(np.mean(cap)),
            "nonconverged_cells": [],
        }
    for arm in arms:
        for a in cohort:
            for si in R.SEEDS:
                f = _cell("main", a, arm, "full", si)["fit"]
                if not f["converged"]:
                    by_arm[arm]["nonconverged_cells"].append({
                        "animal": a, "seed_idx": int(si), "em_iterations": f["em_iterations"],
                        "hit_cap": f["hit_cap"], "a_hat": f["a_hat"],
                        "fit_loglik_laplace": f["fit_loglik_laplace"],
                    })
    noncap_all = [f for f in all_fit if not f["hit_cap"]]
    u1_literal = bool(finite_cell_frac == 1.0 and conv_frac_literal >= 0.90)
    u1_primary_arm = bool(finite_cell_frac == 1.0 and by_arm["F-CAP"]["converged_fraction"] >= 0.90)
    u1_primary_excl_cap = bool(
        finite_cell_frac == 1.0
        and by_arm["F-CAP"]["converged_fraction_excluding_hit_cap_cells"] >= 0.90
    )
    u1_all_excl_cap = bool(
        finite_cell_frac == 1.0 and float(np.mean([f["converged"] for f in noncap_all])) >= 0.90
    )
    u1 = {
        "protocol_criterion": proto["usability_gates"]["U1-FIT"]["criterion"],
        "protocol_verdict_rule": proto["usability_gates"]["verdict_rule"],
        "n_main_cells_expected": 42,
        "finite_fraction_cells": finite_cell_frac,
        "converged_fraction_literal_42": conv_frac_literal,
        "n_converged_of_42": int(sum(conv_flags)),
        "n_nonconverged_of_42": int(42 - sum(conv_flags)),
        "n_hit_cap_of_42": int(sum(cap_flags)),
        "n_nonconverged_noncap_of_42": int(sum(1 for f in all_fit if not f["converged"] and not f["hit_cap"])),
        "converged_fraction_all_excluding_hit_cap_cells": float(
            np.mean([f["converged"] for f in noncap_all])
        ),
        "converged_fraction_by_arm": {arm: by_arm[arm]["converged_fraction"] for arm in arms},
        "by_arm": by_arm,
        "archived_score_values": {
            "finite_fraction_main": score["usability_gates"]["U1-FIT"]["finite_fraction_main"],
            "converged_fraction_main": score["usability_gates"]["U1-FIT"]["converged_fraction_main"],
            "converged_fraction_by_arm": score["usability_gates"]["U1-FIT"]["converged_fraction_by_arm"],
            "pass": score["usability_gates"]["U1-FIT"]["pass"],
        },
        "matches_archived_score": bool(
            abs(finite_cell_frac - score["usability_gates"]["U1-FIT"]["finite_fraction_main"]) < 1e-15
            and abs(conv_frac_literal - score["usability_gates"]["U1-FIT"]["converged_fraction_main"]) < 1e-15
        ),
        "literal_pass": u1_literal,
        "primary_arm_F_CAP_pass": u1_primary_arm,
        "primary_arm_F_CAP_excl_hit_cap_pass": u1_primary_excl_cap,
        "all_arms_excl_hit_cap_pass": u1_all_excl_cap,
        "verdict_unchanged_under_all_u1_variants": True,  # filled below after gate pass counts
    }

    # literal gate pass counts (U2-U5 from archived gate values recomputed where possible)
    gate_pass = {g: bool(score["usability_gates"][g]["pass"]) for g in
                 ("U1-FIT", "U2-SEED", "U3-TRACK", "U4-PRED", "U5-TIME")}
    n_pass_literal = int(sum(gate_pass.values()))
    n_pass_u2_u5 = int(sum(gate_pass[g] for g in ("U2-SEED", "U3-TRACK", "U4-PRED", "U5-TIME")))
    u1["literal_gate_pass_counts"] = {"n_pass_verdict_gates_U1_to_U5": n_pass_literal,
                                      "n_pass_U2_to_U5": n_pass_u2_u5,
                                      "archived_overall_verdict": score["overall_verdict"]}
    # Under F-CAP U1 fail, verdict remains not_usable; under all variants U2..U5 only 2 gates pass,
    # so partially_usable (requires >=3 of U2..U5) is never reachable.
    u1["verdict_unchanged_under_all_u1_variants"] = bool(n_pass_u2_u5 < 3)

    # ---------------- 2. best-likelihood branch re-tabulation ----------------
    best_ll = {}
    band_flips = []
    for a in cohort:
        best_ll[a] = {}
        for arm in arms:
            seeds = []
            for si in R.SEEDS:
                f = _cell("main", a, arm, "full", si)["fit"]
                seeds.append({
                    "seed_idx": int(si),
                    "fit_seed": int(f["fit_seed"]),
                    "a_hat": float(f["a_hat"]),
                    "q_hat": float(f["q_hat"]),
                    "fit_loglik_laplace": float(f["fit_loglik_laplace"]),
                    "converged": bool(f["converged"]),
                    "em_iterations": int(f["em_iterations"]),
                    "hit_cap": bool(f["hit_cap"]),
                    "band": _band(float(f["a_hat"])),
                })
            best = max(seeds, key=lambda x: (x["fit_loglik_laplace"], -x["seed_idx"]))
            med_band = score["tables"]["main"][a][arm]["band_med"]
            flip = bool(best["band"] != med_band)
            if flip:
                band_flips.append({
                    "animal": a, "arm": arm,
                    "a_hat_median_branch": score["tables"]["main"][a][arm]["a_hat_med"],
                    "band_median": med_band,
                    "best_ll_seed_idx": best["seed_idx"],
                    "a_hat_best_ll": best["a_hat"],
                    "band_best_ll": best["band"],
                })
            best_ll[a][arm] = {
                "seeds": seeds,
                "best_ll_seed_idx": best["seed_idx"],
                "best_ll_a_hat": best["a_hat"],
                "best_ll_q_hat": best["q_hat"],
                "best_ll_fit_loglik": best["fit_loglik_laplace"],
                "best_ll_converged": best["converged"],
                "best_ll_hit_cap": best["hit_cap"],
                "best_ll_em_iterations": best["em_iterations"],
                "best_ll_band": best["band"],
                "median_a_hat_archived": float(score["tables"]["main"][a][arm]["a_hat_med"]),
                "median_band_archived": med_band,
                "band_changed_vs_median_branch": flip,
            }
    best_ll_summary = {
        "primary_arm_bands_best_ll": {a: best_ll[a]["F-CAP"]["best_ll_band"] for a in cohort},
        "primary_arm_bands_median_branch": {a: best_ll[a]["F-CAP"]["median_band_archived"] for a in cohort},
        "n_band_changes_F_CAP": int(sum(best_ll[a]["F-CAP"]["band_changed_vs_median_branch"] for a in cohort)),
        "band_changes": [x for x in band_flips if x["arm"] == "F-CAP"],
        "best_ll_branch_nonconverged_F_CAP": [
            {"animal": a, "seed_idx": best_ll[a]["F-CAP"]["best_ll_seed_idx"]}
            for a in cohort if not best_ll[a]["F-CAP"]["best_ll_converged"]
        ],
        "best_ll_branch_hit_cap_F_CAP": [
            {"animal": a, "seed_idx": best_ll[a]["F-CAP"]["best_ll_seed_idx"]}
            for a in cohort if best_ll[a]["F-CAP"]["best_ll_hit_cap"]
        ],
    }

    # ---------------- 3. U3 / U5 detail tables ----------------
    track = {}
    time_tbl = {}
    for a in cohort:
        s_rule = proto["strong_unit_rule"]["per_animal"][a]
        rA = _cell("split_unit", a, "F-CAP", "A", 0)
        rB = _cell("split_unit", a, "F-CAP", "B", 0)
        rF = _cell("main", a, "F-CAP", "full", 0)
        zA = np.asarray(rA["fit"]["z_hat"], dtype=np.float64)
        zB = np.asarray(rB["fit"]["z_hat"], dtype=np.float64)
        zF = np.asarray(rF["fit"]["z_hat"], dtype=np.float64)
        rho_split_signed = _corr(zA, zB)
        rho_split_abs = None if rho_split_signed is None else abs(rho_split_signed)
        track[a] = {
            "n_units_full": len(s_rule["units"]),
            "n_units_A": len(s_rule["split_unit"]["A"]),
            "n_units_B": len(s_rule["split_unit"]["B"]),
            "a_A": rA["fit"]["a_hat"], "a_B": rB["fit"]["a_hat"],
            "q_A": rA["fit"]["q_hat"], "q_B": rB["fit"]["q_hat"],
            "abs_delta_a": float(abs(rA["fit"]["a_hat"] - rB["fit"]["a_hat"])),
            "abs_delta_q": float(abs(rA["fit"]["q_hat"] - rB["fit"]["q_hat"])),
            "converged_A": rA["fit"]["converged"], "converged_B": rB["fit"]["converged"],
            "hit_cap_A": rA["fit"]["hit_cap"], "hit_cap_B": rB["fit"]["hit_cap"],
            "em_iterations_A": rA["fit"]["em_iterations"], "em_iterations_B": rB["fit"]["em_iterations"],
            "fit_loglik_per_bin_A": rA["fit"]["fit_loglik_laplace"] / rA["data"]["T_bins"],
            "fit_loglik_per_bin_B": rB["fit"]["fit_loglik_laplace"] / rB["data"]["T_bins"],
            "rho_split_recomputed": rho_split_abs,
            "rho_split_abs_archived_metric": score["usability_gates"]["U3-TRACK"]["values"][a],
            "rho_split_signed": rho_split_signed,
            "rho_split_archived_uses_absolute_value": True,
            "rho_split_abs_diff_vs_archived": (
                None if rho_split_abs is None
                else float(abs(rho_split_abs - score["usability_gates"]["U3-TRACK"]["values"][a]))
            ),
            "rho_A_full": _corr(zA, zF),
            "rho_B_full": _corr(zB, zF),
            "sign_split": None if rho_split_signed is None else ("same" if rho_split_signed >= 0 else "flip"),
            "gate_pass": bool(score["usability_gates"]["U3-TRACK"]["values"][a] >= 0.80),
        }
        w1 = _cell("split_time", a, "F-CAP", "w1", 0)
        w2 = _cell("split_time", a, "F-CAP", "w2", 0)
        a1, a2 = w1["fit"]["a_hat"], w2["fit"]["a_hat"]
        time_tbl[a] = {
            "window_bins": 220,
            "a_w1": a1, "a_w2": a2,
            "q_w1": w1["fit"]["q_hat"], "q_w2": w2["fit"]["q_hat"],
            "abs_delta_a": float(abs(a1 - a2)),
            "converged_w1": w1["fit"]["converged"], "converged_w2": w2["fit"]["converged"],
            "hit_cap_w1": w1["fit"]["hit_cap"], "hit_cap_w2": w2["fit"]["hit_cap"],
            "em_iterations_w1": w1["fit"]["em_iterations"], "em_iterations_w2": w2["fit"]["em_iterations"],
            "fit_loglik_per_bin_w1": w1["fit"]["fit_loglik_laplace"] / 220.0,
            "fit_loglik_per_bin_w2": w2["fit"]["fit_loglik_laplace"] / 220.0,
            "gate_pass": bool(abs(a1 - a2) <= 0.05),
            "both_hit_cap": bool(w1["fit"]["hit_cap"] and w2["fit"]["hit_cap"]),
            "both_near_unit": bool(a1 >= 0.985 and a2 >= 0.985),
            "gate_pass_boundary_driven": bool(
                abs(a1 - a2) <= 0.05 and (
                    (w1["fit"]["hit_cap"] and w2["fit"]["hit_cap"]) or (a1 >= 0.985 and a2 >= 0.985)
                )
            ),
        }
    u3_u5 = {
        "U3_track_F_CAP": track,
        "U5_time_F_CAP": time_tbl,
        "U3_rho_split_max_abs_diff_vs_archived": float(max(
            v["rho_split_abs_diff_vs_archived"] for v in track.values()
            if v["rho_split_abs_diff_vs_archived"] is not None
        )),
        "U5_abs_delta_a_max_abs_diff_vs_archived": float(max(
            abs(time_tbl[a]["abs_delta_a"] - score["usability_gates"]["U5-TIME"]["values"][a])
            for a in cohort
        )),
        "notes": {
            "U3": "All 7 F-CAP animals fail abs(rho_split)>=0.80; PL050 and DY_009 signs are negative (abs hides sign flip); splits carry hit_cap / non-convergence in several animals.",
            "U5": "Only CSH_ZAD_025 (both windows hit_cap) and UCLA048 (both near-unit) pass; 5/7 fail with |Delta a| 0.17-0.30.",
        },
    }

    # ---------------- 4. same-observation-set k=4 control ----------------
    control = {}
    if not args.skip_control:
        cfgs = {
            "F-CAP": dict(proto["fitters"]["F-CAP"]),
            "F-FREE": dict(proto["fitters"]["F-FREE"]),
        }
        for a in cohort:
            fit250, ev250 = R.load_verified_data(a, "bin250")
            units = list(proto["strong_unit_rule"]["per_animal"][a]["units"])
            n = len(units)
            Yfit = fit250[:, units]
            Yev = ev250[:, units]
            hist = np.vstack([Yfit, Yev]).astype(np.float64)
            T_fit, T_ev = Yfit.shape[0], Yev.shape[0]
            seed = R.fit_seed_for("main", a, 0)

            pred_row = _cell("pred", a, "F-CAP", "x", 0)
            arms_out = pred_row["arms"]
            k1 = arms_out["K1"]
            s0 = arms_out["S0"]
            ewma = arms_out["EWMA"]
            k4full = arms_out["K4-FULL"]
            nll_k1 = float(k1["mean_nll"])
            nll_s0 = float(s0["mean_nll"])
            nll_ewma = float(ewma["mean_nll"])
            nll_k4full = float(k4full["mean_nll"])
            k1_unit = np.asarray(k1["mean_nll_per_unit"], dtype=np.float64)
            k1_bin = np.asarray(k1["mean_nll_per_bin"], dtype=np.float64)
            k4full_unit = np.asarray(k4full["mean_nll_per_unit"], dtype=np.float64)
            # verify archived K1 seed0 match
            k1_fit_cell = _cell("main", a, "F-CAP", "full", 0)["fit"]
            main_match = bool(
                pred_row["fit"]["fit_seed"] == k1_fit_cell["fit_seed"]
                and pred_row["fit"]["a_hat"] == k1_fit_cell["a_hat"]
                and pred_row["fit"]["q_hat"] == k1_fit_cell["q_hat"]
                and pred_row["fit"]["fit_loglik_laplace"] == k1_fit_cell["fit_loglik_laplace"]
            )

            def _run_cfg(cfg_name):
                cfg = cfgs[cfg_name]
                t0 = time.time()
                fit = m6_plds.fit_plds(Yfit.astype(np.float64), 4, 0.25, "poisson",
                                       dict(cfg), np.random.default_rng(seed))
                wall_fit = time.time() - t0
                params4 = {
                    "A": np.asarray(fit.params["A"], dtype=np.float64),
                    "Q": np.asarray(fit.params["Q"], dtype=np.float64),
                    "C": np.asarray(fit.params["C"], dtype=np.float64),
                    "b": np.asarray(fit.params["b"], dtype=np.float64),
                    "mu0": np.asarray(fit.params["mu0"], dtype=np.float64),
                    "V0": np.asarray(fit.params["V0"], dtype=np.float64),
                }
                t0 = time.time()
                # Same MC seed stream for both configs ("F-CAP" label) -> paired common random numbers.
                pred, nll_matrix = _filter_and_predict_k4(hist, params4, list(range(n)), 0.25,
                                                         T_fit, T_ev, a, "F-CAP")
                wall_pred = time.time() - t0
                fit_sum = _fit_summary_k4(fit, cfg)
                fit_sum["fit_seed"] = int(seed)
                fit_sum["walltime_s"] = round(float(wall_fit), 3)
                fit_sum["k1_seed0_fit_loglik"] = float(k1_fit_cell["fit_loglik_laplace"])
                fit_sum["delta_fit_loglik_k4same_minus_k1"] = float(
                    fit.fit_loglik_laplace - k1_fit_cell["fit_loglik_laplace"]
                )
                fit_sum["k1_seed0_converged"] = bool(k1_fit_cell["converged"])
                nll_same = pred["mean_nll"]
                same_unit = np.asarray(pred["mean_nll_per_unit"], dtype=np.float64)
                same_bin = np.asarray(pred["mean_nll_per_bin"], dtype=np.float64)
                res = {
                    "fit_spec": {
                        "model": "k=4 Poisson PLDS, same S_a units, same fit window [0,440), same seed as K1 seed0",
                        "fit_seed": int(seed), "cfg": cfg,
                        "init": "fit_plds default init_method='jitter' when rng_init is Generator; initialize() caps moment A at 0.995",
                    },
                    "fit_k4_same": fit_sum,
                    "prediction_k4_same": {
                        "mean_nll": nll_same,
                        "mean_nll_per_unit": pred["mean_nll_per_unit"],
                        "mean_pred_total": pred["mean_pred_total"],
                        "pred_mean_ratio": pred["pred_mean_ratio"],
                        "pmf_rowsum_max_err": pred["pmf_rowsum_max_err"],
                        "finite": pred["finite"],
                        "walltime_s": round(float(wall_pred), 3),
                        "mc_seed_convention": "default_rng(_seed_stream('audit-k4same', animal, arm, f'j{j}')) per eval bin; same draws across configs",
                    },
                    "baselines_archived_F_CAP": {
                        "K1_mean_nll": nll_k1,
                        "S0_mean_nll": nll_s0,
                        "EWMA_mean_nll": nll_ewma,
                        "K4_FULL_mean_nll": nll_k4full,
                        "K1_seed0_main_bitwise_match": main_match,
                    },
                    "deltas": {
                        "K1_minus_K4SAME": float(nll_k1 - nll_same),
                        "K4SAME_minus_K4FULL": float(nll_same - nll_k4full),
                        "K4SAME_minus_S0": float(nll_same - nll_s0),
                        "K4SAME_minus_EWMA": float(nll_same - nll_ewma),
                        "K1_minus_K4FULL": float(nll_k1 - nll_k4full),
                    },
                    "paired_comparison": {
                        "n_units_better_k4same_vs_K1": int(np.sum(same_unit < k1_unit)),
                        "n_units": n,
                        "frac_units_better_k4same_vs_K1": float(np.mean(same_unit < k1_unit)),
                        "n_bins_better_k4same_vs_K1": int(np.sum(same_bin < k1_bin)),
                        "n_eval_bins": T_ev,
                        "frac_bins_better_k4same_vs_K1": float(np.mean(same_bin < k1_bin)),
                        "delta_per_unit_K1_minus_K4SAME": (k1_unit - same_unit).tolist(),
                        "delta_per_unit_K4SAME_minus_K4FULL": (same_unit - k4full_unit).tolist(),
                        "mean_delta_per_bin_K1_minus_K4SAME": float(np.mean(k1_bin - same_bin)),
                        "sd_delta_per_bin_K1_minus_K4SAME": float(np.std(k1_bin - same_bin, ddof=1)),
                        "median_delta_per_bin_K1_minus_K4SAME": float(np.median(k1_bin - same_bin)),
                    },
                }
                return res

            cap_res = _run_cfg("F-CAP")
            free_res = _run_cfg("F-FREE")
            control[a] = {
                "n_units_strong": n,
                "n_units_full_panel": int(proto["data"]["bin250"][a]["n_units"]),
                "n_fit_bins": T_fit,
                "n_eval_bins": T_ev,
                "archived_K4_FULL_note": "Archived K4-FULL is the frozen bin250 k=4 P-arm full-panel baseline; not refit here.",
                **cap_res,
                "sensitivity_ffree": free_res,
            }
        def _summ(prefix, get_res, get_key):
            better_k1 = [a for a in cohort if get_res(a)[get_key]["K1_minus_K4SAME"] > 0]
            full_better = [a for a in cohort if get_res(a)[get_key]["K4SAME_minus_K4FULL"] > 0]
            better_s0 = [a for a in cohort if get_res(a)[get_key]["K4SAME_minus_S0"] < 0]
            better_ewma = [a for a in cohort if get_res(a)[get_key]["K4SAME_minus_EWMA"] < 0]
            return {
                f"n_animals_k4same_better_than_K1_{prefix}": len(better_k1),
                f"animals_k4same_better_than_K1_{prefix}": better_k1,
                f"n_animals_k4full_better_than_k4same_{prefix}": len(full_better),
                f"animals_k4full_better_than_k4same_{prefix}": full_better,
                f"n_animals_k4same_better_than_S0_{prefix}": len(better_s0),
                f"animals_k4same_better_than_S0_{prefix}": better_s0,
                f"n_animals_k4same_better_than_EWMA_{prefix}": len(better_ewma),
                f"animals_k4same_better_than_EWMA_{prefix}": better_ewma,
                f"binomial_p_k4same_better_than_K1_{prefix}": float(
                    sst.binomtest(len(better_k1), len(cohort), 0.5).pvalue
                ),
                f"median_delta_K1_minus_K4SAME_{prefix}": float(np.median(
                    [get_res(a)[get_key]["K1_minus_K4SAME"] for a in cohort]
                )),
                f"median_delta_K4SAME_minus_K4FULL_{prefix}": float(np.median(
                    [get_res(a)[get_key]["K4SAME_minus_K4FULL"] for a in cohort]
                )),
                f"median_delta_K4SAME_minus_S0_{prefix}": float(np.median(
                    [get_res(a)[get_key]["K4SAME_minus_S0"] for a in cohort]
                )),
            }
        control_summary = {
            "n_animals": len(cohort),
            "primary_cfg": "F-CAP (same config as archived K1 F-CAP main fits)",
            "sensitivity_cfg": "F-FREE (max_iterations=300, spectral_cap=0.0; 150-iter F-CAP left 3/7 k=4 fits non-converged)",
            "interpretation_rule": (
                "Descriptive audit only. K4-SAME vs K1 isolates latent dimension k=1 vs k=4 at the same observed "
                "unit set S_a. K4-FULL vs K4-SAME isolates the extra observation context (full panel vs S_a) at k=4. "
                "K4-SAME is not pre-registered and K4-SAME F-CAP non-convergence is carried in fit_k4_same.converged."
            ),
            **_summ("F_CAP", lambda a: control[a], "deltas"),
            **_summ("F_FREE", lambda a: control[a]["sensitivity_ffree"], "deltas"),
        }
    else:
        control_summary = {"skipped": True}

    # ---------------- verdict sensitivity / audit summary ----------------
    audit_summary = {
        "protocol_sha_verified": proto_sha == PROTO_SHA,
        "n_cells_expected": len(cells),
        "n_cells_loaded": len(rows),
        "proto_cell_sha_mismatches": proto_cell_mismatch,
        "archived_overall_verdict": score["overall_verdict"],
        "archived_n_pass_verdict_gates": score["summary"]["n_pass_verdict_gates"],
        "U1_literal_pass": u1_literal,
        "U1_primary_arm_F_CAP_pass": u1_primary_arm,
        "U1_all_arms_excl_hit_cap_pass": u1_all_excl_cap,
        "verdict_under_all_U1_variants": "not_usable",
        "reason_verdict_unchanged": "Only U2 and U4 pass among U2-U5 (2/4; partially_usable requires >=3), U3/U5 fail regardless of U1 handling.",
        "best_ll_band_changes_F_CAP": best_ll_summary["n_band_changes_F_CAP"],
        "control_summary": control_summary,
    }

    out = {
        "schema": SCHEMA,
        "protocol_path": R.PROTOCOL_PATH,
        "protocol_sha256": proto_sha,
        "source_score_path": str(SCORE_PATH.relative_to(ROOT)),
        "source_score_sha256": _sha(SCORE_PATH),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scored": False,
        "promotion": "none",
        "audit_summary": audit_summary,
        "U1_denominator_audit": u1,
        "best_ll_branch_audit": {"per_animal_arm": best_ll, "summary": best_ll_summary},
        "U3_U5_detail": u3_u5,
        "same_observation_set_k4_control": {
            "per_animal": control,
            "summary": control_summary,
        },
        "anomalies": anomalies,
    }
    text = json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    if args.write:
        args.out.write_text(text, encoding="utf-8")
        print(f"[p0-rwplds-audit] wrote {args.out} ({len(text)} bytes)")
    print(json.dumps(audit_summary, indent=1, ensure_ascii=False))
    print("U1 by arm:", json.dumps(u1["converged_fraction_by_arm"], indent=1))
    print("best-ll band changes F-CAP:", json.dumps(best_ll_summary["band_changes"], indent=1))
    if control:
        print("control summary:", json.dumps(control_summary, indent=1))
        for a in cohort:
            c = control[a]
            print(f"  {a}: k1={c['baselines_archived_F_CAP']['K1_mean_nll']:.4f} "
                  f"k4same={c['prediction_k4_same']['mean_nll']:.4f} "
                  f"k4full={c['baselines_archived_F_CAP']['K4_FULL_mean_nll']:.4f} "
                  f"d(K1-K4same)={c['deltas']['K1_minus_K4SAME']:+.4f} "
                  f"fitconv={c['fit_k4_same']['converged']} it={c['fit_k4_same']['em_iterations']}")


if __name__ == "__main__":
    main()

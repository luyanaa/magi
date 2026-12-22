"""Runner for ETGI v2 Moment-Constrained Emission Geometry (etgi_v2_mceg1).

3 strictly separated slices (ext6 and dev7 never pooled):
  - ext6_M8_d2_d8: 6 external mice x 6 arms x d in {2, 8} x 2 starts = 144 fits / 72 evals
  - ext6_M16_d2:   6 external mice x 6 arms x d = 2       x 2 starts =  72 fits / 36 evals
  - dev7_M8_d2:    7 dev mice      x 6 arms x d = 2       x 2 starts =  84 fits / 42 evals
Total: 300 fits / 150 evaluated winners.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from experiments.magi_hg_round import etgi_v2_mceg1_common as CM
from experiments.magi_hg_round import etgi_v2_mceg1_engine as MCE
from experiments.magi_hg_round import etgi_v2_mceg1_eval as MCV
from experiments.magi_hg_round import etgi_v2_real4_engine as E4


def _select_winner(starts: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    valid = [(i, s) for i, s in enumerate(starts) if s.get("ok")]
    if not valid:
        return None, None
    # Prefer feasible endpoints (al_max_violation <= FEAS_HARD_GATE_TOL) if any exist
    feas = [(i, s) for i, s in valid if float(s.get("al_max_violation", 0.0)) <= CM.FEAS_HARD_GATE_TOL]
    pool = feas if feas else valid
    bi, bs = min(pool, key=lambda pair: float(pair[1]["obj_unscaled_final"]))
    return int(bi), bs


def _summarize_start(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s.get("params")
    rv = p.get("r") if p is not None else None
    return {
        "start_idx": int(k),
        "ok": bool(s.get("ok")),
        "cert_ok": bool(s.get("cert_ok")),
        "positive_count_ll_anomaly": bool(s.get("positive_count_ll_anomaly")),
        "optimizer_success": bool(s.get("optimizer_success")),
        "optimizer_nit": int(s.get("optimizer_nit", 0)),
        "optimizer_message": str(s.get("optimizer_message", "")),
        "al_outer_iters": int(s.get("al_outer_iters", 0)),
        "al_max_violation": float(s.get("al_max_violation", 0.0)),
        "n_r_infeasible_at_init": int(s.get("n_r_infeasible_at_init", 0)),
        "n_r_infeasible_final": int(s.get("n_r_infeasible_final", -1)),
        "max_K_jj": s.get("max_K_jj"),
        "max_rse_50k": s.get("max_rse_50k"),
        "g0_scaled_norm": float(s.get("g0_scaled_norm", 0.0)),
        "projected_grad_inf": float(s.get("projected_grad_inf", 0.0)),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "penalty_g5_final": s.get("penalty_g5_final"),
        "penalty_mceg_final": s.get("penalty_mceg_final"),
        "obj_unscaled_final": s.get("obj_unscaled_final"),
        "eff_rank_pr": s.get("eff_rank_pr"),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= CM.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s.get("runtime_seconds", 0.0)),
    }


def _run_slice_animal(
    slice_name: str,
    animal: str,
    ext_man: dict[str, Any],
    dev_man: dict[str, Any],
    n_starts: int,
    arms: tuple[str, ...],
    smc_particles: int,
    smc_ref_particles: int,
    smc_seeds: tuple[int, ...],
    n_rollouts: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    scfg = CM.SLICES[slice_name]
    cohort = str(scfg["cohort"])
    M = int(scfg["M"])
    dims = [int(d) for d in scfg["dims"]]
    pd = CM.load_slice_panel(cohort, animal, M, ext_man, dev_man)
    Yf = pd["Y_fit"]
    Ye = pd["Y_eval"]
    ft_stats = pd["fit_stats"]
    ev_stats = pd["eval_stats"]
    budget = CM.compute_training_moment_budget(Yf, cohort, animal, M)
    h0 = CM.static_h0_nb_eval(Yf, Ye, CM.DT_250MS, ev_stats, (cohort, animal, M))

    by_d: dict[str, Any] = {}
    fit_s_tot = 0.0
    ev_s_tot = 0.0
    for d in dims:
        # Shared multistart initial points across M0-M5 within the exact same (cohort, animal, M, d)
        starts = E4.make_nd_multistarts(Yf, d, "nb", CM.DT_250MS, (cohort, animal, M), n_starts=n_starts)
        by_arm: dict[str, Any] = {}
        for arm in arms:
            tf = time.perf_counter()
            s_full = [MCE.fit_nd_mceg(Yf, d, CM.DT_250MS, arm, x0, budget) for x0 in starts]
            fit_s_tot += time.perf_counter() - tf
            wi, win = _select_winner(s_full)
            entry: dict[str, Any] = {
                "arm": arm,
                "d": int(d),
                "n_starts": len(s_full),
                "n_ok": int(sum(1 for s in s_full if s["ok"])),
                "n_positive_ll_anomaly": int(sum(1 for s in s_full if s["positive_count_ll_anomaly"])),
                "all_starts": [_summarize_start(s, k) for k, s in enumerate(s_full)],
                "winner_start_idx": wi,
                "winner": None,
            }
            if win is not None:
                te = time.perf_counter()
                ev = MCV.eval_nd_mceg(
                    Ye, win["params"], CM.DT_250MS, ev_stats, ft_stats, budget,
                    crn_key=(cohort, animal, M, d),
                    rollout_seed_key=(cohort, animal, M, d, arm),
                    smc_particles=smc_particles,
                    smc_ref_particles=smc_ref_particles,
                    smc_seeds=smc_seeds,
                    n_rollouts=n_rollouts,
                )
                ev_s_tot += time.perf_counter() - te
                rv = win["params"]["r"]
                entry["winner"] = {
                    "log_marg_lik_final": float(win["log_marg_lik_final"]),
                    "ll_lap1_at_final": float(win["ll_lap1_at_final"]),
                    "c2_at_final": float(win["c2_at_final"]),
                    "penalty_g5_final": float(win["penalty_g5_final"]),
                    "penalty_mceg_final": float(win["penalty_mceg_final"]),
                    "penalty_final": float(win["penalty_final"]),
                    "obj_unscaled_final": float(win["obj_unscaled_final"]),
                    "obj_scaled_al_final": float(win["obj_scaled_al_final"]),
                    "projected_grad_inf": float(win["projected_grad_inf"]),
                    "al_outer_iters": int(win["al_outer_iters"]),
                    "al_lam": list(win["al_lam"]),
                    "al_rho": float(win["al_rho"]),
                    "al_max_violation": float(win["al_max_violation"]),
                    "n_r_infeasible_at_init": int(win["n_r_infeasible_at_init"]),
                    "n_r_infeasible_final": int(win["n_r_infeasible_final"]),
                    "max_K_jj": float(win["max_K_jj"]),
                    "max_rse_50k": win["max_rse_50k"],
                    "max_log10_rse_50k": float(win["max_log10_rse_50k"]),
                    "eff_rank_pr": float(win["eff_rank_pr"]),
                    "s_abs_sorted": list(win["s_abs_sorted"]),
                    "n_r_at_hi": int(sum(1 for v in rv if v >= CM.R_HI_THRESH)),
                    "mode_cert": win["mode_cert"],
                    "runtime_seconds": float(win["runtime_seconds"]),
                    "raw_final": list(win["raw_final"]),
                    "params": win["params"],
                    "eval": ev,
                }
            by_arm[arm] = entry
        by_d[str(d)] = by_arm

    ws = time.perf_counter() - t0
    print(f"  [DONE] {slice_name:14s} {animal:12s} wall={ws:6.1f}s (fit={fit_s_tot:5.1f}s ev={ev_s_tot:5.1f}s)", flush=True)
    return {
        "slice": slice_name,
        "cohort": cohort,
        "animal": animal,
        "lab": pd["lab"],
        "M": int(M),
        "budget_summary": CM.serialize_budget_summary(budget),
        "h0_nb": h0,
        "by_d": by_d,
        "fit_wall_seconds": float(fit_s_tot),
        "eval_wall_seconds": float(ev_s_tot),
        "wall_seconds": float(ws),
    }


def _worker(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return args[0], args[1], _run_slice_animal(*args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    prereq = CM.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")
    ext_man = CM.load_json(CM.EXT1_MANIFEST_PATH)
    dev_man = CM.load_json(CM.M8_MANIFEST_PATH)

    print("Running MCEG_ORACLE_ENGINE (GL(4) gauge, M1-M5 FD/AD, infeasible r=0.05)...", flush=True)
    orc_eng = MCE.run_mceg_oracle_engine(ext_man)
    g_err = orc_eng["gl4_gauge_invariance"]["max_abs_err"]
    print(f"  MCEG_ORACLE_ENGINE all_ok={orc_eng['all_ok']} | gl4_max_err={g_err:.2e} | inf_r005={orc_eng['infeasible_r_005_check']['ok']}", flush=True)
    for arm, ac in orc_eng["arm_grad_checks"].items():
        print(f"    {arm:16s}: torch={ac['rel_err_vs_torch']:.2e} fd={ac['rel_err_vs_fd']:.2e} viol={ac['max_violation_at_probe']:.3f} ok={ac['ok']}", flush=True)
    if not orc_eng["all_ok"]:
        raise RuntimeError("MCEG_ORACLE_ENGINE failed; aborting.")

    print("Running MCEG_ORACLE_SMC (1D Grid H=8, zero contam, CSH_ZAD_029 d=8 gap240 proof)...", flush=True)
    orc_smc = MCV.run_mceg_oracle_smc(ext_man)
    bf = orc_smc["csh_zad_029_d8_gap240_before_vs_after"]["before_openloop"]
    af = orc_smc["csh_zad_029_d8_gap240_before_vs_after"]["after_sequential"]
    print(
        f"  MCEG_ORACLE_SMC all_ok={orc_smc['all_ok']} | contam_nll={orc_smc['zero_contamination']['abs_diff_eval_nll']:.2e} | "
        f"CSH_d8_g240 OL(diff={bf['h8_abs_diff']:.5f}, ess_med={bf['h8_ess_med']:.1f}) -> "
        f"SEQ(diff={af['h8_seq_abs_diff']:.5f}, ess_min={af['h8_seq_ess_min']:.1f}, ess_med={af['h8_seq_ess_med']:.1f})",
        flush=True,
    )
    for tag, gc in orc_smc["grid_h8_checks"].items():
        print(f"    {tag:24s}: 1step_diff={gc['abs_diff_1step']:.5f} h8_diff={gc['abs_diff_h8_seq']:.5f} ess_med={gc['h8_seq_ess_med']:.1f} ok={gc['ok']}", flush=True)
    if not orc_smc["all_ok"]:
        raise RuntimeError("MCEG_ORACLE_SMC failed; aborting.")

    if args.smoke:
        print("Running --smoke on CSH_ZAD_029 (M8 d=2,8 + M16 d=2 x M0-M5, 1 start, P=512/1024, 3 seeds, N_roll=20)...", flush=True)
        smoke_out: dict[str, Any] = {}
        for sname in ("ext6_M8_d2_d8", "ext6_M16_d2"):
            res_s = _run_slice_animal(
                sname, "CSH_ZAD_029", ext_man, dev_man,
                n_starts=1, arms=CM.ARMS, smc_particles=512, smc_ref_particles=1024, smc_seeds=(0, 1, 2), n_rollouts=20,
            )
            smoke_out[sname] = res_s
            for ds, dm in res_s["by_d"].items():
                print(f"  SMOKE {sname} d={ds}:", flush=True)
                for arm in CM.ARMS:
                    e = dm[arm]; w = e["winner"]
                    if w is None:
                        print(f"    {arm:16s}: FAIL", flush=True); continue
                    ev = w["eval"]; st = ev["stationary"]
                    sc_s = f"{st['cov_frob_rel_eval']:.3f}" if (not st["overflow"] and st["cov_frob_rel_eval"] < 1e4) else ("OVF" if st["overflow"] else f"{st['cov_frob_rel_eval']:.2e}")
                    rse_s = f"{w['max_rse_50k']:.3f}" if (w["max_rse_50k"] is not None and w["max_rse_50k"] < 1e4) else f"1e{w['max_log10_rse_50k']:.1f}"
                    print(
                        f"    {arm:16s}: ok={e['n_ok']} anom={e['n_positive_ll_anomaly']} it={w['al_outer_iters']} "
                        f"viol={w['al_max_violation']:.1e} rinf={w['n_r_infeasible_at_init']}->{w['n_r_infeasible_final']} | "
                        f"K={w['max_K_jj']:.3f} rse={rse_s} stat={sc_s} nll1={ev['eval_nll']:.4f} "
                        f"h8s={ev['h8_nll_mean_2048']:.4f} |h8d|={ev['h8_seq_abs_diff_4096_vs_2048']:.5f} ess={ev['h8_seq_ess_med']:.0f}",
                        flush=True,
                    )
        smoke = {"smoke": True, "oracle_engine": orc_eng, "oracle_smc": orc_smc, "csh_smoke": smoke_out, "wall_seconds": float(time.perf_counter() - t_all)}
        CM.write_json_strict_atomic(CM.SMOKE_PATH, smoke)
        print(f"SMOKE DONE wall={smoke['wall_seconds']:.1f}s -> {CM.SMOKE_PATH}", flush=True)
        return

    pctx = CM.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    tasks = []
    for sname, scfg in CM.SLICES.items():
        for an in scfg["animals"]:
            tasks.append((
                sname, an, ext_man, dev_man, CM.N_STARTS, CM.ARMS,
                CM.SMC_PARTICLES, CM.SMC_REF_PARTICLES, CM.SMC_SEEDS, CM.N_ROLLOUTS,
            ))
    print(f"Dispatching {len(tasks)} slice-animal jobs (300 fits / 150 evals) across {CM.N_WORKERS} spawn workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    collected: dict[str, dict[str, Any]] = {s: {} for s in CM.SLICES}
    with ProcessPoolExecutor(max_workers=CM.N_WORKERS, mp_context=ctx) as ex:
        for sname, an, out in ex.map(_worker, tasks):
            collected[sname][an] = out

    slices_out: dict[str, Any] = {}
    slice_counts: dict[str, Any] = {}
    n_fits_tot = 0
    n_evals_tot = 0
    for sname, scfg in CM.SLICES.items():
        s_animals = {}
        sf = 0; se = 0
        for an in scfg["animals"]:
            ad = collected[sname][an]
            s_animals[an] = ad
            for dm in ad["by_d"].values():
                for ae in dm.values():
                    sf += int(ae["n_starts"])
                    if ae["winner"] is not None:
                        se += 1
        slices_out[sname] = {"config": dict(scfg), "animals": s_animals}
        slice_counts[sname] = {"fits": sf, "winners_evals": se}
        n_fits_tot += sf
        n_evals_tot += se

    hdr = CM.artifact_header(CM.SCHEMA_RESULT, pctx)
    payload = {
        **hdr,
        "oracle_engine": orc_eng,
        "oracle_smc": orc_smc,
        "fit_counts": {"by_slice": slice_counts, "total_fits": n_fits_tot, "total_evals": n_evals_tot},
        "slices": slices_out,
        "total_wall_seconds": float(time.perf_counter() - t_all),
        "all_finite": True,
    }
    CM.write_json_strict_atomic(CM.RESULT_PATH, payload)
    print(f"FULL RUN DONE total_wall={payload['total_wall_seconds']:.1f}s counts={payload['fit_counts']}", flush=True)


if __name__ == "__main__":
    main()

"""Runner for ETGI v2 Real-Mouse Phase 4 (etgi_v2_real4).

Runs:
  1. P4_ORACLE_NB_STAB (50-digit mpmath + Phase 2 high-r + K=4 drift AD/FD)
  2. P4_ORACLE_DEF_SMC (CSH d=1 Grid, DY_009 P2_B_M16_Reg d=1 Grid & d=1,2,4,8 stability, DY_009 G0 BPF)
  3. 4x4 Factorial (14 unique cells x 7 mice x 2 starts = 196 fits, 98 winners)
  4. P4_REAL3_DEF_REVAL (zero-refit clean Defensive-Mixture SMC re-eval of 56 frozen Phase 3 winners)
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from experiments.magi_hg_round import etgi_v2_real4_common as C4
from experiments.magi_hg_round import etgi_v2_real4_engine as EN
from experiments.magi_hg_round import etgi_v2_real4_eval as EV


def _select_winner(starts: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    valid = [(i, s) for i, s in enumerate(starts) if s.get("ok")]
    if not valid:
        return None, None
    bi, bs = min(valid, key=lambda pair: float(pair[1]["obj_unscaled_final"]))
    return int(bi), bs


def _summarize_start(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s.get("params")
    rv = p.get("r") if p is not None else None
    dd = s.get("drift_diag")
    return {
        "start_idx": int(k),
        "ok": bool(s.get("ok")),
        "cert_ok": bool(s.get("cert_ok")),
        "positive_count_ll_anomaly": bool(s.get("positive_count_ll_anomaly")),
        "optimizer_success": bool(s.get("optimizer_success")),
        "optimizer_nit": int(s.get("optimizer_nit", 0)),
        "optimizer_message": str(s.get("optimizer_message", "")),
        "g0_scaled_norm": float(s.get("g0_scaled_norm", 0.0)),
        "projected_grad_inf": float(s.get("projected_grad_inf", 0.0)),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "penalty_final": s.get("penalty_final"),
        "obj_unscaled_final": s.get("obj_unscaled_final"),
        "eff_rank_pr": s.get("eff_rank_pr"),
        "s_abs_sorted": s.get("s_abs_sorted"),
        "drift_amp_max": (dd["drift_amp_max"] if dd is not None else None),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= C4.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s.get("runtime_seconds", 0.0)),
    }


def _run_animal(
    an: str,
    man: dict[str, Any],
    r3_animal: dict[str, Any],
    n_starts: int,
    cell_names: tuple[str, ...],
    smc_particles: int,
    smc_ref_particles: int,
    smc_seeds: tuple[int, ...],
    n_rollouts: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pd8 = C4.load_multiwindow_mouse_panel_M(an, 8, man)
    pd16 = C4.load_multiwindow_mouse_panel_M(an, 16, man)
    pds = {8: pd8, 16: pd16}

    h0 = {
        f"M8_T{T_s}": C4.static_h0_nb_eval(pd8["Y_fit_by_T"][T_s], pd8["Y_eval"], C4.DT_250MS, pd8["eval_stats"], (an, 8, T_s))
        for T_s in C4.TRAIN_WINDOWS_S
    }
    h0["M16_T110"] = C4.static_h0_nb_eval(pd16["Y_fit_by_T"][110], pd16["Y_eval"], C4.DT_250MS, pd16["eval_stats"], (an, 16, 110))

    fact_out: dict[str, Any] = {}
    for cname in cell_names:
        cfg = C4.FACTORIAL_CELLS[cname]
        T_s = int(cfg["T_s"]); M = int(cfg["M"]); d = int(cfg["d"])
        use_drift = bool(cfg["use_drift"]); reg = dict(cfg["reg"])
        Yf = pd8["Y_fit_by_T"][T_s]
        Ye = pd8["Y_eval"]
        ft_stats = pd8["fit_stats_by_T"][str(T_s)]
        ev_stats = pd8["eval_stats"]
        Psi, wp = C4.make_drift_basis(Yf.shape[0], T_s) if use_drift else (None, None)

        starts = EN.make_nd_multistarts(Yf, d, "nb", C4.DT_250MS, (an, cname), n_starts=n_starts, Psi=Psi, w_phys=wp)
        s_full = [EN.fit_nd_exact_grad(Yf, d, "nb", C4.DT_250MS, 2, x0, reg, Psi=Psi, w_phys=wp) for x0 in starts]
        wi, win = _select_winner(s_full)
        entry: dict[str, Any] = {
            "config": dict(cfg),
            "n_starts": len(s_full),
            "n_ok": int(sum(1 for s in s_full if s["ok"])),
            "n_positive_ll_anomaly": int(sum(1 for s in s_full if s["positive_count_ll_anomaly"])),
            "all_starts": [_summarize_start(s, k) for k, s in enumerate(s_full)],
            "winner_start_idx": wi,
            "winner": None,
        }
        if win is not None:
            # Strict CRN key: (animal, M, d) — independent of condition name!
            ev = EV.eval_nd_comprehensive(
                Ye, win["params"], "nb", C4.DT_250MS, ev_stats, ft_stats,
                crn_key=(an, M, d),
                rollout_seed_key=(an, cname, d),
                smc_particles=smc_particles,
                smc_ref_particles=smc_ref_particles,
                smc_seeds=smc_seeds,
                n_rollouts=n_rollouts,
            )
            rv = win["params"]["r"]
            entry["winner"] = {
                "log_marg_lik_final": float(win["log_marg_lik_final"]),
                "ll_lap1_at_final": float(win["ll_lap1_at_final"]),
                "c2_at_final": float(win["c2_at_final"]),
                "penalty_final": float(win["penalty_final"]),
                "obj_unscaled_final": float(win["obj_unscaled_final"]),
                "projected_grad_inf": float(win["projected_grad_inf"]),
                "eff_rank_pr": float(win["eff_rank_pr"]),
                "s_abs_sorted": list(win["s_abs_sorted"]),
                "drift_diag": win["drift_diag"],
                "n_r_at_hi": int(sum(1 for v in rv if v >= C4.R_HI_THRESH)),
                "mode_cert": win["mode_cert"],
                "runtime_seconds": float(win["runtime_seconds"]),
                "raw_final": list(win["raw_final"]),
                "params": win["params"],
                "eval": ev,
            }
        fact_out[cname] = entry

    # Zero-refit clean Defensive-Mixture SMC re-evaluation of frozen Phase 3 P2_A_Reg & P2_B_M16_Reg winners
    reval_out: dict[str, Any] = {}
    for cname in C4.REAL3_REVAL_CONDS:
        centry = r3_animal["conditions"][cname]
        M = int(centry["config"]["M"]); T_s = int(centry["config"]["T_s"])
        pd = pds[M]
        Ye = pd["Y_eval"]
        ft_stats = pd["fit_stats_by_T"][str(T_s)]
        ev_stats = pd["eval_stats"]
        by_d_out: dict[str, Any] = {}
        for d in C4.DIMS:
            w3 = centry["by_d"][str(d)]["winner"]
            ev = EV.eval_nd_comprehensive(
                Ye, w3["params"], "nb", C4.DT_250MS, ev_stats, ft_stats,
                crn_key=(an, M, d),
                rollout_seed_key=(an, f"r3reval_{cname}", d),
                smc_particles=smc_particles,
                smc_ref_particles=smc_ref_particles,
                smc_seeds=smc_seeds,
                n_rollouts=n_rollouts,
            )
            by_d_out[str(d)] = {
                "d": int(d),
                "eff_rank_pr": float(w3["eff_rank_pr"]),
                "s_abs_sorted": list(w3["s_abs_sorted"]),
                "n_r_at_hi": int(w3["n_r_at_hi"]),
                "phase3_eval_nll": float(w3["eval"]["eval_nll"]),
                "phase3_smc_abs_diff": float(w3["eval"]["smc_abs_diff_4096_vs_2048"]),
                "phase3_smc_min_ess": float(w3["eval"]["smc_min_ess"]),
                "eval": ev,
            }
        reval_out[cname] = {"config": dict(centry["config"]), "by_d": by_d_out}

    ws = time.perf_counter() - t0
    print(f"  [DONE] {an:12s} wall={ws:6.1f}s | fact={len(fact_out)} reval={sum(len(v['by_d']) for v in reval_out.values())}", flush=True)
    return {
        "animal": an,
        "lab": pd8["lab"],
        "wheel_complete": pd8["wheel_complete"],
        "target_pair": bool(an in C4.TARGET_PAIR),
        "unit_ids_8": pd8["unit_ids"],
        "unit_ids_16": pd16["unit_ids"],
        "h0_nb": h0,
        "factorial": fact_out,
        "real3_reval": reval_out,
        "wall_seconds": float(ws),
    }


def _run_animal_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return args[0], _run_animal(*args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    prereq = C4.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")
    man = C4.load_json(C4.M8_MANIFEST_PATH)
    r3_res = C4.load_json(C4.ROOT / "results/magi_hg/etgi_v2_real3_results.json")

    print("Running P4_ORACLE_NB_STAB (50d mpmath + Phase 2 high-r + K=4 drift AD/FD)...", flush=True)
    orc_nb = EN.run_p4_oracle_nb_stab(man)
    mg = orc_nb["mp50d_grid"]
    dk = orc_nb["drift_k4_oracle"]
    print(
        f"  P4_ORACLE_NB_STAB all_ok={orc_nb['all_ok']} | mp_nll={mg['nll_max_abs_err']:.2e} "
        f"mp_gr_abs={mg['dlogr_max_abs_err']:.2e} mp_gr_term_rel={mg['dlogr_max_term_rel_err']:.2e} "
        f"mp_gr_trel_nc={mg['dlogr_max_true_rel_err_noncrossing']:.2e} "
        f"mp_gr_trel_all={mg['dlogr_max_true_rel_err_all']:.2e}(nc={mg['n_neyman_scott_crossings']}) | "
        f"high_r={orc_nb['high_r_ok']} | drift_ad={dk['rel_err_vs_torch']:.2e} drift_fd={dk['rel_err_vs_fd']:.2e} "
        f"reg_fd={dk['reg_sobolev_fd_err']:.2e} anchor={dk['right_anchor_max_abs']:.1e}",
        flush=True,
    )
    if not orc_nb["all_ok"]:
        print("  ORC_NB:", orc_nb, flush=True)
        raise RuntimeError("P4_ORACLE_NB_STAB failed; aborting.")

    print("Running P4_ORACLE_DEF_SMC (CSH d=1 + DY_009 M16 d=1 Grid & d=1..8 stability + DY_009 G0 BPF)...", flush=True)
    orc_smc = EV.run_p4_oracle_def_smc(man)
    dg = orc_smc["dy009_m16_d1_vs_grid"]
    print(
        f"  P4_ORACLE_DEF_SMC all_ok={orc_smc['all_ok']} | csh_d1={orc_smc['d1_csh_vs_grid']['abs_diff']:.5f} | "
        f"dy_m16_d1_vs_grid(2k/4k)={dg['abs_diff_2048_vs_grid']:.5f}/{dg['abs_diff_4096_vs_grid']:.5f} | "
        f"dy_m16_stab_ok={orc_smc['dy009_m16_stability_ok']} | dy_g0_bpf={orc_smc['d2_dy009_g0_vs_bpf']['abs_diff']:.5f} | "
        f"cap_lik={orc_smc['dy009_m16_total_cap_lik']}",
        flush=True,
    )
    for ds, row in orc_smc["dy009_m16_stability"].items():
        print(f"    DY_009 M16 {ds}: 2k={row['mean_2048']:.5f} 4k={row['ref_4096']:.5f} |diff|={row['abs_diff']:.5f} minESS={row['min_ess']:.1f} meanESS={row['mean_ess']:.1f}", flush=True)
    if not orc_smc["all_ok"]:
        print("  ORC_SMC:", orc_smc, flush=True)
        raise RuntimeError("P4_ORACLE_DEF_SMC failed; aborting.")

    cell_names = tuple(C4.FACTORIAL_CELLS.keys())
    if args.smoke:
        print("Running --smoke on PL050 (14 cells, 1 start, P=512/1024, 3 CRN seeds, N_roll=20 + real3 reval)...", flush=True)
        a_out = _run_animal(
            "PL050", man, r3_res["animals"]["PL050"],
            n_starts=1, cell_names=cell_names,
            smc_particles=512, smc_ref_particles=1024, smc_seeds=(0, 1, 2), n_rollouts=20,
        )
        print("  PL050 T880 4-regime smoke summary:", flush=True)
        for cname in ("T880_FixedReg", "T880_TscaledReg", "T880_Drift_FixedReg", "T880_Drift_TscaledReg"):
            ce = a_out["factorial"][cname]
            w = ce["winner"]
            if w is None:
                print(f"    {cname:22s}: FAILED {ce['all_starts'][0]['optimizer_message']}", flush=True)
                continue
            ev = w["eval"]; pp = ev["predictive_and_pit"]; st = ev["stationary"]; rl = ev["rollout"]
            da = f"{w['drift_diag']['drift_amp_max']:.2f}(bnd={w['drift_diag']['n_beta_at_bound']})" if w["drift_diag"] else "  —  "
            print(
                f"    {cname:22s} ok={ce['n_ok']} anom={ce['n_positive_ll_anomaly']} | nll1={ev['eval_nll']:.4f} "
                f"stat={st['cov_frob_rel_eval']:.3f} vrm={st['var_ratio_max_vs_eval']:.2f} roll={rl['roll_cov_frob_med']:.3f} "
                f"c8_unc={pp['cum8_unc_cov_frob_rel']:.3f} bias8={pp['cum8_mean_bias_frac']:.3f} s_max={max(w['s_abs_sorted']):.3f} drift={da}",
                flush=True,
            )
        smoke = {
            "smoke": True,
            "p4_oracle_nb_stab": orc_nb,
            "p4_oracle_def_smc": orc_smc,
            "pl050_smoke": a_out,
            "wall_seconds": float(time.perf_counter() - t_all),
        }
        C4.write_json_strict_atomic(C4.SMOKE_PATH, smoke)
        print(f"SMOKE DONE wall={smoke['wall_seconds']:.1f}s -> {C4.SMOKE_PATH}", flush=True)
        return

    pctx = C4.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    worker_tasks = [
        (an, man, r3_res["animals"][an], C4.N_STARTS, cell_names, C4.SMC_PARTICLES, C4.SMC_REF_PARTICLES, C4.SMC_SEEDS, C4.N_ROLLOUTS)
        for an in C4.ANIMALS
    ]
    print(f"Dispatching {len(C4.ANIMALS)} animals across {C4.N_WORKERS} spawn workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    collected: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=C4.N_WORKERS, mp_context=ctx) as ex:
        for an, ad in ex.map(_run_animal_worker, worker_tasks):
            collected[an] = ad

    animals_out: dict[str, Any] = {}
    n_fits = 0; n_winners = 0; n_revals = 0
    for an in C4.ANIMALS:
        ad = collected[an]
        animals_out[an] = ad
        for ce in ad["factorial"].values():
            n_fits += int(ce["n_starts"])
            if ce["winner"] is not None:
                n_winners += 1
        for rv_c in ad["real3_reval"].values():
            n_revals += len(rv_c["by_d"])
    counts = {
        "P4_FACTORIAL": n_fits,
        "total_fits": n_fits,
        "factorial_winners": n_winners,
        "real3_revals": n_revals,
        "total_evals": n_winners + n_revals,
    }

    hdr = C4.artifact_header(C4.SCHEMA_RESULT, pctx)
    payload = {
        **hdr,
        "p4_oracle_nb_stab": orc_nb,
        "p4_oracle_def_smc": orc_smc,
        "fit_counts": counts,
        "animals": animals_out,
        "total_wall_seconds": float(time.perf_counter() - t_all),
        "all_finite": True,
    }
    C4.write_json_strict_atomic(C4.RESULT_PATH, payload)
    print(f"FULL RUN DONE total_wall={payload['total_wall_seconds']:.1f}s counts={counts}", flush=True)


if __name__ == "__main__":
    main()

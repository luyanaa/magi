"""Runner for ETGI v2 Real-Mouse Phase 3 (P3_ORACLE + P2 dual dim scaling d in {0,1,2,4,8})."""
from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from experiments.magi_hg_round import etgi_v2_real3_common as RC
from experiments.magi_hg_round import etgi_v2_real3_engine as EN
from experiments.magi_hg_round import etgi_v2_real3_eval as EV


def _select_winner(starts: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    valid = [(i, s) for i, s in enumerate(starts) if s.get("ok")]
    if not valid:
        return None, None
    bi, bs = min(valid, key=lambda pair: float(pair[1]["obj_unscaled_final"]))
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
        "g0_scaled_norm": float(s.get("g0_scaled_norm", 0.0)),
        "projected_grad_inf": float(s.get("projected_grad_inf", 0.0)),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "penalty_final": s.get("penalty_final"),
        "obj_unscaled_final": s.get("obj_unscaled_final"),
        "eff_rank_pr": s.get("eff_rank_pr"),
        "s_abs_sorted": s.get("s_abs_sorted"),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= RC.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s.get("runtime_seconds", 0.0)),
    }


def _run_animal(
    an: str,
    man: dict[str, Any],
    dims: tuple[int, ...],
    n_starts: int,
    cond_names: tuple[str, ...],
    smc_particles: int,
    smc_ref_particles: int,
    n_rollouts: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pd8 = RC.load_multiwindow_mouse_panel_M(an, 8, man)
    pd16 = RC.load_multiwindow_mouse_panel_M(an, 16, man)
    pds = {8: pd8, 16: pd16}

    h0 = {
        "M8_T110": RC.static_h0_nb_eval(pd8["Y_fit_by_T"][110], pd8["Y_eval"], RC.DT_250MS, pd8["eval_stats"], (an, 8, 110)),
        "M16_T110": RC.static_h0_nb_eval(pd16["Y_fit_by_T"][110], pd16["Y_eval"], RC.DT_250MS, pd16["eval_stats"], (an, 16, 110)),
        "M8_T880": RC.static_h0_nb_eval(pd8["Y_fit_by_T"][880], pd8["Y_eval"], RC.DT_250MS, pd8["eval_stats"], (an, 8, 880)),
    }

    conds_out: dict[str, Any] = {}
    for cname in cond_names:
        cfg = RC.P2_CONDITIONS[cname]
        M = int(cfg["M"]); T_s = int(cfg["T_s"]); reg = dict(cfg["reg"])
        pd = pds[M]
        Yf = pd["Y_fit_by_T"][T_s]
        Ye = pd["Y_eval"]
        ft_stats = pd["fit_stats_by_T"][str(T_s)]
        ev_stats = pd["eval_stats"]
        by_d: dict[str, Any] = {}
        for d in dims:
            starts = EN.make_nd_multistarts(Yf, d, "nb", RC.DT_250MS, (an, cname), n_starts=n_starts)
            s_full = [EN.fit_nd_exact_grad(Yf, d, "nb", RC.DT_250MS, 2, x0, reg) for x0 in starts]
            wi, win = _select_winner(s_full)
            entry: dict[str, Any] = {
                "d": int(d),
                "n_starts": len(s_full),
                "n_ok": int(sum(1 for s in s_full if s["ok"])),
                "n_positive_ll_anomaly": int(sum(1 for s in s_full if s["positive_count_ll_anomaly"])),
                "all_starts": [_summarize_start(s, k) for k, s in enumerate(s_full)],
                "winner_start_idx": wi,
                "winner": None,
            }
            if win is not None:
                ev = EV.eval_nd_comprehensive(
                    Ye, win["params"], "nb", RC.DT_250MS, ev_stats, ft_stats,
                    (an, cname, d),
                    smc_particles=smc_particles,
                    smc_ref_particles=smc_ref_particles,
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
                    "n_r_at_hi": int(sum(1 for v in rv if v >= RC.R_HI_THRESH)),
                    "mode_cert": win["mode_cert"],
                    "runtime_seconds": float(win["runtime_seconds"]),
                    "raw_final": list(win["raw_final"]),
                    "params": win["params"],
                    "eval": ev,
                }
            by_d[str(d)] = entry
        conds_out[cname] = {"config": dict(cfg), "by_d": by_d}

    ws = time.perf_counter() - t0
    print(f"  [DONE] {an:12s} wall={ws:6.1f}s | conds={list(conds_out.keys())}", flush=True)
    return {
        "animal": an,
        "lab": pd8["lab"],
        "wheel_complete": pd8["wheel_complete"],
        "target_pair": bool(an in RC.TARGET_PAIR),
        "unit_ids_8": pd8["unit_ids"],
        "unit_ids_16": pd16["unit_ids"],
        "h0_nb": h0,
        "conditions": conds_out,
        "wall_seconds": float(ws),
    }


def _run_animal_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    an, man, dims, n_starts, cond_names, smc_particles, smc_ref_particles, n_rollouts = args
    return an, _run_animal(an, man, dims, n_starts, cond_names, smc_particles, smc_ref_particles, n_rollouts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    prereq = RC.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")
    man = RC.load_json(RC.M8_MANIFEST_PATH)

    print("Running P3_ORACLE (high-r + d=1,2,4,8 grad + SMC)...", flush=True)
    orc_grad = EN.run_p3_oracle(man)
    print(
        f"  P3_ORACLE_GRAD all_ok={orc_grad['all_ok']} high_r={orc_grad['high_r_ok']} "
        f"nd={orc_grad['nd_ok']} reg={orc_grad['reg_ok']} degen={orc_grad['degen_ok']} "
        f"lyap_max={orc_grad['lyap_max_err']:.2e}",
        flush=True,
    )
    if not orc_grad["all_ok"]:
        print("  HIGH_R:", orc_grad["high_r_checks"], flush=True)
        print("  ND:", orc_grad["nd_checks"], flush=True)
        raise RuntimeError("P3_ORACLE_GRAD failed; aborting before full run.")

    orc_smc = EV.run_p3_oracle_smc(man)
    print(
        f"  P3_ORACLE_SMC all_ok={orc_smc['all_ok']} d1_diff={orc_smc['d1_vs_grid']['abs_diff']:.5f} "
        f"d2_diff={orc_smc['d2_vs_bpf']['abs_diff']:.5f}",
        flush=True,
    )
    if not orc_smc["all_ok"]:
        print("  SMC:", orc_smc, flush=True)
        raise RuntimeError("P3_ORACLE_SMC failed; aborting before full run.")

    print("Running P3_RUNTIME_BENCH...", flush=True)
    rt_bench = EN.run_p3_runtime_bench()
    for row in rt_bench["by_T"]:
        print(f"  bench_T: d={row['d']} T={row['T']:4d} M={row['M']} p={row['n_params']:3d} ms={row['structured_ms']:.3f}", flush=True)

    if args.smoke:
        print("Running --smoke on CSH_ZAD_025 (1 start, d=1,2,4,8, P=512, N_roll=20)...", flush=True)
        a_out = _run_animal(
            "CSH_ZAD_025", man, RC.DIMS, 1, tuple(RC.P2_CONDITIONS.keys()),
            smc_particles=512, smc_ref_particles=1024, n_rollouts=20,
        )
        smoke = {
            "smoke": True,
            "p3_oracle_grad": orc_grad,
            "p3_oracle_smc": orc_smc,
            "p3_runtime_bench": rt_bench,
            "animal_smoke": a_out,
            "wall_seconds": float(time.perf_counter() - t_all),
        }
        RC.write_json_strict_atomic(RC.SMOKE_PATH, smoke)
        print(f"SMOKE DONE wall={smoke['wall_seconds']:.1f}s -> {RC.SMOKE_PATH}", flush=True)
        return

    pctx = RC.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    animals_out: dict[str, Any] = {}
    counts = {"P2_A": 0, "P2_B": 0, "P2_C": 0}
    n_winners = 0
    cond_names = tuple(RC.P2_CONDITIONS.keys())
    worker_tasks = [
        (an, man, RC.DIMS, RC.N_STARTS, cond_names, RC.SMC_PARTICLES, RC.SMC_REF_PARTICLES, RC.N_ROLLOUTS)
        for an in RC.ANIMALS
    ]
    print(f"Dispatching {len(RC.ANIMALS)} animals across {RC.N_WORKERS} spawn workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    collected: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=RC.N_WORKERS, mp_context=ctx) as ex:
        for an, ad in ex.map(_run_animal_worker, worker_tasks):
            collected[an] = ad
    for an in RC.ANIMALS:
        ad = collected[an]
        animals_out[an] = ad
        for cname, centry in ad["conditions"].items():
            grp = str(centry["config"]["group"])
            for de in centry["by_d"].values():
                counts[grp] += int(de["n_starts"])
                if de["winner"] is not None:
                    n_winners += 1
    counts["total"] = sum(counts.values())
    counts["winners"] = n_winners

    hdr = RC.artifact_header(RC.SCHEMA_RESULT, pctx)
    payload = {
        **hdr,
        "p3_oracle_grad": orc_grad,
        "p3_oracle_smc": orc_smc,
        "p3_runtime_bench": rt_bench,
        "fit_counts": counts,
        "animals": animals_out,
        "total_wall_seconds": float(time.perf_counter() - t_all),
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.RESULT_PATH, payload)
    print(f"FULL RUN DONE total_wall={payload['total_wall_seconds']:.1f}s counts={counts}", flush=True)


if __name__ == "__main__":
    main()

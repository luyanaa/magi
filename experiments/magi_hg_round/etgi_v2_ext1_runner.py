"""Runner for ETGI v2 External Mouse Confirmation (etgi_v2_ext1) on 6 unseen IBL mice.

Reuses frozen Phase 4 engine (etgi_v2_real4_engine) and 2-component Defensive Mixture SMC
evaluator (etgi_v2_real4_eval) with ZERO hyperparameter re-tuning.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_ext1_common as CE
from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real4_engine as E4
from experiments.magi_hg_round import etgi_v2_real4_eval as EV4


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
        "n_r_at_hi": (int(sum(1 for v in rv if v >= CE.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s.get("runtime_seconds", 0.0)),
    }


def run_ext1_oracle(man: dict[str, Any]) -> dict[str, Any]:
    pd8 = CE.load_ext_mouse_panel_M("ZM_2240", 8, man)
    Ys = pd8["Y_fit_T110"][:16]
    ad_checks = {}
    ad_ok = True
    for d in CE.DIMS:
        rng = np.random.default_rng(CE.ext1_seed("orc_ad", d))
        M_o = Ys.shape[1]
        u = rng.uniform(-0.6, 0.6, size=d)
        n_k = d * (d - 1) // 2
        kv = rng.uniform(-0.4, 0.4, size=n_k)
        C = rng.standard_normal((M_o, d)) * (0.3 / math.sqrt(d))
        b = rng.uniform(-0.3, 0.4, size=M_o)
        lr = np.array([math.log(v) for v in np.geomspace(0.5, 1.0e5, M_o)])
        parts = [u]
        if n_k > 0:
            parts.append(kv)
        parts.extend([C.reshape(-1), b, lr])
        raw = np.concatenate(parts)
        mod = E4.ModelNDLap2Grad(Ys, d, "nb", CE.DT_250MS)
        ev = mod.eval_obj_grad(raw, order=2, reg_cfg=None)
        gt = E4.torch_dense_lap2_grad_nd(Ys, d, raw, "nb", CE.DT_250MS, ev["z_mode"], order=2)
        err = E4._rel_err(ev["grad_raw"], gt)
        ok_i = bool(err <= CE.ORACLE_TORCH_REL_TOL)
        ad_ok = ad_ok and ok_i
        ad_checks[f"d{d}"] = {"rel_err_vs_torch": err, "ok": ok_i}

    # Defensive Mixture SMC vs exact 1D Grid on ZM_2240 Phase 1 slice (T=180)
    Ye_s = pd8["Y_eval_gap60"][:180]
    p1 = {
        "A": np.array([[0.85]]), "Q": np.array([[1.0 - 0.85 ** 2]]),
        "C": np.array([[0.5], [-0.4], [0.3], [0.2], [-0.5], [0.35], [-0.25], [0.4]]),
        "b": np.log(np.maximum(Ye_s.mean(axis=0) / CE.DT_250MS, 0.2)) - 0.1,
        "r": np.full(8, 2.5),
    }
    nll_grid = float(RM1.eval_1d_grid_ll_only(
        Ye_s, {"A": 0.85, "C": p1["C"][:, 0], "b": p1["b"], "r": p1["r"]}, "nb", CE.DT_250MS
    )["nll_per_cell"])
    s_def = EV4._smc_def_pass(Ye_s, p1, "nb", CE.DT_250MS, ("orc_zm_d1", 8, 1), 0, 2048, detailed=False)
    smc_diff = abs(float(s_def["eval_nll"]) - nll_grid)
    smc_ok = bool(smc_diff <= CE.ORACLE_SMC_REF_TOL and int(s_def["n_cap_hit_lik"]) == 0)

    return {
        "all_ok": bool(ad_ok and smc_ok),
        "ad_ok": ad_ok,
        "ad_checks": ad_checks,
        "d1_zm2240_vs_grid": {
            "smc_def": float(s_def["eval_nll"]),
            "grid": nll_grid,
            "abs_diff": smc_diff,
            "min_ess": float(s_def["min_ess"]),
            "n_cap_lik": int(s_def["n_cap_hit_lik"]),
            "ok": smc_ok,
        },
    }


def _run_animal(
    an: str,
    man: dict[str, Any],
    n_starts: int,
    cond_names: tuple[str, ...],
    smc_particles: int,
    smc_ref_particles: int,
    smc_seeds: tuple[int, ...],
    n_rollouts: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pd8 = CE.load_ext_mouse_panel_M(an, 8, man)
    pd16 = CE.load_ext_mouse_panel_M(an, 16, man)
    pds = {8: pd8, 16: pd16}

    h0 = {
        "M8_Gap60": CE.static_h0_nb_eval(pd8["Y_fit_T110"], pd8["Y_eval_gap60"], CE.DT_250MS, pd8["eval_gap60_stats"], (an, 8, "gap60")),
        "M16_Gap60": CE.static_h0_nb_eval(pd16["Y_fit_T110"], pd16["Y_eval_gap60"], CE.DT_250MS, pd16["eval_gap60_stats"], (an, 16, "gap60")),
        "M8_Gap240": CE.static_h0_nb_eval(pd8["Y_fit_T110"], pd8["Y_eval_gap240"], CE.DT_250MS, pd8["eval_gap240_stats"], (an, 8, "gap240")),
    }

    conds_out: dict[str, Any] = {}
    gap240_out: dict[str, Any] = {}
    for cname in cond_names:
        cfg = CE.EXT_CONDITIONS[cname]
        M = int(cfg["M"]); reg = dict(cfg["reg"])
        pd = pds[M]
        Yf = pd["Y_fit_T110"]
        Ye60 = pd["Y_eval_gap60"]
        ft_stats = pd["fit_stats"]
        ev60_stats = pd["eval_gap60_stats"]
        by_d: dict[str, Any] = {}
        for d in CE.DIMS:
            starts = E4.make_nd_multistarts(Yf, d, "nb", CE.DT_250MS, (an, cname), n_starts=n_starts)
            s_full = [E4.fit_nd_exact_grad(Yf, d, "nb", CE.DT_250MS, 2, x0, reg) for x0 in starts]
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
                # Strict CRN key independent of condition name: (animal, M, d, "gap60")
                ev60 = EV4.eval_nd_comprehensive(
                    Ye60, win["params"], "nb", CE.DT_250MS, ev60_stats, ft_stats,
                    crn_key=(an, M, d, "gap60"),
                    rollout_seed_key=(an, cname, d, "gap60"),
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
                    "n_r_at_hi": int(sum(1 for v in rv if v >= CE.R_HI_THRESH)),
                    "mode_cert": win["mode_cert"],
                    "runtime_seconds": float(win["runtime_seconds"]),
                    "raw_final": list(win["raw_final"]),
                    "params": win["params"],
                    "eval": ev60,
                }
                if cname == "Ext_A_Reg":
                    ev240 = EV4.eval_nd_comprehensive(
                        pd8["Y_eval_gap240"], win["params"], "nb", CE.DT_250MS,
                        pd8["eval_gap240_stats"], ft_stats,
                        crn_key=(an, 8, d, "gap240"),
                        rollout_seed_key=(an, "Ext_A_Reg", d, "gap240"),
                        smc_particles=smc_particles,
                        smc_ref_particles=smc_ref_particles,
                        smc_seeds=smc_seeds,
                        n_rollouts=n_rollouts,
                    )
                    gap240_out[str(d)] = {
                        "d": int(d),
                        "eff_rank_pr": float(win["eff_rank_pr"]),
                        "s_abs_sorted": list(win["s_abs_sorted"]),
                        "n_r_at_hi": int(sum(1 for v in rv if v >= CE.R_HI_THRESH)),
                        "eval": ev240,
                    }
            by_d[str(d)] = entry
        conds_out[cname] = {"config": dict(cfg), "by_d": by_d}

    ws = time.perf_counter() - t0
    print(f"  [DONE] {an:12s} wall={ws:6.1f}s | conds={list(conds_out.keys())} gap240={len(gap240_out)}", flush=True)
    return {
        "animal": an,
        "lab": pd8["lab"],
        "cluster_ids_8": pd8["cluster_ids"],
        "cluster_ids_16": pd16["cluster_ids"],
        "regions_8": pd8["regions"],
        "regions_16": pd16["regions"],
        "h0_nb": h0,
        "conditions": conds_out,
        "ext_a_reg_gap240": gap240_out,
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
    prereq = CE.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")
    man = CE.load_json(CE.EXT1_MANIFEST_PATH)

    print("Running EXT1_ORACLE (ZM_2240 d=1,2,4,8 AD + Defensive-SMC vs 1D Grid)...", flush=True)
    orc = run_ext1_oracle(man)
    ad_str = {k: f"{v['rel_err_vs_torch']:.2e}" for k, v in orc["ad_checks"].items()}
    print(
        f"  EXT1_ORACLE all_ok={orc['all_ok']} | ad_ok={orc['ad_ok']} ad={ad_str} | "
        f"d1_vs_grid={orc['d1_zm2240_vs_grid']['abs_diff']:.5f} cap={orc['d1_zm2240_vs_grid']['n_cap_lik']}",
        flush=True,
    )
    if not orc["all_ok"]:
        raise RuntimeError("EXT1_ORACLE failed; aborting.")

    cond_names = tuple(CE.EXT_CONDITIONS.keys())
    if args.smoke:
        print("Running --smoke on ZM_2240 (1 start, d=1,2,4,8, P=512/1024, 3 CRN seeds, N_roll=20 + Gap240)...", flush=True)
        a_out = _run_animal(
            "ZM_2240", man, n_starts=1, cond_names=cond_names,
            smc_particles=512, smc_ref_particles=1024, smc_seeds=(0, 1, 2), n_rollouts=20,
        )
        for cname in cond_names:
            print(f"  ZM_2240 {cname}:", flush=True)
            for ds, de in a_out["conditions"][cname]["by_d"].items():
                w = de["winner"]
                ev = w["eval"]
                print(
                    f"    d={ds} ok={de['n_ok']} anom={de['n_positive_ll_anomaly']} | nll1={ev['eval_nll']:.4f} "
                    f"stat={ev['stationary']['cov_frob_rel_eval']:.3f} roll={ev['rollout']['roll_cov_frob_med']:.3f} "
                    f"rhi={w['n_r_at_hi']} |4k-2k|={ev['smc_abs_diff_4096_vs_2048']:.5f}",
                    flush=True,
                )
        smoke = {"smoke": True, "ext1_oracle": orc, "zm2240_smoke": a_out, "wall_seconds": float(time.perf_counter() - t_all)}
        CE.write_json_strict_atomic(CE.SMOKE_PATH, smoke)
        print(f"SMOKE DONE wall={smoke['wall_seconds']:.1f}s -> {CE.SMOKE_PATH}", flush=True)
        return

    pctx = CE.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    worker_tasks = [
        (an, man, CE.N_STARTS, cond_names, CE.SMC_PARTICLES, CE.SMC_REF_PARTICLES, CE.SMC_SEEDS, CE.N_ROLLOUTS)
        for an in CE.EXT_ANIMALS
    ]
    print(f"Dispatching {len(CE.EXT_ANIMALS)} external mice across {CE.N_WORKERS} spawn workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    collected: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=CE.N_WORKERS, mp_context=ctx) as ex:
        for an, ad in ex.map(_run_animal_worker, worker_tasks):
            collected[an] = ad

    animals_out: dict[str, Any] = {}
    n_fits = 0; n_winners = 0; n_gap240 = 0
    for an in CE.EXT_ANIMALS:
        ad = collected[an]
        animals_out[an] = ad
        for ce in ad["conditions"].values():
            for de in ce["by_d"].values():
                n_fits += int(de["n_starts"])
                if de["winner"] is not None:
                    n_winners += 1
        n_gap240 += len(ad["ext_a_reg_gap240"])
    counts = {
        "total_fits": n_fits,
        "winners": n_winners,
        "gap240_evals": n_gap240,
        "total_evals": n_winners + n_gap240,
    }

    hdr = CE.artifact_header(CE.SCHEMA_RESULT, pctx)
    payload = {
        **hdr,
        "ext1_oracle": orc,
        "fit_counts": counts,
        "animals": animals_out,
        "total_wall_seconds": float(time.perf_counter() - t_all),
        "all_finite": True,
    }
    CE.write_json_strict_atomic(CE.RESULT_PATH, payload)
    print(f"FULL RUN DONE total_wall={payload['total_wall_seconds']:.1f}s counts={counts}", flush=True)


if __name__ == "__main__":
    main()

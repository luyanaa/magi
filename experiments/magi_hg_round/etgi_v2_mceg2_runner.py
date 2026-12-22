"""Runner for ETGI v2 MCEG2 Stage 1A (clean complexity scaling, M16->T8, C4 synthetic recovery)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_mceg1_engine as MCE1
from experiments.magi_hg_round import etgi_v2_mceg2_common as CM2
from experiments.magi_hg_round import etgi_v2_mceg2_engine as MCE2
from experiments.magi_hg_round import etgi_v2_mceg2_eval as MCV2
from experiments.magi_hg_round import etgi_v2_real4_engine as E4


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _select_winner(starts: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    valid = [(i, s) for i, s in enumerate(starts) if s.get("ok")]
    if not valid:
        return None, None
    feas = [(i, s) for i, s in valid if float(s.get("al_max_violation", 0.0)) <= CM2.FEAS_HARD_GATE_TOL]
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
        "al_outer_iters": int(s.get("al_outer_iters", 0)),
        "al_max_violation": float(s.get("al_max_violation", 0.0)),
        "n_r_infeasible_at_init": int(s.get("n_r_infeasible_at_init", 0)),
        "n_r_infeasible_final": int(s.get("n_r_infeasible_final", -1)),
        "max_K_jj": s.get("max_K_jj"),
        "max_rse_50k": s.get("max_rse_50k"),
        "obj_unscaled_final": s.get("obj_unscaled_final"),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "eff_rank_pr": s.get("eff_rank_pr"),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= CM2.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s.get("runtime_seconds", 0.0)),
    }


def _pack_winner(win: dict[str, Any], ev: dict[str, Any]) -> dict[str, Any]:
    rv = win["params"]["r"]
    return {
        "log_marg_lik_final": float(win["log_marg_lik_final"]),
        "penalty_g5_final": float(win["penalty_g5_final"]),
        "penalty_mceg_final": float(win["penalty_mceg_final"]),
        "obj_unscaled_final": float(win["obj_unscaled_final"]),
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
        "n_r_at_hi": int(sum(1 for v in rv if v >= CM2.R_HI_THRESH)),
        "mode_cert": win["mode_cert"],
        "runtime_seconds": float(win["runtime_seconds"]),
        "raw_final": list(win["raw_final"]),
        "params": win["params"],
        "eval": ev,
    }


def _run_c1_animal(
    cohort: str,
    animal: str,
    ext_man: dict[str, Any],
    dev_man: dict[str, Any],
    dims: tuple[int, ...] = CM2.DIMS,
    arms: tuple[str, ...] = CM2.ARMS,
    n_starts: int = CM2.N_STARTS,
    smc_particles: int = CM2.SMC_PARTICLES,
    smc_ref_particles: int = CM2.SMC_REF_PARTICLES,
    smc_seeds: tuple[int, ...] = CM2.SMC_SEEDS,
    n_rollouts: int = CM2.N_ROLLOUTS,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    if ckpt_path is not None and ckpt_path.is_file():
        return CM2.load_json(ckpt_path)
    t0 = time.perf_counter()
    pd = CM2.load_slice_panel_mceg2(cohort, animal, 8, ext_man, dev_man)
    Yf, Ye = pd["Y_fit"], pd["Y_eval"]
    ft_s, ev_s = pd["fit_stats"], pd["eval_stats"]
    budget = CM2.compute_training_moment_budget(Yf, cohort, animal, 8)
    d0 = MCV2.eval_static_d0_nb_mceg2(Yf, Ye, CM2.DT_250MS, ev_s, ft_s, (cohort, animal, 8))

    by_d: dict[str, Any] = {}
    fit_s = 0.0
    ev_s_t = 0.0
    for d in dims:
        starts = E4.make_nd_multistarts(Yf, int(d), "nb", CM2.DT_250MS, (cohort, animal, 8), n_starts=n_starts)
        by_arm: dict[str, Any] = {}
        for arm in arms:
            tf = time.perf_counter()
            s_full = [MCE1.fit_nd_mceg(Yf, int(d), CM2.DT_250MS, arm, x0, budget) for x0 in starts]
            fit_s += time.perf_counter() - tf
            wi, win = _select_winner(s_full)
            ent: dict[str, Any] = {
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
                ev = MCV2.eval_nd_mceg2(
                    Ye, win["params"], CM2.DT_250MS, ev_s, ft_s, budget,
                    crn_key=(cohort, animal, 8, int(d)),
                    rollout_seed_key=(cohort, animal, 8, int(d), arm),
                    smc_particles=smc_particles,
                    smc_ref_particles=smc_ref_particles,
                    smc_seeds=smc_seeds,
                    n_rollouts=n_rollouts,
                )
                ev_s_t += time.perf_counter() - te
                ent["winner"] = _pack_winner(win, ev)
            by_arm[arm] = ent
        by_d[str(int(d))] = by_arm

    out = {
        "cohort": cohort,
        "animal": animal,
        "lab": pd["lab"],
        "M": 8,
        "budget_summary": CM2.serialize_budget_summary(budget),
        "d0_nb": d0,
        "by_d": by_d,
        "fit_wall_seconds": float(fit_s),
        "eval_wall_seconds": float(ev_s_t),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if ckpt_path is not None:
        CM2.write_json_strict_atomic(ckpt_path, out)
    print(f"  [C1 DONE] {cohort}/{animal:12s} wall={out['wall_seconds']:6.1f}s (fit={fit_s:5.1f}s ev={ev_s_t:5.1f}s)", flush=True)
    return out


def _run_c3_animal(
    cohort: str,
    animal: str,
    ext_man: dict[str, Any],
    dev_man: dict[str, Any],
    dims: tuple[int, ...] = CM2.DIMS,
    arms: tuple[str, ...] = CM2.C3_ARMS,
    n_starts: int = CM2.N_STARTS,
    smc_particles: int = CM2.SMC_PARTICLES,
    smc_ref_particles: int = CM2.SMC_REF_PARTICLES,
    smc_seeds: tuple[int, ...] = CM2.SMC_SEEDS,
    n_rollouts: int = CM2.N_ROLLOUTS,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    if ckpt_path is not None and ckpt_path.is_file():
        return CM2.load_json(ckpt_path)
    t0 = time.perf_counter()
    pd16 = CM2.load_slice_panel_mceg2(cohort, animal, 16, ext_man, dev_man)
    pd8 = CM2.load_slice_panel_mceg2(cohort, animal, 8, ext_man, dev_man)
    Yf16, Ye16 = pd16["Y_fit"], pd16["Y_eval"]
    budget16 = CM2.compute_training_moment_budget(Yf16, cohort, animal, 16)
    budget8 = CM2.compute_training_moment_budget(pd8["Y_fit"], cohort, animal, 8)

    by_d: dict[str, Any] = {}
    fit_s = 0.0
    ev_s_t = 0.0
    for d in dims:
        starts = E4.make_nd_multistarts(Yf16, int(d), "nb", CM2.DT_250MS, (cohort, animal, 16), n_starts=n_starts)
        by_arm: dict[str, Any] = {}
        for arm in arms:
            tf = time.perf_counter()
            s_full = [MCE1.fit_nd_mceg(Yf16, int(d), CM2.DT_250MS, arm, x0, budget16) for x0 in starts]
            fit_s += time.perf_counter() - tf
            wi, win = _select_winner(s_full)
            ent: dict[str, Any] = {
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
                ev = MCV2.eval_m16_common_t8(
                    Ye16, win["params"], CM2.DT_250MS,
                    pd16["eval_stats"], pd16["fit_stats"],
                    pd8["eval_stats"], pd8["fit_stats"],
                    budget16, budget8,
                    cohort, animal, int(d), arm,
                    smc_particles=smc_particles,
                    smc_ref_particles=smc_ref_particles,
                    smc_seeds=smc_seeds,
                    n_rollouts=n_rollouts,
                )
                ev_s_t += time.perf_counter() - te
                ent["winner"] = _pack_winner(win, ev)
            by_arm[arm] = ent
        by_d[str(int(d))] = by_arm

    out = {
        "cohort": cohort,
        "animal": animal,
        "lab": pd16["lab"],
        "M": 16,
        "budget_summary": CM2.serialize_budget_summary(budget16),
        "by_d": by_d,
        "fit_wall_seconds": float(fit_s),
        "eval_wall_seconds": float(ev_s_t),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if ckpt_path is not None:
        CM2.write_json_strict_atomic(ckpt_path, out)
    print(f"  [C3 DONE] {cohort}/{animal:12s} wall={out['wall_seconds']:6.1f}s (fit={fit_s:5.1f}s ev={ev_s_t:5.1f}s)", flush=True)
    return out


def _run_c4_case(
    regime: str,
    d: int,
    T: int,
    arms: tuple[str, ...] = CM2.ARMS,
    n_starts: int = CM2.C4_N_STARTS,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    if ckpt_path is not None and ckpt_path.is_file():
        return CM2.load_json(ckpt_path)
    t0 = time.perf_counter()
    syn = MCE2.generate_synthetic_c4(regime, int(d), int(T))
    Y = syn["Y"]
    budget = CM2.compute_training_moment_budget(Y, "c4_synth", f"{regime}_d{d}_T{T}", CM2.C4_M)
    starts = MCE2.make_c4_four_starts(Y, syn["raw_true"], int(d), CM2.DT_250MS, (regime, int(d), int(T)))[:n_starts]

    by_arm: dict[str, Any] = {}
    for arm in arms:
        s_full = [MCE1.fit_nd_mceg(Y, int(d), CM2.DT_250MS, arm, x0, budget) for x0 in starts]
        rec = MCE2.eval_c4_recovery(s_full, syn, CM2.DT_250MS)
        wi = rec.get("winner_start_idx")
        win = s_full[wi] if wi is not None else None
        by_arm[arm] = {
            "arm": arm,
            "n_starts": len(s_full),
            "n_ok": int(sum(1 for s in s_full if s["ok"])),
            "n_positive_ll_anomaly": int(sum(1 for s in s_full if s["positive_count_ll_anomaly"])),
            "all_starts": [_summarize_start(s, k) for k, s in enumerate(s_full)],
            "recovery": rec,
            "winner_raw_final": (list(win["raw_final"]) if win is not None else None),
            "winner_al_lam": (list(win["al_lam"]) if win is not None else None),
            "winner_al_rho": (float(win["al_rho"]) if win is not None else None),
            "winner_mode_cert": (win["mode_cert"] if win is not None else None),
        }

    out = {
        "regime": regime,
        "d": int(d),
        "T": int(T),
        "M": CM2.C4_M,
        "max_K_jj_true": float(np.max(np.diag(syn["truth_params"]["K_mat"]))),
        "by_arm": by_arm,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if ckpt_path is not None:
        CM2.write_json_strict_atomic(ckpt_path, out)
    print(f"  [C4 DONE] {regime:17s} d={d} T={T:4d} wall={out['wall_seconds']:6.1f}s", flush=True)
    return out


def _c1_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    _worker_init()
    return str(args[1]), _run_c1_animal(*args)


def _c3_worker(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any]]:
    _worker_init()
    return str(args[0]), str(args[1]), _run_c3_animal(*args)


def _c4_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    _worker_init()
    key = f"{args[0]}__d{args[1]}__T{args[2]}"
    return key, _run_c4_case(*args)


def _run_oracles() -> tuple[dict[str, Any], dict[str, Any]]:
    ext_man = CM2.load_json(CM2.EXT1_MANIFEST_PATH)
    print("Running MCEG2_ORACLE_ENGINE (MCEG1 + lag-0/1/2/4/8 & GH61 vs 200k MC + C4 pack)...", flush=True)
    oe = MCE2.run_mceg2_oracle_engine(ext_man)
    print(
        f"  oracle_engine all_ok={oe['all_ok']} | lag_mc_max={oe['closed_form_lag_mc_200k']['max_rel_frob_err']:.4f} "
        f"| gh61_tail_max={oe['gh61_marginal_tail_mc_200k']['max_abs_err']:.5f} "
        f"| c4_pack={oe['c4_pack_roundtrip']['max_abs_err']:.2e}",
        flush=True,
    )
    print("Running MCEG2_ORACLE_SMC (MCEG1 + M16_obs16->T8 exact 1D Grid & zero contam)...", flush=True)
    osmc = MCV2.run_mceg2_oracle_smc(ext_man)
    t8o = osmc["m16_to_t8_grid_oracle"]
    print(
        f"  oracle_smc all_ok={osmc['all_ok']} | t8_1step_diff={t8o['abs_diff_t8_1step']:.5f} "
        f"| t8_h8_diff={t8o['abs_diff_t8_h8_seq']:.5f} | contam={t8o['contam_m16_nll']:.2e}",
        flush=True,
    )
    return oe, osmc


def run_smoke() -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    oe, osmc = _run_oracles()
    if not (oe["all_ok"] and osmc["all_ok"]):
        return 1
    ext_man = CM2.load_json(CM2.EXT1_MANIFEST_PATH)
    dev_man = CM2.load_json(CM2.M8_MANIFEST_PATH)

    print("[smoke] C1+C2 on CSH_ZAD_029 M=8 d in (1,2,8) x 5 arms, 1 start, P=512/1024, 3 seeds, N_roll=20...", flush=True)
    s_c1 = _run_c1_animal(
        "ext6", "CSH_ZAD_029", ext_man, dev_man,
        dims=(1, 2, 8), arms=CM2.ARMS, n_starts=1,
        smc_particles=512, smc_ref_particles=1024, smc_seeds=(0, 1, 2), n_rollouts=20,
    )
    print("[smoke] C3 on CSH_ZAD_029 M=16 d=2 x (M0_G5, M5_MultiObj)...", flush=True)
    s_c3 = _run_c3_animal(
        "ext6", "CSH_ZAD_029", ext_man, dev_man,
        dims=(2,), arms=CM2.C3_ARMS, n_starts=1,
        smc_particles=512, smc_ref_particles=1024, smc_seeds=(0, 1, 2), n_rollouts=20,
    )
    print("[smoke] C4 on interior_feasible & boundary_bursty d=2 T=440 x 5 arms x 2 starts...", flush=True)
    s_c4 = [
        _run_c4_case(reg, 2, 440, arms=CM2.ARMS, n_starts=2)
        for reg in CM2.C4_REGIMES
    ]
    for r in s_c4:
        m5 = r["by_arm"]["M5_MultiObj"]["recovery"]
        m0 = r["by_arm"]["M0_G5"]["recovery"]
        print(
            f"  C4 {r['regime']:17s}: M0 K_rel={m0['K_mat_frob_rel']:.3f} lag={m0['stat_lag1248_rel_vs_truth']:.3f} "
            f"| M5 K_rel={m5['K_mat_frob_rel']:.3f} lag={m5['stat_lag1248_rel_vs_truth']:.3f} viol={m5['al_max_violation']:.1e}",
            flush=True,
        )
    print(
        f"[smoke] PASS total={time.perf_counter() - t0:.1f}s "
        f"(c1_csh={s_c1['wall_seconds']:.1f}s c3_csh_d2={s_c3['wall_seconds']:.1f}s)",
        flush=True,
    )
    return 0


def run_part(part: str) -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    pctx = CM2.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")
    ext_man = CM2.load_json(CM2.EXT1_MANIFEST_PATH)
    dev_man = CM2.load_json(CM2.M8_MANIFEST_PATH)
    ckpt_dir = CM2.SCRATCH_PARTS_DIR / part
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")

    payload: dict[str, Any]
    if part in ("c1_ext6", "c1_dev7"):
        cohort = "ext6" if part == "c1_ext6" else "dev7"
        animals = CM2.EXT_ANIMALS if cohort == "ext6" else CM2.DEV_ANIMALS
        tasks = [
            (cohort, an, ext_man, dev_man, CM2.DIMS, CM2.ARMS, CM2.N_STARTS,
             CM2.SMC_PARTICLES, CM2.SMC_REF_PARTICLES, CM2.SMC_SEEDS, CM2.N_ROLLOUTS,
             ckpt_dir / f"{an}.json")
            for an in animals
        ]
        print(f"[part:{part}] running {len(tasks)} animals on {CM2.N_WORKERS} spawn workers...", flush=True)
        res_map: dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=CM2.N_WORKERS, mp_context=ctx, initializer=_worker_init) as ex:
            for an, out in ex.map(_c1_worker, tasks):
                res_map[an] = out
        payload = {"part": part, "protocol_sha256": pctx["protocol_sha256"], "cohort": cohort, "animals": res_map}
    elif part == "c3_m16":
        tasks = []
        for cohort, animals in (("ext6", CM2.EXT_ANIMALS), ("dev7", CM2.DEV_ANIMALS)):
            for an in animals:
                tasks.append((
                    cohort, an, ext_man, dev_man, CM2.DIMS, CM2.C3_ARMS, CM2.N_STARTS,
                    CM2.SMC_PARTICLES, CM2.SMC_REF_PARTICLES, CM2.SMC_SEEDS, CM2.N_ROLLOUTS,
                    ckpt_dir / f"{cohort}__{an}.json",
                ))
        print(f"[part:c3_m16] running {len(tasks)} animals on {CM2.N_WORKERS} spawn workers...", flush=True)
        res_c3: dict[str, dict[str, Any]] = {"ext6": {}, "dev7": {}}
        with ProcessPoolExecutor(max_workers=CM2.N_WORKERS, mp_context=ctx, initializer=_worker_init) as ex:
            for coh, an, out in ex.map(_c3_worker, tasks):
                res_c3[coh][an] = out
        payload = {"part": part, "protocol_sha256": pctx["protocol_sha256"], "cohorts": res_c3}
    elif part == "c4_synth":
        tasks = []
        for reg in CM2.C4_REGIMES:
            for d in CM2.C4_DIMS:
                for T in CM2.C4_T_GRID:
                    tasks.append((reg, int(d), int(T), CM2.ARMS, CM2.C4_N_STARTS, ckpt_dir / f"{reg}__d{d}__T{T}.json"))
        print(f"[part:c4_synth] running {len(tasks)} cases on {CM2.N_WORKERS} spawn workers...", flush=True)
        res_c4: dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=CM2.N_WORKERS, mp_context=ctx, initializer=_worker_init) as ex:
            for key, out in ex.map(_c4_worker, tasks):
                res_c4[key] = out
        payload = {"part": part, "protocol_sha256": pctx["protocol_sha256"], "cases": res_c4}
    else:
        raise ValueError(f"Unknown part: {part}")

    payload["wall_seconds"] = float(time.perf_counter() - t0)
    out_path = CM2.SCRATCH_PARTS_DIR / f"{part}.json"
    CM2.write_json_strict_atomic(out_path, payload)
    print(f"[part:{part}] DONE wall={payload['wall_seconds']:.1f}s -> {out_path}", flush=True)
    return 0


def run_assemble() -> int:
    torch.set_num_threads(1)
    pctx = CM2.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")
    oe, osmc = _run_oracles()
    if not (oe["all_ok"] and osmc["all_ok"]):
        raise RuntimeError("Oracles failed during assemble")

    parts = {}
    for pname in ("c1_ext6", "c1_dev7", "c3_m16", "c4_synth"):
        pp = CM2.SCRATCH_PARTS_DIR / f"{pname}.json"
        if not pp.is_file():
            raise FileNotFoundError(f"Missing part JSON: {pp}")
        pd = CM2.load_json(pp)
        if pd.get("protocol_sha256") != pctx["protocol_sha256"]:
            raise ValueError(f"Part {pname} protocol_sha256 mismatch")
        parts[pname] = pd

    hdr = CM2.artifact_header(CM2.SCHEMA_RESULT, proto_ctx=pctx)
    total_wall = sum(float(parts[p]["wall_seconds"]) for p in parts)
    results = {
        **hdr,
        "oracle_engine": oe,
        "oracle_smc": osmc,
        "c1_ext6": parts["c1_ext6"]["animals"],
        "c1_dev7": parts["c1_dev7"]["animals"],
        "c3_m16_ext6": parts["c3_m16"]["cohorts"]["ext6"],
        "c3_m16_dev7": parts["c3_m16"]["cohorts"]["dev7"],
        "c4_synth": parts["c4_synth"]["cases"],
        "part_wall_seconds": {p: float(parts[p]["wall_seconds"]) for p in parts},
        "total_wall_seconds": float(total_wall),
        "all_finite": bool(CM2.all_finite_obj(parts)),
    }
    CM2.write_json_strict_atomic(CM2.RESULT_PATH, results)
    print(f"[assemble] wrote {CM2.RESULT_PATH} sha256={CM2.sha_file(CM2.RESULT_PATH)} total_part_wall={total_wall:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--oracle", action="store_true")
    grp.add_argument("--smoke", action="store_true")
    grp.add_argument("--part", choices=("c1_ext6", "c1_dev7", "c3_m16", "c4_synth"))
    grp.add_argument("--assemble", action="store_true")
    args = ap.parse_args()

    if args.oracle:
        torch.set_num_threads(1)
        oe, osmc = _run_oracles()
        return 0 if (oe["all_ok"] and osmc["all_ok"]) else 1
    if args.smoke:
        return run_smoke()
    if args.part:
        return run_part(args.part)
    return run_assemble()


if __name__ == "__main__":
    raise SystemExit(main())

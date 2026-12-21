"""Runner for ETGI v2 Real-Mouse Phase 2 (P0 Laplace-2 grad engine + P1 G0-G5 attribution)."""
from __future__ import annotations

import argparse
import time
from typing import Any

from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as RC
from experiments.magi_hg_round import etgi_v2_real2_eval as RE
from experiments.magi_hg_round import etgi_v2_real2_lap2_grad as LG


def _select_winner(starts: list[dict[str, Any]], use_unscaled_obj: bool = False) -> tuple[int | None, dict[str, Any] | None]:
    valid = [(i, s) for i, s in enumerate(starts) if s.get("ok")]
    if not valid:
        return None, None
    if use_unscaled_obj:
        bi, bs = min(valid, key=lambda pair: float(pair[1]["obj_unscaled_final"]))
    else:
        bi, bs = max(valid, key=lambda pair: float(pair[1]["log_marg_lik_final"]))
    return int(bi), bs


def _summarize_2d(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s["params"]
    rv = p.get("r")
    return {
        "start_idx": int(k),
        "ok": bool(s["ok"]),
        "cert_ok": bool(s["cert_ok"]),
        "positive_count_ll_anomaly": bool(s["positive_count_ll_anomaly"]),
        "optimizer_success": bool(s["optimizer_success"]),
        "optimizer_nit": int(s["optimizer_nit"]),
        "optimizer_message": str(s["optimizer_message"]),
        "g0_scaled_norm": float(s["g0_scaled_norm"]),
        "projected_grad_inf": float(s["projected_grad_inf"]),
        "log_marg_lik_final": float(s["log_marg_lik_final"]),
        "penalty_final": float(s["penalty_final"]),
        "obj_unscaled_final": float(s["obj_unscaled_final"]),
        "s1": float(p["s1"]), "s2": float(p["s2"]), "phi": float(p["phi"]),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= RC.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s["runtime_seconds"]),
    }


def _summarize_1d(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s["params"]
    rv = p.get("r")
    return {
        "start_idx": int(k),
        "ok": bool(s["ok"]),
        "cert_ok": bool(s["cert_ok"]),
        "positive_count_ll_anomaly": bool(s["positive_count_ll_anomaly"]),
        "optimizer_success": bool(s["optimizer_success"]),
        "optimizer_nit": int(s["optimizer_nit"]),
        "projected_grad_inf": float(s["projected_grad_inf"]),
        "log_marg_lik_final": float(s["log_marg_lik_final"]),
        "c2_at_final": float(s["c2_at_final"]),
        "A": float(p["A"]),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= RC.R_HI_THRESH)) if rv is not None else None),
        "r": ([float(v) for v in rv] if rv is not None else None),
        "runtime_seconds": float(s["runtime_seconds"]),
    }


def run_p0_poisson_fix(panels: dict[str, dict[str, Any]], animals: tuple[str, ...], n_starts: int) -> dict[str, Any]:
    out = {}
    n_total = n_ok = n_nit1 = n_anom = 0
    for an in animals:
        pd = panels[an]
        Yf = pd["Y_fit_by_T"][110]
        starts = RM1.make_2d_multistarts(Yf, "poisson", RC.DT_250MS, (an, "poisson"), n_starts=n_starts)
        ad: dict[str, Any] = {}
        for order in (1, 2):
            key = f"lap{order}_2d"
            s_full = [LG.fit_2d_exact_grad(Yf, "poisson", RC.DT_250MS, order, x0, None) for x0 in starts]
            wi, win = _select_winner(s_full, use_unscaled_obj=False)
            for s in s_full:
                n_total += 1
                if s["ok"] and s["cert_ok"]: n_ok += 1
                if int(s["optimizer_nit"]) <= 1: n_nit1 += 1
                if s["positive_count_ll_anomaly"]: n_anom += 1
            ad[key] = {
                "all_starts": [_summarize_2d(s, k) for k, s in enumerate(s_full)],
                "winner_start_idx": wi,
                "winner_ll": (float(win["log_marg_lik_final"]) if win else None),
                "winner_nit": (int(win["optimizer_nit"]) if win else None),
                "winner_s12p": ([win["params"]["s1"], win["params"]["s2"], win["params"]["phi"]] if win else None),
            }
        out[an] = ad
    return {
        "n_total": n_total, "n_ok": n_ok, "n_nit_le_1": n_nit1, "n_positive_ll_anomaly": n_anom,
        "all_ok": bool(n_ok == n_total and n_nit1 == 0 and n_anom == 0),
        "animals": out,
    }


def run_p0_1d_plateau(panels: dict[str, dict[str, Any]], animals: tuple[str, ...], n_starts: int) -> dict[str, Any]:
    out = {}
    n_total = n_ok = n_anom = 0
    r1_res = RC.load_json(RC.ROOT / "results/magi_hg/etgi_v2_real1_results.json")
    for an in animals:
        pd = panels[an]
        Yf = pd["Y_fit_by_T"][110]
        starts = RM1.make_1d_multistarts(Yf, "nb", RC.DT_250MS, (an, "pop_250ms_M8", "nb"), n_starts=n_starts)
        r_grid = r1_res["animals"][an]["R1_A"]["pop_250ms_M8"]["nb"]["grid"]["winner"]["params"]["r"]
        ad: dict[str, Any] = {}
        for order in (1, 2):
            key = f"lap{order}_1d"
            s_full = [LG.fit_1d_exact_grad(Yf, "nb", RC.DT_250MS, order, x0) for x0 in starts]
            wi, win = _select_winner(s_full, use_unscaled_obj=False)
            for s in s_full:
                n_total += 1
                if s["ok"] and s["cert_ok"]: n_ok += 1
                if s["positive_count_ll_anomaly"]: n_anom += 1
            n_hi = int(sum(1 for v in win["params"]["r"] if v >= RC.R_HI_THRESH)) if win else None
            ad[key] = {
                "all_starts": [_summarize_1d(s, k) for k, s in enumerate(s_full)],
                "winner_start_idx": wi,
                "winner_ll": (float(win["log_marg_lik_final"]) if win else None),
                "winner_n_r_at_hi": n_hi,
                "winner_r": ([float(v) for v in win["params"]["r"]] if win else None),
                "real1_grid_r": [float(v) for v in r_grid],
                "real1_grid_n_r_at_hi": int(sum(1 for v in r_grid if v >= RC.R_HI_THRESH)),
            }
        out[an] = ad
    # Check PL050 j=4 rescue preserved
    pl050_j4 = None
    if "PL050" in out:
        pl050_j4 = {
            "real1_grid_r4": out["PL050"]["lap2_1d"]["real1_grid_r"][4],
            "lap1_r4": out["PL050"]["lap1_1d"]["winner_r"][4],
            "lap2_exact_grad_r4": out["PL050"]["lap2_1d"]["winner_r"][4],
        }
    return {
        "n_total": n_total, "n_ok": n_ok, "n_positive_ll_anomaly": n_anom,
        "pl050_j4_check": pl050_j4,
        "animals": out,
    }


def run_p1_animal(an: str, pd: dict[str, Any], arm_names: dict[str, dict[str, Any]], n_starts: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    arms_out: dict[str, Any] = {}
    for arm_name, cfg in arm_names.items():
        T_s = int(cfg["T_s"])
        Yf = pd["Y_fit_by_T"][T_s]
        Ye = pd["Y_eval"]
        ft_stats = pd["fit_stats_by_T"][str(T_s)]
        ev_stats = pd["eval_stats"]
        starts = RM1.make_2d_multistarts(Yf, "nb", RC.DT_250MS, (an, "nb", arm_name), n_starts=n_starts)
        s_full = [LG.fit_2d_exact_grad(Yf, "nb", RC.DT_250MS, 2, x0, cfg) for x0 in starts]
        wi, win = _select_winner(s_full, use_unscaled_obj=True)
        entry: dict[str, Any] = {
            "arm_cfg": dict(cfg),
            "n_starts": len(s_full),
            "n_ok": int(sum(1 for s in s_full if s["ok"])),
            "n_positive_ll_anomaly": int(sum(1 for s in s_full if s["positive_count_ll_anomaly"])),
            "all_starts": [_summarize_2d(s, k) for k, s in enumerate(s_full)],
            "winner_start_idx": wi,
            "winner": None,
        }
        if win is not None:
            comp = RE.eval_2d_comprehensive(Ye, win["params"], "nb", RC.DT_250MS, ev_stats, ft_stats, (an, arm_name))
            rv = win["params"]["r"]
            entry["winner"] = {
                "log_marg_lik_final": float(win["log_marg_lik_final"]),
                "ll_lap1_at_final": float(win["ll_lap1_at_final"]),
                "c2_at_final": float(win["c2_at_final"]),
                "penalty_final": float(win["penalty_final"]),
                "obj_unscaled_final": float(win["obj_unscaled_final"]),
                "projected_grad_inf": float(win["projected_grad_inf"]),
                "n_r_at_hi": int(sum(1 for v in rv if v >= RC.R_HI_THRESH)),
                "mode_cert": win["mode_cert"],
                "params": win["params"],
                "eval": comp,
                "runtime_seconds": float(win["runtime_seconds"]),
            }
        arms_out[arm_name] = entry
    return {
        "animal": an,
        "lab": pd["lab"],
        "wheel_complete": pd["wheel_complete"],
        "target_pair": bool(an in RC.TARGET_PAIR),
        "unit_ids": pd["unit_ids"],
        "arms": arms_out,
        "wall_seconds": float(time.perf_counter() - t0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("smoke", "formal"))
    args = ap.parse_args()
    t0 = time.perf_counter()

    prereq = RC.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")
    pctx = RC.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    print(f"[REAL2 {args.mode}] Stage P0.1: running P0_GRAD_VERIFY ...", flush=True)
    p0_grad = LG.run_p0_grad_verify()
    print(f"[REAL2 {args.mode}] P0_GRAD_VERIFY all_ok={p0_grad['all_ok']}", flush=True)
    if not p0_grad["all_ok"]:
        raise RuntimeError(f"P0_GRAD_VERIFY FAILED: {p0_grad}")

    print(f"[REAL2 {args.mode}] Stage P0.2: running P0_RUNTIME_BENCH ...", flush=True)
    t_list = (100, 440) if args.mode == "smoke" else (100, 440, 1760, 3520)
    m_list = (3, 8) if args.mode == "smoke" else (3, 8, 16)
    p0_bench = LG.run_p0_runtime_bench(T_list=t_list, M_list=m_list)
    print(f"[REAL2 {args.mode}] P0_RUNTIME_BENCH rows={len(p0_bench['by_T'])}+{len(p0_bench['by_M'])}", flush=True)

    man = RC.load_json(RC.M8_MANIFEST_PATH)
    if args.mode == "smoke":
        panels = {"DY_009": RC.load_multiwindow_mouse_panel("DY_009", man)}
        pois_sm = run_p0_poisson_fix(panels, ("DY_009",), n_starts=1)
        print(f"[REAL2 smoke] P0_POISSON_OPT_FIX DY_009 all_ok={pois_sm['all_ok']} nit1={pois_sm['n_nit_le_1']}", flush=True)
        smoke_arms = {k: RC.PRIMARY_ARMS[k] for k in ("G0", "G1_T880", "G2", "G3", "G4", "G5_T110", "G5_T880")}
        p1_sm = run_p1_animal("DY_009", panels["DY_009"], smoke_arms, n_starts=1)
        t_fit_avg = sum(a["all_starts"][0]["runtime_seconds"] for a in p1_sm["arms"].values()) / float(len(smoke_arms))
        t_ev_avg = (p1_sm["wall_seconds"] - t_fit_avg * len(smoke_arms)) / float(len(smoke_arms))
        proj_s = 142.0 * t_fit_avg + 71.0 * t_ev_avg + 30.0
        payload = {
            "mode": "smoke",
            "p0_grad_verify": p0_grad,
            "p0_runtime_bench": p0_bench,
            "p0_poisson_fix": pois_sm,
            "p1_dy009": p1_sm,
            "timing": {"smoke_wall_s": float(time.perf_counter() - t0), "avg_fit_s": t_fit_avg, "avg_eval_s": t_ev_avg, "projected_formal_s": proj_s},
            "all_finite": True,
        }
        RC.write_json_strict_atomic(RC.SMOKE_PATH, payload)
        print(f"[REAL2 smoke] done in {payload['timing']['smoke_wall_s']:.1f}s | avg_fit={t_fit_avg:.2f}s avg_eval={t_ev_avg:.2f}s | projected formal={proj_s:.1f}s ({proj_s/60.0:.2f} min)", flush=True)
        return

    panels = {a: RC.load_multiwindow_mouse_panel(a, man) for a in RC.ANIMALS}
    print(f"[REAL2 formal] Stage P0.3: running P0_POISSON_OPT_FIX (28 fits) ...", flush=True)
    p0_pois = run_p0_poisson_fix(panels, RC.ANIMALS, RC.N_STARTS_POIS_FIX)
    print(f"[REAL2 formal] P0_POISSON_OPT_FIX all_ok={p0_pois['all_ok']} ok={p0_pois['n_ok']}/{p0_pois['n_total']} nit<=1={p0_pois['n_nit_le_1']} anom={p0_pois['n_positive_ll_anomaly']}", flush=True)
    if not p0_pois["all_ok"]:
        raise RuntimeError(f"P0_POISSON_OPT_FIX FAILED: nit<=1={p0_pois['n_nit_le_1']}, ok={p0_pois['n_ok']}/{p0_pois['n_total']}")

    print(f"[REAL2 formal] Stage P0.4: running P0_1D_PLATEAU (42 fits) ...", flush=True)
    p0_plat = run_p0_1d_plateau(panels, RC.ANIMALS, RC.N_STARTS_1D_PLAT)
    print(f"[REAL2 formal] P0_1D_PLATEAU ok={p0_plat['n_ok']}/{p0_plat['n_total']} PL050_j4={p0_plat['pl050_j4_check']}", flush=True)

    print(f"[REAL2 formal] Stage P1: running G0-G5 across 7 mice (142 fits) ...", flush=True)
    p1_out: dict[str, Any] = {}
    for idx, an in enumerate(RC.ANIMALS, 1):
        arm_map = dict(RC.PRIMARY_ARMS)
        if an in RC.TARGET_PAIR:
            arm_map.update(RC.TARGET_SENS_ARMS)
        ad = run_p1_animal(an, panels[an], arm_map, RC.N_STARTS_P1)
        p1_out[an] = ad
        g0 = ad["arms"]["G0"]["winner"]["eval"]
        g5 = ad["arms"]["G5_T880"]["winner"]["eval"]
        print(
            f"[REAL2 formal] ({idx}/7) {an:11s} {ad['wall_seconds']:5.1f}s | "
            f"G0: nll={g0['eval_nll']:.4f} cov={g0['stationary']['cov_frob_rel_eval']:.3f} off={g0['stationary']['offdiag_cov_frob_rel_eval']:.3f} pit_ks={g0['predictive_and_pit']['pit_ks_stat']:.3f} | "
            f"G5_T880: nll={g5['eval_nll']:.4f} cov={g5['stationary']['cov_frob_rel_eval']:.3f} off={g5['stationary']['offdiag_cov_frob_rel_eval']:.3f} pit_ks={g5['predictive_and_pit']['pit_ks_stat']:.3f}",
            flush=True,
        )

    c_p1_pri = sum(len(p1_out[a]["arms"][k]["all_starts"]) for a in RC.ANIMALS for k in RC.PRIMARY_ARMS)
    c_p1_sens = sum(len(p1_out[a]["arms"][k]["all_starts"]) for a in RC.TARGET_PAIR for k in RC.TARGET_SENS_ARMS)
    fit_counts = {
        "P0_POISSON_OPT_FIX": p0_pois["n_total"],
        "P0_1D_PLATEAU": p0_plat["n_total"],
        "P1_PRIMARY": c_p1_pri,
        "P1_SENS": c_p1_sens,
        "total": p0_pois["n_total"] + p0_plat["n_total"] + c_p1_pri + c_p1_sens,
    }
    hdr = RC.artifact_header(RC.SCHEMA_RESULT, pctx)
    payload = {
        **hdr,
        "p0_grad_verify": p0_grad,
        "p0_runtime_bench": p0_bench,
        "p0_poisson_fix": p0_pois,
        "p0_1d_plateau": p0_plat,
        "fit_counts": fit_counts,
        "p1_animals": p1_out,
        "total_wall_seconds": float(time.perf_counter() - t0),
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.RESULT_PATH, payload)
    print(f"[REAL2 formal] WROTE {RC.RESULT_PATH} total_fits={fit_counts['total']} wall={payload['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

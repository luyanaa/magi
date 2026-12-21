"""Runner for ETGI v2 Real-Mouse Phase 1 (etgi_v2_real1): smoke and formal modes."""
from __future__ import annotations

import argparse
import math
import time
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real1_common as RC
from experiments.magi_hg_round import etgi_v2_real1_models as RM


def _safe_rel_frob(est: Any, ref: Any) -> float | None:
    if est is None or ref is None:
        return None
    a = np.asarray(est, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    den = float(np.linalg.norm(b))
    if den <= 1.0e-15:
        return None
    return float(np.linalg.norm(a - b) / den)


def _safe_mean_abs(est: Any, ref: Any) -> float | None:
    if est is None or ref is None:
        return None
    a = np.asarray(est, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def _compare_moments(mom: dict[str, Any], target_stats: dict[str, Any], tail_ks: tuple[int, ...]) -> dict[str, Any]:
    ov = bool(mom.get("overflow", False))
    cov_rel = None if ov else _safe_rel_frob(mom.get("stat_cov"), target_stats["cov"])
    # Off-diagonal covariance Frobenius relative error
    off_rel = None
    if not ov and mom.get("stat_cov") is not None:
        a = np.asarray(mom["stat_cov"], dtype=np.float64).copy()
        b = np.asarray(target_stats["cov"], dtype=np.float64).copy()
        np.fill_diagonal(a, 0.0)
        np.fill_diagonal(b, 0.0)
        den = float(np.linalg.norm(b))
        off_rel = float(np.linalg.norm(a - b) / den) if den > 1.0e-15 else None
    mean_rel = None
    var_rel = None
    if not ov and mom.get("stat_mean") is not None:
        ma = np.asarray(mom["stat_mean"], dtype=np.float64)
        mb = np.asarray(target_stats["mean"], dtype=np.float64)
        mask = mb > 1.0e-12
        if np.any(mask):
            mean_rel = float(np.median(np.abs(ma[mask] - mb[mask]) / mb[mask]))
    if not ov and mom.get("stat_var") is not None:
        va = np.asarray(mom["stat_var"], dtype=np.float64)
        vb = np.asarray(target_stats["var"], dtype=np.float64)
        mask = vb > 1.0e-12
        if np.any(mask):
            var_rel = float(np.median(np.abs(va[mask] - vb[mask]) / vb[mask]))
    lag_rels: dict[str, float | None] = {}
    if not ov and mom.get("lag_covs") is not None:
        for k in RC.LAGS:
            lag_rels[str(k)] = _safe_rel_frob(mom["lag_covs"].get(str(k)), target_stats["lag_covs"].get(str(k)))
    zero_mae = _safe_mean_abs(mom.get("zero_rate"), target_stats["zero_rate"])
    tail_maes = {
        str(k): _safe_mean_abs(mom["tail_ge_k"].get(str(k)), target_stats["tail_ge_k"].get(str(k)))
        for k in tail_ks
    }
    return {
        "overflow": ov,
        "mean_med_rel": mean_rel,
        "var_med_rel": var_rel,
        "cov_frob_rel": cov_rel,
        "offdiag_cov_frob_rel": off_rel,
        "lag_cov_frob_rel": lag_rels,
        "zero_rate_mae": zero_mae,
        "tail_mae": tail_maes,
    }


def _select_winner(starts: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    valid = [(i, s) for i, s in enumerate(starts) if s.get("ok") and s.get("log_marg_lik_final") is not None]
    if not valid:
        return None, None
    best_i, best_s = max(valid, key=lambda pair: float(pair[1]["log_marg_lik_final"]))
    return int(best_i), best_s


def _classify_r_hits(r_vec: list[float] | None, fano_fit: list[float | None], r_grid_vec: list[float] | None) -> dict[str, Any] | None:
    if r_vec is None:
        return None
    n_hi = 0
    n_legit = 0
    n_theft = 0
    n_other = 0
    log_r_mae_vs_grid = None
    diffs = []
    for j, rv in enumerate(r_vec):
        fj = fano_fit[j]
        rg = r_grid_vec[j] if r_grid_vec is not None else None
        if rg is not None:
            diffs.append(abs(math.log(max(rv, 1.0e-30)) - math.log(max(rg, 1.0e-30))))
        if rv >= RC.R_HI_THRESH:
            n_hi += 1
            if fj is not None and fj <= RC.FANO_POISSON_BOUNDARY:
                n_legit += 1
            elif (fj is not None and fj > RC.FANO_OVERDISP_THRESH) and (rg is not None and rg < RC.R_GRID_FINITE_THRESH):
                n_theft += 1
            else:
                n_other += 1
    if diffs:
        log_r_mae_vs_grid = float(np.mean(diffs))
    return {
        "n_r_at_hi": int(n_hi),
        "n_legit_poisson_boundary": int(n_legit),
        "n_variance_theft": int(n_theft),
        "n_other_r_hi": int(n_other),
        "log_r_mae_vs_grid": log_r_mae_vs_grid,
    }


def _summarize_start_1d(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s.get("params") or {}
    rv = p.get("r")
    return {
        "start_idx": int(k),
        "ok": bool(s["ok"]),
        "cert_ok": bool(s.get("cert_ok", False)),
        "optimizer_success": bool(s.get("optimizer_success", False)),
        "optimizer_nit": int(s.get("optimizer_nit", 0)),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "ll_grid_at_final": s.get("ll_grid_at_final"),
        "A": p.get("A"),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= RC.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s["runtime_seconds"]),
    }


def _summarize_start_2d(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s.get("params") or {}
    rv = p.get("r")
    return {
        "start_idx": int(k),
        "ok": bool(s["ok"]),
        "cert_ok": bool(s.get("cert_ok", False)),
        "optimizer_success": bool(s.get("optimizer_success", False)),
        "optimizer_nit": int(s.get("optimizer_nit", 0)),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "s1": p.get("s1"), "s2": p.get("s2"), "phi": p.get("phi"),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= RC.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s["runtime_seconds"]),
    }


def _summarize_start_r5(s: dict[str, Any], k: int) -> dict[str, Any]:
    p = s.get("params") or {}
    rv = p.get("r")
    return {
        "start_idx": int(k),
        "ok": bool(s["ok"]),
        "failure_code": str(s.get("failure_code", "")),
        "indefinite_at_mode": bool(s.get("indefinite_at_mode", False)),
        "n_lm_damped_steps": int(s.get("n_lm_damped_steps", 0)),
        "n_mode_indef_during_opt": int(s.get("n_mode_indef_during_opt", 0)),
        "log_marg_lik_final": s.get("log_marg_lik_final"),
        "ll_grid_at_final": s.get("ll_grid_at_final"),
        "phantom_gap_nats": s.get("phantom_gap_nats"),
        "is_phantom": bool(s.get("is_phantom", False)),
        "min_diag_H_exact": s.get("min_diag_H_exact"),
        "A": p.get("A"),
        "tau": p.get("tau"),
        "n_r_at_hi": (int(sum(1 for v in rv if v >= RC.R_HI_THRESH)) if rv is not None else None),
        "runtime_seconds": float(s["runtime_seconds"]),
    }


def run_animal(
    animal: str,
    pd: dict[str, Any],
    n_starts_r1a: int,
    n_starts_r1b: int,
    n_starts_r1c: int,
) -> dict[str, Any]:
    t_an = time.perf_counter()
    h0_out: dict[str, Any] = {}
    r1a_out: dict[str, Any] = {}
    r1b_out: dict[str, Any] = {}
    r1c_out: dict[str, Any] = {}
    data_meta: dict[str, Any] = {}

    for reg in RC.REGIMES_R1A:
        rd = pd["regimes"][reg]
        Yf, Ye, dt, tail_ks = rd["Y_fit"], rd["Y_eval"], rd["dt"], rd["tail_ks"]
        data_meta[reg] = {
            "dt": float(dt), "T_fit": rd["T_fit"], "T_eval": rd["T_eval"], "M": rd["M"],
            "unit_ids": rd["unit_ids"], "tail_ks": list(tail_ks),
            "fit_stats": rd["fit_stats"], "eval_stats": rd["eval_stats"],
        }
        h0_out[reg] = RC.fit_eval_h0_baselines(Yf, Ye, dt, tail_ks)

        # R1-A
        r1a_out[reg] = {}
        for fam in RC.FAMILIES:
            r1a_out[reg][fam] = {}
            starts_raw = RM.make_1d_multistarts(Yf, fam, dt, (animal, reg, fam), n_starts=n_starts_r1a)
            # Fit grid first so we have r_grid for variance-theft classification & theta_grid for approx error
            eng_res: dict[str, dict[str, Any]] = {}
            for eng in ("grid", "lap1", "lap2"):
                s_full = [RM.fit_1d_real(Yf, fam, dt, eng, x0) for x0 in starts_raw]
                win_idx, win = _select_winner(s_full)
                entry: dict[str, Any] = {
                    "n_starts": len(s_full),
                    "n_ok": int(sum(1 for x in s_full if x["ok"])),
                    "n_cert_ok": int(sum(1 for x in s_full if x.get("cert_ok", False))),
                    "all_starts": [_summarize_start_1d(x, k) for k, x in enumerate(s_full)],
                    "winner_start_idx": win_idx,
                    "winner": None,
                }
                if win is not None:
                    ev = RM.eval_1d_real(Ye, win["params"], fam, dt, tail_ks)
                    w_obj = {
                        "log_marg_lik_final": win["log_marg_lik_final"],
                        "ll_grid_at_final": win["ll_grid_at_final"],
                        "approx_err_at_own_opt": (
                            float(abs(win["log_marg_lik_final"] - win["ll_grid_at_final"]))
                            if win.get("ll_grid_at_final") is not None else None
                        ),
                        "ll_lap1_at_final": win.get("ll_lap1_at_final"),
                        "ll_lap2_at_final": win.get("ll_lap2_at_final"),
                        "c2_at_final": win.get("c2_at_final"),
                        "projected_grad_inf": win.get("projected_grad_inf"),
                        "max_boundary_mass": win.get("max_boundary_mass"),
                        "grid_widened": win.get("grid_widened"),
                        "mode_cert": win.get("mode_cert"),
                        "params": win["params"],
                        "eval": ev,
                        "moment_cmp_eval": _compare_moments(ev["moments"], rd["eval_stats"], tail_ks),
                        "moment_cmp_fit": _compare_moments(ev["moments"], rd["fit_stats"], tail_ks),
                        "runtime_seconds": win["runtime_seconds"],
                    }
                    entry["winner"] = w_obj
                eng_res[eng] = entry

            # Cross-diagnostics against winning grid MLE
            g_win = eng_res["grid"]["winner"]
            r_grid_vec = g_win["params"]["r"] if (g_win is not None and fam == "nb") else None
            if g_win is not None:
                mod1 = RM.Model1DReal(Yf, fam, dt)
                xg = RM.encode_1d_real(g_win["params"], mod1.blocks, mod1.bounds)
                evg = mod1.eval_laplace(xg, need_grad=False, need_lap2=True, warm=False)
                ll_g = float(g_win["log_marg_lik_final"])
                g_win["ll_lap1_at_grid_mle"] = float(evg["ll_lap1"])
                g_win["ll_lap2_at_grid_mle"] = float(evg["ll_lap2"])
                g_win["lap1_err_at_grid_mle"] = float(abs(evg["ll_lap1"] - ll_g))
                g_win["lap2_err_at_grid_mle"] = float(abs(evg["ll_lap2"] - ll_g))
                g_win["c2_at_grid_mle"] = float(evg["c2"])
            if fam == "nb":
                for eng in ("grid", "lap1", "lap2"):
                    w = eng_res[eng]["winner"]
                    if w is not None:
                        w["r_classification"] = _classify_r_hits(w["params"]["r"], rd["fit_stats"]["fano"], r_grid_vec)
            for eng in RC.ENGINES_R1A:
                r1a_out[reg][fam][eng] = eng_res[eng]

    # R1-B (d=2 P_inf = I_2 on pop_250ms_M8)
    rd8 = pd["regimes"]["pop_250ms_M8"]
    Yf8, Ye8, dt8, tail8 = rd8["Y_fit"], rd8["Y_eval"], rd8["dt"], rd8["tail_ks"]
    for fam in RC.FAMILIES:
        r1b_out[fam] = {}
        starts2 = RM.make_2d_multistarts(Yf8, fam, dt8, (animal, fam), n_starts=n_starts_r1b)
        for eng in RC.ENGINES_R1B:
            s_full = [RM.fit_2d_pinf(Yf8, fam, dt8, eng, x0) for x0 in starts2]
            win_idx, win = _select_winner(s_full)
            entry = {
                "n_starts": len(s_full),
                "n_ok": int(sum(1 for x in s_full if x["ok"])),
                "n_cert_ok": int(sum(1 for x in s_full if x.get("cert_ok", False))),
                "all_starts": [_summarize_start_2d(x, k) for k, x in enumerate(s_full)],
                "winner_start_idx": win_idx,
                "winner": None,
            }
            if win is not None:
                ev2 = RM.eval_2d_pinf(Ye8, win["params"], fam, dt8, tail8, (animal, fam, eng))
                r_vec = win["params"]["r"]
                n_r_hi = int(sum(1 for v in r_vec if v >= RC.R_HI_THRESH)) if r_vec is not None else None
                entry["winner"] = {
                    "log_marg_lik_final": win["log_marg_lik_final"],
                    "ll_lap1_at_final": win.get("ll_lap1_at_final"),
                    "ll_lap2_at_final": win.get("ll_lap2_at_final"),
                    "c2_at_final": win.get("c2_at_final"),
                    "n_r_at_hi": n_r_hi,
                    "mode_cert": win.get("mode_cert"),
                    "params": win["params"],
                    "eval": ev2,
                    "moment_cmp_eval": _compare_moments(ev2["moments"], rd8["eval_stats"], tail8),
                    "moment_cmp_fit": _compare_moments(ev2["moments"], rd8["fit_stats"], tail8),
                    "runtime_seconds": win["runtime_seconds"],
                }
            r1b_out[fam][eng] = entry

    # R1-C (non-log-concave NB phantom-peak audit on sparse_50ms_M3 & pop_250ms_M8)
    for reg in RC.REGIMES_R1C:
        rd = pd["regimes"][reg]
        Yf, Ye, dt, tail_ks = rd["Y_fit"], rd["Y_eval"], rd["dt"], rd["tail_ks"]
        r1c_out[reg] = {}
        for link in RC.LINKS_R1C:
            r1c_out[reg][link] = {}
            starts_r5 = RM.make_r5_multistarts(Yf, link, dt, (animal, reg), n_starts=n_starts_r1c)
            for eng in RC.ENGINES_R1C:
                s_full = [RM.fit_r5_real(Yf, link, dt, eng, x0) for x0 in starts_r5]
                win_idx, win = _select_winner(s_full)
                entry = {
                    "n_starts": len(s_full),
                    "n_ok": int(sum(1 for x in s_full if x["ok"])),
                    "n_phantom": int(sum(1 for x in s_full if x.get("is_phantom", False))),
                    "all_starts": [_summarize_start_r5(x, k) for k, x in enumerate(s_full)],
                    "winner_start_idx": win_idx,
                    "winner": None,
                }
                if win is not None:
                    evr = RM.eval_r5_real(Ye, win["params"], link, dt, tail_ks)
                    rv = win["params"]["r"]
                    entry["winner"] = {
                        "log_marg_lik_final": win["log_marg_lik_final"],
                        "ll_grid_at_final": win["ll_grid_at_final"],
                        "phantom_gap_nats": win["phantom_gap_nats"],
                        "is_phantom": bool(win["is_phantom"]),
                        "min_diag_H_exact": win["min_diag_H_exact"],
                        "n_r_at_hi": int(sum(1 for v in rv if v >= RC.R_HI_THRESH)),
                        "params": win["params"],
                        "eval": evr,
                        "moment_cmp_eval": _compare_moments(evr["moments"], rd["eval_stats"], tail_ks),
                        "runtime_seconds": win["runtime_seconds"],
                    }
                r1c_out[reg][link][eng] = entry

    wall = float(time.perf_counter() - t_an)
    return {
        "animal": animal,
        "lab": pd["lab"],
        "wheel_complete": pd["wheel_complete"],
        "gcons_status": pd["gcons_status"],
        "gap_s": pd["gap_s"],
        "fit_sha256": pd["fit_sha256"],
        "eval_sha256": pd["eval_sha256"],
        "data_meta": data_meta,
        "H0": h0_out,
        "R1_A": r1a_out,
        "R1_B": r1b_out,
        "R1_C": r1c_out,
        "wall_seconds": wall,
    }


def _count_fits(animals_dict: dict[str, Any]) -> dict[str, int]:
    c_a = c_b = c_c = 0
    for ad in animals_dict.values():
        for reg in ad["R1_A"].values():
            for fam in reg.values():
                for eng in fam.values():
                    c_a += len(eng["all_starts"])
        for fam in ad["R1_B"].values():
            for eng in fam.values():
                c_b += len(eng["all_starts"])
        for reg in ad["R1_C"].values():
            for lnk in reg.values():
                for eng in lnk.values():
                    c_c += len(eng["all_starts"])
    return {"R1_A": c_a, "R1_B": c_b, "R1_C": c_c, "total": c_a + c_b + c_c}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("smoke", "formal"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    prereq = RC.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisite SHA check failed: {prereq['errors']}")
    pctx = RC.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    man = RC.load_json(RC.M8_MANIFEST_PATH)
    panels = {a: RC.load_sealed_mouse_panel(a, man) for a in RC.ANIMALS}
    print(f"[REAL1 {args.mode}] Running R1-R0 numerical oracle ...", flush=True)
    r0 = RM.run_r0_oracle(panels)
    print(f"[REAL1 {args.mode}] R1-R0 all_ok={r0['all_ok']}", flush=True)
    if not r0["all_ok"]:
        raise RuntimeError(f"R1-R0 failed: {r0}")

    if args.mode == "smoke":
        # Warm up JIT once not counted in formal, smoke runs 1 start on DY_009
        an = "DY_009"
        t_sm = time.perf_counter()
        res_a = run_animal(an, panels[an], n_starts_r1a=1, n_starts_r1b=1, n_starts_r1c=1)
        dt_sm = float(time.perf_counter() - t_sm)
        proj_s = dt_sm * 7.0 * ((RC.N_STARTS_R1A + RC.N_STARTS_R1B + RC.N_STARTS_R1C) / 3.0)
        # Better per-block projection
        t_a = sum(
            s["runtime_seconds"]
            for reg in res_a["R1_A"].values() for fam in reg.values() for eng in fam.values() for s in eng["all_starts"]
        )
        t_b = sum(
            s["runtime_seconds"]
            for fam in res_a["R1_B"].values() for eng in fam.values() for s in eng["all_starts"]
        )
        t_c = sum(
            s["runtime_seconds"]
            for reg in res_a["R1_C"].values() for lnk in reg.values() for eng in lnk.values() for s in eng["all_starts"]
        )
        proj_exact = 7.0 * (RC.N_STARTS_R1A * t_a + RC.N_STARTS_R1B * t_b + RC.N_STARTS_R1C * t_c + max(dt_sm - t_a - t_b - t_c, 0.0))
        payload = {
            "mode": "smoke",
            "r0_oracle": r0,
            "animal": res_a,
            "timing": {
                "smoke_wall_s": dt_sm,
                "r1a_1start_s": t_a,
                "r1b_1start_s": t_b,
                "r1c_1start_s": t_c,
                "projected_7mouse_formal_s": proj_exact,
            },
            "all_finite": True,
        }
        RC.write_json_strict_atomic(RC.SMOKE_PATH, payload)
        print(
            f"[REAL1 smoke] DY_009 done in {dt_sm:.2f}s "
            f"(R1A={t_a:.2f}s, R1B={t_b:.2f}s, R1C={t_c:.2f}s) | "
            f"projected 7-mouse formal={proj_exact:.1f}s ({proj_exact/60.0:.2f} min)",
            flush=True,
        )
        return

    animals_out: dict[str, Any] = {}
    for idx, an in enumerate(RC.ANIMALS, 1):
        print(f"[REAL1 formal] ({idx}/{len(RC.ANIMALS)}) {an} start ...", flush=True)
        ad = run_animal(an, panels[an], RC.N_STARTS_R1A, RC.N_STARTS_R1B, RC.N_STARTS_R1C)
        animals_out[an] = ad
        p8 = ad["R1_A"]["pop_250ms_M8"]["nb"]["lap2"]["winner"]["eval"]["eval_nll"]
        b8 = ad["R1_B"]["nb"]["lap2_2d"]["winner"]["eval"]["eval_nll"]
        h0n = ad["H0"]["pop_250ms_M8"]["H0_NB"]["eval_nll"]
        n_ph = sum(
            eng["n_phantom"]
            for reg in ad["R1_C"].values() for lnk in reg.values() for eng in lnk.values()
        )
        print(
            f"[REAL1 formal] ({idx}/{len(RC.ANIMALS)}) {an} done in {ad['wall_seconds']:.1f}s | "
            f"pop8 H0_NB={h0n:.4f} 1D_NB_lap2={p8:.4f} 2D_NB_lap2={b8:.4f} | R1C_phantoms={n_ph}",
            flush=True,
        )

    counts = _count_fits(animals_out)
    hdr = RC.artifact_header(RC.SCHEMA_RESULT, pctx)
    payload = {
        **hdr,
        "r0_oracle": r0,
        "fit_counts": counts,
        "animals": animals_out,
        "total_wall_seconds": float(time.perf_counter() - t0),
        "all_finite": True,
    }
    RC.write_json_strict_atomic(RC.RESULT_PATH, payload)
    print(f"[REAL1 formal] WROTE {RC.RESULT_PATH} total_fits={counts['total']} wall={payload['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

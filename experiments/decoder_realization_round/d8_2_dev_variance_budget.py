"""D8.2-dev: Anisotropic Q_z + Student-t/Conformal + NIS-Adaptive Assimilation on Dev-41 ONLY.

Data firewall guarantee:
  Evaluates ONLY the 41 development records via ``d2._load_cohort_records()``.
  Never imports ``batch3_data`` or touches the 136 external records from D5.4.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AnisotropicMacroCalibrator,
    AutonomousRealizationGenerator,
    HeavyTailConformalCalibrator,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    NISAdaptiveAssimilator,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d5_1_2_baselines_and_calibration as d512  # noqa: E402
from d5_path_scoring import sampled_origin_scores  # noqa: E402
import d5_5_covariance_geometry_audit as d55  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_2_dev_variance_budget_results.json"


def _eval_openloop_arm(
    arm_name: str,
    bat: np.ndarray,
    y_fr: np.ndarray,
    y_true_fr: np.ndarray,
    T_avail: int,
    p: Mapping[str, Any],
    origins: np.ndarray,
    w46_offsets: np.ndarray,
    w46_local: np.ndarray,
    y_chunks: np.ndarray,
    y_w46_true: np.ndarray,
    conf_q90_thresh: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    mc = bat.shape[0]
    C = p["y_std"].shape[1]
    w46_chunks = np.transpose(bat[:, :, w46_local, :], (1, 0, 2, 3))
    cat = bat[:, :, w46_local, :].reshape(mc, -1, C)
    mean_p = np.mean(cat, axis=0)
    mse = float(np.mean((mean_p - y_w46_true) ** 2))
    tot = float(np.mean((y_w46_true - np.mean(y_w46_true, axis=0, keepdims=True)) ** 2))
    es = _norm_es(cat, y_w46_true)
    f_rows = list(sampled_origin_scores(
        bat, p["y_std"], origins,
        lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10),
    ))
    f_avg = d512._avg_rows(f_rows)
    cal = evaluate_path_calibration(cat, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks)
    for mk in ("lag1_cov_mse", "lag5_cov_mse"):
        cal[mk] = f_avg[mk]

    # Collect per-origin 9D geometry entries and optional causal conformal 9D hit
    eye9 = np.eye(9, dtype=np.float64) * 1e-6
    geom_entries: list[dict[str, Any]] = []
    conf_hits = []
    for oi, u in enumerate(origins):
        z_true = p["chart"].project_std(p["y_std"][int(u) + w46_offsets]).reshape(9)
        z_samp = p["chart"].project_std(bat[:, oi, w46_local, :].reshape(-1, C)).reshape(mc, 9)
        mu = np.mean(z_samp, axis=0)
        xc = z_samp - mu[None, :]
        sig = 0.5 * ((xc.T @ xc) / float(max(mc - 1, 1)) + eye9)
        sig = sig + sig.T
        L = np.linalg.cholesky(sig)
        e_u = z_true - mu
        w_u = np.linalg.solve(L, e_u)
        q_u = float(np.sum(w_u * w_u))
        w_s = np.linalg.solve(L, xc.T).T
        q_s = np.sum(w_s * w_s, axis=1)
        hit_mc = float(q_u <= float(np.percentile(q_s, 90.0)))
        if conf_q90_thresh is not None:
            conf_hits.append(float(q_u <= float(conf_q90_thresh)))
        else:
            conf_hits.append(hit_mc)
        geom_entries.append({
            "e_u": e_u, "sigma_u": sig, "q_u": q_u,
            "whitened_e_u": w_u, "mc_cov90_hit": hit_mc,
        })

    w46_metrics = {
        "mse": mse,
        "r2": float(1.0 - mse / max(tot, 1e-12)),
        "es_norm": es,
        "corr_mse": f_avg["corr_mse"],
        "acf_mse": f_avg["acf_mse"],
        "std_ratio": f_avg["std_ratio"],
        "var_drift_ratio": f_avg["var_drift_ratio"],
        "conformal_9d_cov90": float(np.mean(conf_hits)),
        **cal,
    }

    fr_sc = d512._eval_full(y_fr[:, :T_avail, :], y_true_fr, acf_max_lag=10)
    half_f = max(y_fr.shape[1] // 2, 1)
    fr_sc["full_var_drift_ratio"] = float(np.mean(np.var(y_fr[:, half_f:, :], axis=1)) / max(float(np.mean(np.var(y_fr[:, :half_f, :], axis=1))), 1e-8))
    fr_sc["full_finite"] = bool(np.isfinite(y_fr).all())
    return w46_metrics, fr_sc, geom_entries


def _eval_online_assimilation_record(
    gen_base: IntegratedMAGIDGenerator,
    gen_aniso: IntegratedMAGIDGenerator,
    p: Mapping[str, Any],
    H: int,
    seed: int,
) -> dict[str, Any]:
    y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
    ts, te = p["test_start"], p["test_end"]
    u0 = max(ts, H)
    avail = (te - (u0 + 1)) // H
    obs_mask, _ = d81._schedule_masks(avail, "blackout_60s")
    n_blocks = int(obs_mask.size)

    t_base = MAGIDDigitalTwin(gen_base)
    t_aniso = MAGIDDigitalTwin(gen_aniso)
    nis_eng = NISAdaptiveAssimilator(MAGIDDigitalTwin(gen_aniso))

    b0 = t_base.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    ba0 = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    states = {"D8_0_Static": b0, "D8_2_Aniso_Static": ba0, "D8_2_NIS_Adaptive": ba0.copy()}
    engines = {"D8_0_Static": t_base, "D8_2_Aniso_Static": t_aniso, "D8_2_NIS_Adaptive": nis_eng}
    rows: dict[str, list[dict[str, float]]] = {k: [] for k in states}

    for k in range(n_blocks):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        y_blk = y_std[sl]
        is_obs = bool(obs_mask[k])
        for aname, eng in engines.items():
            b_cur = states[aname]
            _, mom = eng.predict_block(b_cur)
            y_m = mom["y_mean"]
            std_a = np.sqrt(np.maximum(mom["y_var_diag"], 1e-10))
            rmse = float(np.sqrt(np.mean((y_m - y_blk) ** 2)))
            cov90 = float(np.mean(np.abs(y_blk - y_m) <= 1.6448536 * std_a))
            b_nxt, info = eng.assimilate_block(b_cur, y_blk if is_obs else None)
            rows[aname].append({
                "rmse": rmse,
                "cov90": cov90,
                "nis_macro": float(info["nis_macro"]) if info.get("nis_macro") is not None else float("nan"),
                "q_scale": float(info.get("q_scale_used", 1.0)),
            })
            states[aname] = b_nxt

    blk_idx = np.flatnonzero(~obs_mask)
    after_rec1 = min(int(blk_idx[-1]) + 2, n_blocks - 1)
    rec_sl = slice(after_rec1, n_blocks)
    out = {}
    for aname, rlist in rows.items():
        rr = rlist[rec_sl]
        br = [rlist[i] for i in blk_idx]
        nis_vals = [r["nis_macro"] for r in rr if np.isfinite(r["nis_macro"])]
        out[aname] = {
            "blackout_cov90": float(np.mean([r["cov90"] for r in br])),
            "blackout_rmse": float(np.mean([r["rmse"] for r in br])),
            "recovery_steady_rmse": float(np.mean([r["rmse"] for r in rr])),
            "recovery_steady_cov90": float(np.mean([r["cov90"] for r in rr])),
            "recovery_steady_nis": float(np.mean(nis_vals)) if nis_vals else float("nan"),
            "mean_q_scale": float(np.mean([r["q_scale"] for r in rr])),
        }
    return out


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206, w46_mc: int = 64, fr_mc: int = 32) -> dict[str, Any]:
    t0 = time.perf_counter()
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 development records, got {total_recs}")

    by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}
    geom_by_arm_cohort: dict[str, dict[str, list[dict[str, Any]]]] = {
        arm: {c: [] for c in cohorts}
        for arm in ("Legacy_D5B", "Integrated_D5_3", "D8_2_Aniso_Budget", "D8_2_Aniso_StudentT_Conformal")
    }

    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
            dt = float(p["dt"])
            H = int(rec.get("H_step", d2.h6_core.H))
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            rec_seed = seed + idx

            leg = AutonomousRealizationGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=dt, step_frames=H, seed=rec_seed,
            )
            integ_old = IntegratedMAGIDGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=dt, step_frames=H, seed=rec_seed,
            )
            x_fc = np.concatenate([p["x"][fs:fe], p["x"][cs:ce]], axis=0)
            s_fc = np.concatenate([p["s"][fs:fe], p["s"][cs:ce]], axis=0)
            o_fc = np.concatenate([p["o"][fs:fe], p["o"][cs:ce]], axis=0)
            y_fc = np.concatenate([yf, yc], axis=0)
            aniso_cal = AnisotropicMacroCalibrator()
            integ_aniso = aniso_cal.calibrate_clone(
                integ_old, y_fc, x_fc, s_fc, o_fc, fit_end=fe - fs, cal_end=ce - fs, seed=rec_seed
            )
            ht_cal = HeavyTailConformalCalibrator().fit(
                integ_aniso, x_fc, s_fc, o_fc, fit_end=fe - fs, cal_end=ce - fs, seed=rec_seed
            )

            cands = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 8.0))) if cands.size else 1
            origins = cands[::stride][:8]
            w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
            w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
            y_chunks = np.stack([p["y_std"][u + w46_offsets] for u in origins], axis=0)
            y_w46_true = y_chunks.reshape(-1, p["y_std"].shape[1])
            C = p["y_std"].shape[1]

            u_fr = np.array([max(ts, H)], dtype=np.int64)
            n_steps_fr = max(2, int(round(180.0 / (float(H) * dt))))
            T_avail = min(te - (int(u_fr[0]) + 1), n_steps_fr * H)
            y_true_fr = p["y_std"][int(u_fr[0]) + 1 : int(u_fr[0]) + 1 + T_avail]

            # Rollouts for all 4 open-loop arms
            st_leg = [leg.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
            bat_leg, _ = leg.rollout_simulate(d512._stack_states(st_leg, w46_mc), 6, num_samples=w46_mc * origins.size, rng=np.random.default_rng(rec_seed + 10), stochastic=True, substep_bridge=True)
            bat_leg = bat_leg.reshape(w46_mc, origins.size, 6 * H, C)
            st_fr_l = leg.initial_state_at(int(u_fr[0]), p["y_std"][: u_fr[0] + 1], p["x"][: u_fr[0] + 1], p["s"][: u_fr[0] + 1], p["o"][: u_fr[0] + 1])
            fr_leg, _ = leg.rollout_simulate(st_fr_l, n_steps_fr, num_samples=fr_mc, rng=np.random.default_rng(rec_seed + 51), stochastic=True, substep_bridge=True)

            def _roll_gen(g: IntegratedMAGIDGenerator, st_l: list[Any], n_st: int, nd: int, r_seed: int, st_t: bool = False) -> np.ndarray:
                sb = IntegratedMAGIDGenerator._stack_batch_states(st_l, nd)
                if st_t:
                    arr = ht_cal.rollout_student_t_channels(g, sb, n_st, nd * len(st_l), np.random.default_rng(r_seed))
                else:
                    arr, _ = g.rollout_simulate(sb, n_st, num_samples=nd * len(st_l), rng=np.random.default_rng(r_seed), stochastic=True)
                return arr.reshape(nd, len(st_l), n_st * H, C)

            st_old = [integ_old.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
            st_fr_o = [integ_old.initial_state_at(int(u_fr[0]), p["y_std"][: u_fr[0] + 1], p["x"][: u_fr[0] + 1], p["s"][: u_fr[0] + 1], p["o"][: u_fr[0] + 1])]
            bat_old = _roll_gen(integ_old, st_old, 6, w46_mc, rec_seed + 20)
            fr_old = _roll_gen(integ_old, st_fr_o, n_steps_fr, fr_mc, rec_seed + 52)[:, 0, :, :]

            st_ani = [integ_aniso.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
            st_fr_a = [integ_aniso.initial_state_at(int(u_fr[0]), p["y_std"][: u_fr[0] + 1], p["x"][: u_fr[0] + 1], p["s"][: u_fr[0] + 1], p["o"][: u_fr[0] + 1])]
            bat_ani = _roll_gen(integ_aniso, st_ani, 6, w46_mc, rec_seed + 30)
            fr_ani = _roll_gen(integ_aniso, st_fr_a, n_steps_fr, fr_mc, rec_seed + 53)[:, 0, :, :]

            bat_ht = _roll_gen(integ_aniso, st_ani, 6, w46_mc, rec_seed + 40, st_t=True)
            fr_ht = _roll_gen(integ_aniso, st_fr_a, n_steps_fr, fr_mc, rec_seed + 54, st_t=True)[:, 0, :, :]

            w46_arms: dict[str, Any] = {}
            fr_arms: dict[str, Any] = {}
            for aname, bat_a, fr_a, cq in (
                ("Legacy_D5B", bat_leg, fr_leg, None),
                ("Integrated_D5_3", bat_old, fr_old, None),
                ("D8_2_Aniso_Budget", bat_ani, fr_ani, None),
                ("D8_2_Aniso_StudentT_Conformal", bat_ht, fr_ht, ht_cal.conf_q90_threshold_),
            ):
                wm, fm, g_list = _eval_openloop_arm(aname, bat_a, fr_a, y_true_fr, T_avail, p, origins, w46_offsets, w46_local, y_chunks, y_w46_true, cq)
                w46_arms[aname] = wm
                fr_arms[aname] = fm
                geom_by_arm_cohort[aname][cname].extend(g_list)

            online_res = _eval_online_assimilation_record(integ_old, integ_aniso, p, H, rec_seed)
            by_cohort[cname].append({
                "record_id": str(rec["record_id"]),
                "cohort": cname,
                "aniso_pc_scales": [float(v) for v in aniso_cal.pc_std_scales_],
                "aniso_budget": {"ab": aniso_cal.anchor_budget_scale_, "rb": aniso_cal.res_budget_scale_},
                "student_t_nu": ht_cal.nu_t_,
                "conformal_q90": ht_cal.conf_q90_threshold_,
                "w46": w46_arms,
                "free_run_180s": fr_arms,
                "online_assim": online_res,
            })
            if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(items):
                print(
                    f"[D8.2-dev] {cname:21s} {idx+1:2d}/{len(items):2d} "
                    f"StdR Old={w46_arms['Integrated_D5_3']['std_ratio']:.2f}->Aniso={w46_arms['D8_2_Aniso_Budget']['std_ratio']:.2f} "
                    f"J9D Old={w46_arms['Integrated_D5_3']['joint_9d_cov90']:.2f}->Conf={w46_arms['D8_2_Aniso_StudentT_Conformal']['conformal_9d_cov90']:.2f}",
                    flush=True,
                )

    def _agg_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
        arms = list(rows[0]["w46"].keys())
        w_keys = [k for k in rows[0]["w46"][arms[0]].keys()]
        f_keys = [k for k in rows[0]["free_run_180s"][arms[0]].keys() if k != "full_finite"]
        o_arms = list(rows[0]["online_assim"].keys())
        o_keys = list(rows[0]["online_assim"][o_arms[0]].keys())
        return {
            "n_records": len(rows),
            "w46": {a: {k: {"mean": float(np.mean([r["w46"][a][k] for r in rows])), "median": float(np.median([r["w46"][a][k] for r in rows]))} for k in w_keys} for a in arms},
            "free_run_180s": {a: {"full_finite": bool(all(r["free_run_180s"][a]["full_finite"] for r in rows)), **{k: {"mean": float(np.mean([r["free_run_180s"][a][k] for r in rows])), "median": float(np.median([r["free_run_180s"][a][k] for r in rows]))} for k in f_keys}} for a in arms},
            "online_assim": {oa: {ok: {"mean": float(np.mean([r["online_assim"][oa][ok] for r in rows])), "median": float(np.median([r["online_assim"][oa][ok] for r in rows]))} for ok in o_keys} for oa in o_arms},
            "pc_scales_median": [float(np.median([r["aniso_pc_scales"][k] for r in rows])) for k in range(3)],
            "nu_median": float(np.median([r["student_t_nu"] for r in rows])),
            "conf_q90_median": float(np.median([r["conformal_q90"] for r in rows])),
        }

    all_rows = [r for rows in by_cohort.values() for r in rows]
    summary = {c: _agg_pool(rows) for c, rows in by_cohort.items()}
    summary["ALL_41"] = _agg_pool(all_rows)

    geom_summary: dict[str, Any] = {}
    for arm, by_c in geom_by_arm_cohort.items():
        all_e = [e for c_e in by_c.values() for e in c_e]
        geom_summary[arm] = {
            "ALL_41": d55._aggregate_geometry(all_e),
            **{c: d55._aggregate_geometry(c_e) for c, c_e in by_c.items()},
        }

    a41 = summary["ALL_41"]["w46"]
    v22 = summary["HF_Venkatachalam2024"]["w46"]
    on_a = summary["ALL_41"]["online_assim"]
    on_v = summary["HF_Venkatachalam2024"]["online_assim"]
    g_old_a = geom_summary["Integrated_D5_3"]["ALL_41"]["generalized_eig_uncentered"]["anisotropy_ratio"]
    g_new_a = geom_summary["D8_2_Aniso_Budget"]["ALL_41"]["generalized_eig_uncentered"]["anisotropy_ratio"]
    g_old_v = geom_summary["Integrated_D5_3"]["HF_Venkatachalam2024"]["generalized_eig_uncentered"]["anisotropy_ratio"]
    g_new_v = geom_summary["D8_2_Aniso_Budget"]["HF_Venkatachalam2024"]["generalized_eig_uncentered"]["anisotropy_ratio"]

    gates = {
        "venkat_std_ratio_fixed": bool(
            v22["D8_2_Aniso_Budget"]["std_ratio"]["mean"] <= 1.35
            and abs(v22["D8_2_Aniso_Budget"]["std_ratio"]["mean"] - 1.0) < abs(v22["Legacy_D5B"]["std_ratio"]["mean"] - 1.0)
            and abs(v22["D8_2_Aniso_Budget"]["std_ratio"]["mean"] - 1.0) < abs(v22["Integrated_D5_3"]["std_ratio"]["mean"] - 1.0)
        ),
        "anisotropy_reduced": bool(g_new_a < g_old_a and g_new_v < g_old_v),
        "es_no_degradation": bool(a41["D8_2_Aniso_Budget"]["es_norm"]["mean"] <= 1.02 * a41["Legacy_D5B"]["es_norm"]["mean"]),
        "conformal_9d_cov_improved": bool(
            a41["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > a41["Legacy_D5B"]["joint_9d_cov90"]["mean"]
            and a41["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] >= a41["Integrated_D5_3"]["joint_9d_cov90"]["mean"]
            and v22["D8_2_Aniso_StudentT_Conformal"]["std_ratio"]["mean"] <= 1.35
        ),
        "nis_adaptive_improves_assim_calibration": bool(
            abs(on_a["D8_2_NIS_Adaptive"]["recovery_steady_cov90"]["mean"] - 0.90) < abs(on_a["D8_0_Static"]["recovery_steady_cov90"]["mean"] - 0.90)
            and abs(on_v["D8_2_NIS_Adaptive"]["recovery_steady_nis"]["mean"] - 1.0) < abs(on_v["D8_0_Static"]["recovery_steady_nis"]["mean"] - 1.0)
            and on_a["D8_2_NIS_Adaptive"]["recovery_steady_rmse"]["mean"] <= 1.02 * on_a["D8_0_Static"]["recovery_steady_rmse"]["mean"]
        ),
        "freerun_180s_all_finite": bool(
            summary["ALL_41"]["free_run_180s"]["D8_2_Aniso_StudentT_Conformal"]["full_finite"]
            and 0.5 <= summary["ALL_41"]["free_run_180s"]["D8_2_Aniso_StudentT_Conformal"]["std_ratio"]["median"] <= 1.8
        ),
    }

    payload = {
        "schema": "magi_d.d8_2_dev_variance_budget.v1",
        "firewall": "strict_dev_41_only",
        "elapsed_s": float(time.perf_counter() - t0),
        "summary": summary,
        "covariance_geometry": geom_summary,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8.2-dev in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))

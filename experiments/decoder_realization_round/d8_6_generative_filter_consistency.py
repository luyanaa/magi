"""D8.6: Generative / Filter Consistency Contract Benchmark (D0 Well-Specified vs Misspecified + Dev-41).

Firewall Guarantee:
  Evaluates ONLY synthetic D0-spontaneous worlds and the 41 development records via
  `d2._load_cohort_records()`. Never touches the 136 external Batch 3 records or
  the 93 virgin `b3=0` HF cohorts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AnisotropicMacroCalibrator,
    ConsistentMismatchAssimilator,
    DecoupledFilterAssimilator,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
)
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402
import d8_2_controlled_uncertainty_audit as d82sim  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_6_consistency_results.json"


def run_d0_consistency_parts(seeds: tuple[int, ...] = (20261206, 20261207, 20261208, 20261209)) -> tuple[dict[str, Any], dict[str, Any]]:
    well_rows = []
    mis_rows = []

    for sd in seeds:
        twin, y_std, x, s, o, u0, T_tot, H = d82sim._fit_d0_twin(dyn_scale=1.0, obs_scale=1.0, seed=sd)
        n_blocks = (T_tot - (u0 + 1)) // H

        # Part A: Well-specified stream
        b_pure = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
        b_cons = b_pure.copy()
        eng_cons = ConsistentMismatchAssimilator(twin)
        alphas_m, alphas_c, var_ratios, nis_m_c, cov_c = [], [], [], [], []
        for k in range(n_blocks):
            sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
            _, mom_p = twin.predict_block(b_pure)
            _, mom_c = eng_cons.predict_block(b_cons)
            var_ratios.append(float(np.mean(mom_c["y_var_diag"]) / max(float(np.mean(mom_p["y_var_diag"])), 1e-12)))
            std_c = np.sqrt(np.maximum(mom_c["y_var_diag"], 1e-10))
            cov_c.append(float(np.mean(np.abs(y_std[sl] - mom_c["y_mean"]) <= 1.6448536 * std_c)))
            b_pure, _ = twin.assimilate_block(b_pure, y_std[sl])
            b_cons, inf_c = eng_cons.assimilate_block(b_cons, y_std[sl])
            alphas_m.append(float(inf_c["alpha_macro_used"]))
            alphas_c.append(float(inf_c["alpha_ch_used"]))
            nis_m_c.append(float(inf_c["nis_macro"]))
        well_rows.append({
            "mean_alpha_macro": float(np.mean(alphas_m)),
            "median_alpha_macro": float(np.median(alphas_m)),
            "mean_alpha_ch": float(np.mean(alphas_c)),
            "median_alpha_ch": float(np.median(alphas_c)),
            "mean_var_ratio_vs_pure": float(np.mean(var_ratios)),
            "mean_cov90": float(np.mean(cov_c)),
            "mean_nis_macro": float(np.mean(nis_m_c)),
        })

        # Part B: Misspecified stream (nonlinear distortion + regime oscillation after block 3)
        y_mis = y_std.copy()
        y_mis[u0 + 1 :] = 1.15 * y_mis[u0 + 1 :] + 0.65 * np.tanh(1.5 * y_mis[u0 + 1 :]) - 0.45 * np.sin(1.4 * y_mis[u0 + 1 :])
        shift_vec = np.linspace(-1.0, 1.0, y_std.shape[1])[None, :]
        t_rel = np.arange(T_tot - (u0 + 1 + 3 * H), dtype=np.float64)[:, None]
        y_mis[u0 + 1 + 3 * H :] += 1.5 * shift_vec * np.cos(0.20 * t_rel)

        bp = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
        bc = bp.copy()
        eng_mis = ConsistentMismatchAssimilator(twin)
        p_cov, c_cov, p_nis, c_nis, m_am, m_ac, m_tr_m, m_tr_c, psd_ok = [], [], [], [], [], [], [], [], True
        for k in range(n_blocks):
            sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
            _, mp = twin.predict_block(bp)
            _, mc = eng_mis.predict_block(bc)
            if k >= 5:
                p_cov.append(float(np.mean(np.abs(y_mis[sl] - mp["y_mean"]) <= 1.6448536 * np.sqrt(np.maximum(mp["y_var_diag"], 1e-10)))))
                c_cov.append(float(np.mean(np.abs(y_mis[sl] - mc["y_mean"]) <= 1.6448536 * np.sqrt(np.maximum(mc["y_var_diag"], 1e-10)))))
            bp, ip = twin.assimilate_block(bp, y_mis[sl])
            bc, ic = eng_mis.assimilate_block(bc, y_mis[sl])
            if k >= 5:
                p_nis.append(float(ip["nis_macro"]))
                c_nis.append(float(ic["nis_macro"]))
                m_am.append(float(ic["alpha_macro_used"]))
                m_ac.append(float(ic["alpha_ch_used"]))
                m_tr_m.append(float(ic["mismatch_trace_ratio_macro"]))
                m_tr_c.append(float(ic["mismatch_trace_ratio_ch"]))
                psd_ok = psd_ok and bool(ic["delta_Q_macro_psd"]) and bool(ic["delta_Q_ch_psd"])
        mis_rows.append({
            "pure_cov90": float(np.mean(p_cov)),
            "consistent_cov90": float(np.mean(c_cov)),
            "pure_nis_macro": float(np.mean(p_nis)),
            "consistent_nis_macro": float(np.mean(c_nis)),
            "mean_alpha_macro": float(np.mean(m_am)),
            "mean_alpha_ch": float(np.mean(m_ac)),
            "mismatch_trace_ratio_macro": float(np.mean(m_tr_m)),
            "mismatch_trace_ratio_ch": float(np.mean(m_tr_c)),
            "all_delta_q_psd": psd_ok,
        })

    well_sum = {k: float(np.mean([r[k] for r in well_rows])) for k in well_rows[0]}
    mis_sum = {
        **{k: float(np.mean([r[k] for r in mis_rows])) for k in mis_rows[0] if k != "all_delta_q_psd"},
        "all_delta_q_psd": bool(all(r["all_delta_q_psd"] for r in mis_rows)),
    }
    return well_sum, mis_sum


def run_dev41_consistency_part(seed: int = 20261206) -> dict[str, Any]:
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 dev records, got {total_recs}")

    by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}
    max_open_loop_diff = 0.0

    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
            dt = float(p["dt"])
            H = int(rec.get("H_step", d2.h6_core.H))
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            rec_seed = seed + idx

            integ_old = IntegratedMAGIDGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=dt, step_frames=H, seed=rec_seed,
            )
            integ_aniso = AnisotropicMacroCalibrator().calibrate_clone(
                integ_old, p["y_std"], p["x"], p["s"], p["o"], fit_end=fe, cal_end=ce, seed=rec_seed,
            )

            t_base = MAGIDDigitalTwin(integ_old)
            t_aniso = MAGIDDigitalTwin(integ_aniso)
            t_dec = DecoupledFilterAssimilator(MAGIDDigitalTwin(integ_aniso), filter_base_twin=t_base)
            t_con_twin = MAGIDDigitalTwin(integ_aniso)
            q_snap, dz_snap, ep_snap, nu_snap = t_con_twin.Q_macro.copy(), t_con_twin.d_zeta.copy(), t_con_twin.eps_var_tot.copy(), t_con_twin.nu_var.copy()
            t_con = ConsistentMismatchAssimilator(t_con_twin, ref_base_twin=t_base)

            y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
            u0 = max(ts, H)
            avail = (te - (u0 + 1)) // H
            obs_mask, _ = d81._schedule_masks(avail, "blackout_60s")
            n_blocks = int(obs_mask.size)

            b0 = t_base.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            ba0 = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            states = {"D8_0_Static": b0, "D8_2_Aniso_Static": ba0, "D8_5_Decoupled_NIS": ba0.copy(), "D8_6_Consistent_Mismatch": ba0.copy()}
            engines = {"D8_0_Static": t_base, "D8_2_Aniso_Static": t_aniso, "D8_5_Decoupled_NIS": t_dec, "D8_6_Consistent_Mismatch": t_con}
            rows: dict[str, list[dict[str, float]]] = {k: [] for k in states}

            for k in range(n_blocks):
                sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
                y_blk = y_std[sl]
                is_obs = bool(obs_mask[k])
                for aname, eng in engines.items():
                    b_cur = states[aname]
                    _, mom = eng.predict_block(b_cur)
                    std_a = np.sqrt(np.maximum(mom["y_var_diag"], 1e-10))
                    rmse = float(np.sqrt(np.mean((mom["y_mean"] - y_blk) ** 2)))
                    cov90 = float(np.mean(np.abs(y_blk - mom["y_mean"]) <= 1.6448536 * std_a))
                    b_nxt, info = eng.assimilate_block(b_cur, y_blk if is_obs else None)
                    rows[aname].append({
                        "rmse": rmse,
                        "cov90": cov90,
                        "nis_macro": float(info["nis_macro"]) if info.get("nis_macro") is not None else float("nan"),
                        "nis_channel": float(info["nis_channel"]) if info.get("nis_channel") is not None else float("nan"),
                        "alpha_macro": float(info.get("alpha_macro_used", 0.0)),
                        "alpha_ch": float(info.get("alpha_ch_used", 0.0)),
                        "tr_m": float(info.get("mismatch_trace_ratio_macro", 0.0)),
                        "tr_c": float(info.get("mismatch_trace_ratio_ch", 0.0)),
                    })
                    states[aname] = b_nxt

            diff_rec = max(
                float(np.max(np.abs(t_con_twin.Q_macro - q_snap))),
                float(np.max(np.abs(t_con_twin.d_zeta - dz_snap))),
                float(np.max(np.abs(t_con_twin.eps_var_tot - ep_snap))),
                float(np.max(np.abs(t_con_twin.nu_var - nu_snap))),
            )
            max_open_loop_diff = max(max_open_loop_diff, diff_rec)

            blk_idx = np.flatnonzero(~obs_mask)
            after_rec1 = min(int(blk_idx[-1]) + 2, n_blocks - 1)
            rec_sl = slice(after_rec1, n_blocks)
            rec_out = {}
            for aname, rlist in rows.items():
                rr = rlist[rec_sl]
                br = [rlist[i] for i in blk_idx]
                nis_m = [r["nis_macro"] for r in rr if np.isfinite(r["nis_macro"])]
                nis_c = [r["nis_channel"] for r in rr if np.isfinite(r["nis_channel"])]
                rec_out[aname] = {
                    "blackout_cov90": float(np.mean([r["cov90"] for r in br])),
                    "recovery_steady_rmse": float(np.mean([r["rmse"] for r in rr])),
                    "recovery_steady_cov90": float(np.mean([r["cov90"] for r in rr])),
                    "recovery_steady_nis": float(np.mean(nis_m)) if nis_m else float("nan"),
                    "recovery_steady_nis_ch": float(np.mean(nis_c)) if nis_c else float("nan"),
                    "mean_alpha_macro": float(np.mean([r["alpha_macro"] for r in rr])),
                    "mean_alpha_ch": float(np.mean([r["alpha_ch"] for r in rr])),
                    "mismatch_trace_ratio_macro": float(np.mean([r["tr_m"] for r in rr])),
                    "mismatch_trace_ratio_ch": float(np.mean([r["tr_c"] for r in rr])),
                }
            by_cohort[cname].append(rec_out)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        arms = list(rows[0].keys())
        keys = list(rows[0][arms[0]].keys())
        return {ar: {mk: float(np.mean([r[ar][mk] for r in rows])) for mk in keys} for ar in arms}

    all_rows = [r for v in by_cohort.values() for r in v]
    return {
        "max_open_loop_diff": max_open_loop_diff,
        "summary": {**{c: _agg(v) for c, v in by_cohort.items()}, "ALL_41": _agg(all_rows)},
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    well_d0, mis_d0 = run_d0_consistency_parts()
    print(f"[D8.6-D0] Well-specified median alpha_m={well_d0['median_alpha_macro']:.3f} alpha_c={well_d0['median_alpha_ch']:.3f} | Misspec cov90 {mis_d0['pure_cov90']:.3f}->{mis_d0['consistent_cov90']:.3f}", flush=True)

    dev = run_dev41_consistency_part(seed=seed)
    a41 = dev["summary"]["ALL_41"]
    v22 = dev["summary"]["HF_Venkatachalam2024"]
    print(f"[D8.6-Dev41] ALL_41 Consistent Cov90={a41['D8_6_Consistent_Mismatch']['recovery_steady_cov90']:.4f} NIS_ch={a41['D8_6_Consistent_Mismatch']['recovery_steady_nis_ch']:.3f}", flush=True)

    c_a = a41["D8_6_Consistent_Mismatch"]
    c_v = v22["D8_6_Consistent_Mismatch"]
    gates = {
        "well_specified_d0_zero_degeneracy": bool(
            well_d0["median_alpha_macro"] <= 0.05
            and well_d0["median_alpha_ch"] <= 0.05
            and 0.95 <= well_d0["mean_var_ratio_vs_pure"] <= 1.05
        ),
        "misspecified_d0_activates_psd_mismatch": bool(
            mis_d0["all_delta_q_psd"]
            and mis_d0["mean_alpha_macro"] > 0.10
            and mis_d0["mean_alpha_ch"] > 0.10
            and mis_d0["consistent_cov90"] > mis_d0["pure_cov90"]
            and mis_d0["consistent_nis_macro"] < mis_d0["pure_nis_macro"]
        ),
        "dev41_open_loop_params_immutable": bool(dev["max_open_loop_diff"] == 0.0),
        "dev41_consistent_matches_decoupled_cov90_and_rmse": bool(
            c_a["recovery_steady_cov90"] > a41["D8_2_Aniso_Static"]["recovery_steady_cov90"]
            and c_a["recovery_steady_cov90"] > a41["D8_0_Static"]["recovery_steady_cov90"]
            and c_a["recovery_steady_cov90"] >= a41["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] - 0.015
            and c_a["recovery_steady_nis_ch"] < a41["D8_2_Aniso_Static"]["recovery_steady_nis_ch"]
            and c_a["recovery_steady_nis_ch"] < a41["D8_0_Static"]["recovery_steady_nis_ch"]
            and c_a["recovery_steady_rmse"] <= 1.005 * a41["D8_0_Static"]["recovery_steady_rmse"]
        ),
        "dev41_separates_mismatch_above_well_specified_d0": bool(
            c_a["mismatch_trace_ratio_ch"] > 2.0 * max(well_d0["mean_alpha_ch"], 0.05)
        ),
        "venkat_steady_cov90_and_nis_fixed": bool(
            c_v["recovery_steady_cov90"] > 0.80 and c_v["recovery_steady_nis_ch"] < 3.0
        ),
    }

    payload = {
        "schema": "magi_d.d8_6_generative_filter_consistency.v1",
        "firewall": "strict_dev_41_plus_controlled_d0",
        "elapsed_s": float(time.perf_counter() - t0),
        "part_a_well_specified_d0": well_d0,
        "part_b_misspecified_d0": mis_d0,
        "part_c_dev41": dev,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8.6 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))

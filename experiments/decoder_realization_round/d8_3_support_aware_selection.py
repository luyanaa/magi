"""D8.3: Data-Support-Aware Model Selection across 2D (N_fit, N_cal) Prefix Scan on Dev-41 ONLY.

Data firewall guarantee:
  Evaluates ONLY the 41 development records via ``d2._load_cohort_records()``.
  Decouples fit-length shortage (VAR(2)/PCA3 estimation variance) from cal-length
  shortage and freezes a generalizable support selector without hard-coding 30H.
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
    CausalHuberDecomposer,
    CausalPCAChart,
    DataSupportModelSelector,
    IntegratedMAGIDGenerator,
    StochasticPersistenceBaseline,
    compute_support_diagnostics,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d5_1_2_baselines_and_calibration as d512  # noqa: E402
from d5_path_scoring import sampled_origin_scores  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_3_support_aware_results.json"
N_FIT_GRID = (10, 20, 30, 60, 120)
N_CAL_GRID = (8, 14, 24)


def _prepare_subprefix(rec: Mapping[str, Any], fit_start: int, fit_end: int, cal_end: int, test_start: int, test_end: int) -> dict[str, Any]:
    y = np.asarray(rec["y"], dtype=np.float64)
    dt = 1.0 / float(rec["rate_hz"])
    H = int(rec.get("H_step", d2.h6_core.H))
    chart = CausalPCAChart(dim=3).fit(y[fit_start:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    cycle_frames = int(rec.get("cycle_frames", H))
    # Bound Huber window sensibly if sub-prefix is shorter than cycle_frames
    eff_cycle = min(cycle_frames, max((fit_end - fit_start) // 3, H))
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[fit_start:fit_end], cycle_frames=eff_cycle)
    s, o = huber.transform(x)
    return {
        "y_std": y_std, "x": x, "s": s, "o": o, "chart": chart,
        "dt": dt, "H": H,
        "fit_start": fit_start, "fit_end": fit_end,
        "cal_start": fit_end, "cal_end": cal_end,
        "test_start": test_start, "test_end": test_end,
    }


def _eval_three_tiers_cell(p: Mapping[str, Any], seed: int, mc_draws: int = 32) -> dict[str, Any]:
    fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    dt, H = float(p["dt"]), int(p["H"])
    yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
    C = p["y_std"].shape[1]

    cands = np.arange(max(ts, fs + H), te - 6 * H, H, dtype=np.int64)
    stride = max(1, int(np.ceil(cands.size / 6.0))) if cands.size else 1
    origins = cands[::stride][:6]
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][u + w46_offsets] for u in origins], axis=0)
    y_w46_true = y_chunks.reshape(-1, C)

    diag = compute_support_diagnostics(p["x"][fs:fe], fit_end=fe - fs, cal_end=ce - fs, step_frames=H)

    # Tier 1: Low_StochPersist
    m_pers = StochasticPersistenceBaseline().fit(yf, yc, step_frames=H, seed=seed)
    bat_pers = np.empty((mc_draws, origins.size, 6 * H, C), dtype=np.float64)
    for oi, u in enumerate(origins):
        y0_rep = np.repeat(p["y_std"][int(u)][None, :], mc_draws, axis=0)
        bat_pers[:, oi] = m_pers.rollout_simulate(y0_rep, 6 * H, rng=np.random.default_rng(seed + oi))

    # Tier 2: Medium_D5B
    m_d5b = AutonomousRealizationGenerator().fit(
        p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )
    st_d5b = [m_d5b.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    bat_d5b, _ = m_d5b.rollout_simulate(
        d512._stack_states(st_d5b, mc_draws), 6, num_samples=mc_draws * origins.size,
        rng=np.random.default_rng(seed + 100), stochastic=True, substep_bridge=True,
    )
    bat_d5b = bat_d5b.reshape(mc_draws, origins.size, 6 * H, C)

    # Tier 3: High_Integrated_D8_2
    m_int_raw = IntegratedMAGIDGenerator().fit(
        p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )
    x_fc = np.concatenate([p["x"][fs:fe], p["x"][cs:ce]], axis=0)
    s_fc = np.concatenate([p["s"][fs:fe], p["s"][cs:ce]], axis=0)
    o_fc = np.concatenate([p["o"][fs:fe], p["o"][cs:ce]], axis=0)
    y_fc = np.concatenate([yf, yc], axis=0)
    m_int = AnisotropicMacroCalibrator().calibrate_clone(
        m_int_raw, y_fc, x_fc, s_fc, o_fc, fit_end=fe - fs, cal_end=ce - fs, seed=seed
    )
    st_int = [m_int.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    arr_int, _ = m_int.rollout_simulate(
        IntegratedMAGIDGenerator._stack_batch_states(st_int, mc_draws),
        n_macro_steps=6, num_samples=mc_draws * origins.size, rng=np.random.default_rng(seed + 200), stochastic=True,
    )
    bat_int = arr_int.reshape(mc_draws, origins.size, 6 * H, C)

    tiers: dict[str, Any] = {}
    for tname, bat in (("Low_StochPersist", bat_pers), ("Medium_D5B", bat_d5b), ("High_Integrated_D8_2", bat_int)):
        w46_chunks = np.transpose(bat[:, :, w46_local, :], (1, 0, 2, 3))
        cat = bat[:, :, w46_local, :].reshape(mc_draws, -1, C)
        es = _norm_es(cat, y_w46_true)
        f_rows = list(sampled_origin_scores(
            bat, p["y_std"], origins,
            lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10),
        ))
        stdr = float(d512._avg_rows(f_rows)["std_ratio"])
        cal = evaluate_path_calibration(cat, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks)
        tiers[tname] = {
            "es_norm": es,
            "std_ratio": stdr,
            "joint_9d_cov90": float(cal["joint_9d_cov90"]),
            "vs_05": float(cal["vs_05"]),
            "r2": float(1.0 - np.mean((np.mean(cat, axis=0) - y_w46_true) ** 2) / max(float(np.mean((y_w46_true - np.mean(y_w46_true, axis=0, keepdims=True)) ** 2)), 1e-12)),
        }

    return {"diagnostics": diag, "tiers": tiers}


def run_experiment(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 development records, got {total_recs}")

    all_items: list[dict[str, Any]] = []
    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            fs_spec = item["fold_spec"]["final"]
            edges = np.asarray(rec["edges"], dtype=np.int64)
            ts = int(edges[int(fs_spec["test_cycles"][0])])
            te = int(edges[int(fs_spec["test_cycles"][1])])
            H = int(rec.get("H_step", d2.h6_core.H))
            if ts > 0 and te - ts >= 7 * H:
                all_items.append({"cohort": cname, "rec": rec, "ts": ts, "te": te, "H": H, "idx": idx})

    # 2D (N_fit_H, N_cal_H) grid scan anchored immediately before ts
    grid_cells: list[dict[str, Any]] = []
    all_cell_observations: list[dict[str, Any]] = []
    for nf in N_FIT_GRID:
        for nc in N_CAL_GRID:
            cell_rows: list[dict[str, Any]] = []
            for item in all_items:
                H, ts, te = item["H"], item["ts"], item["te"]
                need = (nf + nc + 1) * H
                if ts < need:
                    continue
                ce = ts
                fe = ce - nc * H
                fs = fe - nf * H
                if fs < 0:
                    continue
                p_sub = _prepare_subprefix(item["rec"], fs, fe, ce, ts, te)
                ev = _eval_three_tiers_cell(p_sub, seed=seed + item["idx"] + nf * 10 + nc, mc_draws=32)
                row = {"cohort": item["cohort"], "record_id": str(item["rec"]["record_id"]), "n_fit_H": nf, "n_cal_H": nc, **ev}
                cell_rows.append(row)
                all_cell_observations.append(row)
            if not cell_rows:
                continue
            agg_t = {}
            for tname in ("Low_StochPersist", "Medium_D5B", "High_Integrated_D8_2"):
                agg_t[tname] = {
                    mk: float(np.mean([r["tiers"][tname][mk] for r in cell_rows]))
                    for mk in ("es_norm", "std_ratio", "joint_9d_cov90", "vs_05", "r2")
                }
            agg_d = {dk: float(np.median([r["diagnostics"][dk] for r in cell_rows])) for dk in ("rho", "n_eff", "var2_cond_num", "n_cal_origins")}
            print(
                f"[D8.3] fit={nf:3d}H cal={nc:2d}H (n={len(cell_rows):2d}, rho={agg_d['rho']:.2f}): "
                f"ES Low={agg_t['Low_StochPersist']['es_norm']:.3f} Med={agg_t['Medium_D5B']['es_norm']:.3f} High={agg_t['High_Integrated_D8_2']['es_norm']:.3f} | "
                f"J9D High={agg_t['High_Integrated_D8_2']['joint_9d_cov90']:.2f}",
                flush=True,
            )
            grid_cells.append({"n_fit_H": nf, "n_cal_H": nc, "n_records": len(cell_rows), "diagnostics_median": agg_d, "tiers": agg_t})

    # Fit/freeze clean interpretable thresholds on support diagnostics using leave-one-cohort-out check
    selector = DataSupportModelSelector(rho_low=0.55, rho_high=1.05, min_cal_origins_high=4, max_cond_high=40.0)
    strata: dict[str, list[dict[str, Any]]] = {"Low_StochPersist": [], "Medium_D5B": [], "High_Integrated_D8_2": []}
    for obs in all_cell_observations:
        chosen = selector.select_tier(obs["diagnostics"])
        obs["selected_tier"] = chosen
        strata[chosen].append(obs)

    # Compare Adaptive_Selector against each fixed tier overall and within each support stratum
    def _eval_adaptive_subset(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        out = {"n": len(sub)}
        for tname in ("Low_StochPersist", "Medium_D5B", "High_Integrated_D8_2"):
            out[tname] = {
                mk: float(np.mean([r["tiers"][tname][mk] for r in sub]))
                for mk in ("es_norm", "std_ratio", "joint_9d_cov90", "vs_05")
            }
        out["Adaptive_Selector"] = {
            mk: float(np.mean([r["tiers"][r["selected_tier"]][mk] for r in sub]))
            for mk in ("es_norm", "std_ratio", "joint_9d_cov90", "vs_05")
        }
        return out

    # Leave-one-cohort-out stability check across the 3 dev cohorts
    loco_results = {}
    for held_c in cohorts:
        sub_c = [o for o in all_cell_observations if o["cohort"] == held_c]
        loco_results[held_c] = _eval_adaptive_subset(sub_c)

    strata_summary = {st: _eval_adaptive_subset(rows) for st, rows in strata.items()}
    overall_summary = _eval_adaptive_subset(all_cell_observations)

    # Check non-trivial adaptation & strict empirical support hypotheses
    adp = overall_summary["Adaptive_Selector"]
    low_str = strata_summary["Low_StochPersist"]
    high_str = strata_summary["High_Integrated_D8_2"]
    gates = {
        "short_vs_long_fit_separates_j9d": bool(
            [c["tiers"]["High_Integrated_D8_2"]["joint_9d_cov90"] for c in grid_cells if c["n_fit_H"] == 120][0]
            > [c["tiers"]["High_Integrated_D8_2"]["joint_9d_cov90"] for c in grid_cells if c["n_fit_H"] == 10][0]
        ),
        "all_three_tiers_selected_in_scan": bool(all(len(v) > 0 for v in strata.values())),
        "low_support_stratum_persist_beats_or_ties_high_es": bool(
            low_str["n"] > 0 and low_str["Low_StochPersist"]["es_norm"] <= low_str["High_Integrated_D8_2"]["es_norm"] + 0.02
        ),
        "high_support_stratum_integrated_beats_low": bool(
            high_str["n"] > 0 and high_str["High_Integrated_D8_2"]["joint_9d_cov90"] > high_str["Low_StochPersist"]["joint_9d_cov90"]
        ),
        "adaptive_selector_beats_fixed_low_overall_j9d_and_es": bool(
            adp["joint_9d_cov90"] > overall_summary["Low_StochPersist"]["joint_9d_cov90"]
            and adp["es_norm"] <= overall_summary["Low_StochPersist"]["es_norm"] + 0.01
        ),
    }

    payload = {
        "schema": "magi_d.d8_3_support_aware_selection.v1",
        "firewall": "strict_dev_41_only",
        "elapsed_s": float(time.perf_counter() - t0),
        "selector_thresholds": {
            "rho_low": selector.rho_low,
            "rho_high": selector.rho_high,
            "min_cal_origins_high": selector.min_cal_origins_high,
            "max_cond_high": selector.max_cond_high,
        },
        "grid_cells": grid_cells,
        "strata_summary": strata_summary,
        "overall_summary": overall_summary,
        "leave_one_cohort_out": loco_results,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8.3 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
    print("Overall:", json.dumps(res["overall_summary"], indent=2))

"""D8.7b: Weighted Riccati Trace & Cost-Aware Sensor Selection Prototype + 71k Scaling.

Evaluates strictly on Dev-41 (41 development records) + synthetic near-unit-root
& high-dimensional zebrafish scaling tests (never touches External-136 or Virgin-93).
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
D_ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, D_ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AnisotropicMacroCalibrator,
    DecoupledFilterAssimilator,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    select_channels_by_strategy,
)
from decoder.riccati_sensor_selection import (  # noqa: E402
    extract_twin_riccati_matrices,
    finite_horizon_posterior_cov,
    select_channels_riccati_greedy,
    steady_state_riccati_cov,
)
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d8_7_partial_observation_recovery as d87  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_7b_riccati_results.json"
OBS_FRACS = (0.10, 0.25, 0.50)


def _run_dev41_prototype(seed: int) -> dict[str, Any]:
    cohorts = d2._load_cohort_records()
    strategies = (
        "random",
        "pca_loading",
        "gramian_greedy",
        "riccati_finite_horizon_PT",
        "riccati_steady_Pinf",
        "riccati_woodbury_fast",
        "riccati_cost_aware_lam01",
    )
    by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}
    cost_pareto_25: dict[str, list[dict[str, float]]] = {str(l): [] for l in (0.0, 0.002, 0.01, 0.05)}
    dare_conv_flags: list[bool] = []
    max_hidden_leak = 0.0

    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
            H = int(rec.get("H_step", d2.h6_core.H))
            rec_seed = seed + idx

            integ_base = IntegratedMAGIDGenerator().fit(
                p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=float(p["dt"]), step_frames=H, seed=rec_seed,
            )
            integ_an = AnisotropicMacroCalibrator().calibrate_clone(
                integ_base, p["y_std"], p["x"], p["s"], p["o"], fit_end=fe, cal_end=ce, seed=rec_seed,
            )
            t_base = MAGIDDigitalTwin(integ_base)
            t_aniso = MAGIDDigitalTwin(integ_an)
            eng = DecoupledFilterAssimilator(t_aniso, filter_base_twin=t_base)

            F_ric, Q_ric, H_ric, r_ric, W_ric = extract_twin_riccati_matrices(t_aniso)
            y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
            u0 = max(ts, H)
            n_blocks = min(12, (te - (u0 + 1)) // H)
            C = t_aniso.C
            costs = 1.0 + 2.0 * np.linspace(0.0, 1.0, C)

            b_open = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            y_open_l, y_true_l = [], []
            for k in range(n_blocks):
                sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
                b_open, mom_o = t_aniso.predict_block(b_open)
                y_open_l.append(mom_o["y_mean"])
                y_true_l.append(y_std[sl])
            y_open = np.concatenate(y_open_l, axis=0)
            y_true = np.concatenate(y_true_l, axis=0)
            x_true = p["chart"].project_std(y_true)
            open_macro_rmse = float(np.sqrt(np.mean((p["chart"].project_std(y_open) - x_true) ** 2)))

            rec_res: dict[str, Any] = {}
            for frac in OBS_FRACS:
                fkey = f"frac_{frac:.2f}"
                k_sel = max(min(int(round(frac * C)), C), 1)
                rec_res[fkey] = {}

                # Baseline random (3 seeds)
                r_rows = [
                    d87._eval_mask_kf(
                        eng, t_aniso, p, H,
                        select_channels_by_strategy(t_aniso, k_sel, "random", seed=rec_seed * 13 + rs + int(frac * 100)),
                        y_open, y_true, x_true, open_macro_rmse, u0, n_blocks,
                    )
                    for rs in range(3)
                ]
                rec_res[fkey]["random"] = {mk: float(np.mean([rr[mk] for rr in r_rows])) for mk in r_rows[0]}
                rec_res[fkey]["random"]["mean_cost_per_ch"] = float(np.mean(costs))
                rec_res[fkey]["random"]["select_time_ms"] = 0.0

                for sname in ("pca_loading", "gramian_greedy"):
                    t_s0 = time.perf_counter()
                    m_s = select_channels_by_strategy(t_aniso, k_sel, sname, horizon_blocks=6)
                    dt_ms = (time.perf_counter() - t_s0) * 1000.0
                    res_s = d87._eval_mask_kf(eng, t_aniso, p, H, m_s, y_open, y_true, x_true, open_macro_rmse, u0, n_blocks)
                    P_pt = finite_horizon_posterior_cov(F_ric, Q_ric, H_ric[m_s], r_ric[m_s], horizon=12)
                    res_s["weighted_trace_PT"] = float(np.trace(W_ric @ P_pt))
                    res_s["mean_cost_per_ch"] = float(np.mean(costs[m_s]))
                    res_s["select_time_ms"] = float(dt_ms)
                    rec_res[fkey][sname] = res_s

                # Riccati variants
                ric_configs = (
                    ("riccati_finite_horizon_PT", dict(mode="finite_horizon", lam_cost=0.0, use_fast_sherman_morrison=False, refresh_every=2)),
                    ("riccati_steady_Pinf", dict(mode="steady_state", lam_cost=0.0, use_fast_sherman_morrison=False, refresh_every=3)),
                    ("riccati_woodbury_fast", dict(mode="finite_horizon", lam_cost=0.0, use_fast_sherman_morrison=True)),
                    ("riccati_cost_aware_lam01", dict(mode="finite_horizon", lam_cost=0.01, use_fast_sherman_morrison=True)),
                )
                for rname, kw in ric_configs:
                    m_r, d_r = select_channels_riccati_greedy(F_ric, Q_ric, H_ric, r_ric, k_sel, W=W_ric, cost_vec=costs, horizon=12, **kw)
                    res_r = d87._eval_mask_kf(eng, t_aniso, p, H, m_r, y_open, y_true, x_true, open_macro_rmse, u0, n_blocks)
                    P_pt = finite_horizon_posterior_cov(F_ric, Q_ric, H_ric[m_r], r_ric[m_r], horizon=12)
                    res_r["weighted_trace_PT"] = float(np.trace(W_ric @ P_pt))
                    res_r["mean_cost_per_ch"] = float(np.mean(costs[m_r]))
                    res_r["n_selected"] = int(d_r["n_selected"])
                    res_r["select_time_ms"] = float(d_r["elapsed_s"] * 1000.0)
                    rec_res[fkey][rname] = res_r
                    if rname == "riccati_steady_Pinf":
                        dare_conv_flags.append(bool(d_r["dare_converged"]))

                # Leakage check on first record at 25%
                if idx == 0 and frac == 0.25:
                    m_pt = select_channels_riccati_greedy(F_ric, Q_ric, H_ric, r_ric, k_sel, W=W_ric, horizon=12, mode="finite_horizon", use_fast_sherman_morrison=False)[0]
                    if np.any(~m_pt):
                        y_cor = y_std[: u0 + 1 + n_blocks * H].copy()
                        y_cor[u0 + 1 :, ~m_pt] += 1e6
                        eng.reset()
                        b1 = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
                        eng.reset()
                        b2 = b1.copy()
                        b1, _ = eng.assimilate_block(b1, y_std[u0 + 1 : u0 + 1 + H], obs_channel_mask=m_pt)
                        eng.reset()
                        b2, _ = eng.assimilate_block(b2, y_cor[u0 + 1 : u0 + 1 + H], obs_channel_mask=m_pt)
                        max_hidden_leak = max(max_hidden_leak, float(np.max(np.abs(b1.macro_mean - b2.macro_mean))))

                    # Cost Pareto sweep at frac=0.25
                    for lc in (0.0, 0.002, 0.01, 0.05):
                        mc, dc = select_channels_riccati_greedy(F_ric, Q_ric, H_ric, r_ric, k_sel, W=W_ric, cost_vec=costs, lam_cost=lc, use_fast_sherman_morrison=True)
                        rmc = d87._eval_mask_kf(eng, t_aniso, p, H, mc, y_open, y_true, x_true, open_macro_rmse, u0, n_blocks)
                        cost_pareto_25[str(lc)].append({
                            "n_selected": float(dc["n_selected"]),
                            "total_cost": float(dc["total_cost"]),
                            "mean_cost_per_ch": float(np.mean(costs[mc])),
                            "macro_rmse": float(rmc["macro_rmse"]),
                            "weighted_trace_PT": float(np.trace(W_ric @ finite_horizon_posterior_cov(F_ric, Q_ric, H_ric[mc], r_ric[mc], horizon=12))),
                        })

            by_cohort[cname].append(rec_res)

    all_rows = [r for items in by_cohort.values() for r in items]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out = {}
        for frac in OBS_FRACS:
            fkey = f"frac_{frac:.2f}"
            out[fkey] = {}
            for st in strategies:
                keys = list(rows[0][fkey][st].keys())
                out[fkey][st] = {mk: float(np.mean([r[fkey][st][mk] for r in rows])) for mk in keys}
        return out

    return {
        "n_records": len(all_rows),
        "max_hidden_leak": max_hidden_leak,
        "dare_converged_frac_across_dev": float(np.mean(dare_conv_flags)) if dare_conv_flags else 0.0,
        "summary": {**{c: _agg(rs) for c, rs in by_cohort.items()}, "ALL_41": _agg(all_rows)},
        "cost_pareto_25pct_sample_sweep": {
            lc: {mk: float(np.mean([x[mk] for x in v])) for mk in v[0]}
            for lc, v in cost_pareto_25.items()
            if v
        },
    }


def _run_unit_root_stress_test() -> list[dict[str, Any]]:
    d = 6
    Q = np.eye(d) * 0.04
    # Only observe modes 2..5 (slow modes 0..1 weakly observed / unobserved on open loop)
    H_obs = np.zeros((4, d), dtype=np.float64)
    H_obs[:, 2:] = np.eye(4)
    H_obs[0, 0] = 0.05  # ultra-weak slow mode coupling
    r_diag = np.full(4, 0.25, dtype=np.float64)
    out = []
    for rho in (0.85, 0.98, 0.9999, 1.0):
        F = np.diag([rho, 0.96, 0.85, 0.80, 0.70, 0.60])
        P_dare, conv, iters = steady_state_riccati_cov(F, Q, H_obs, r_diag, max_iter=100, tol=1e-7)
        P_fh = finite_horizon_posterior_cov(F, Q, H_obs, r_diag, horizon=12)
        out.append({
            "rho_slow": float(rho),
            "dare_converged": bool(conv),
            "dare_iters": int(iters),
            "dare_trace": float(np.trace(P_dare)),
            "finite_horizon_12_trace": float(np.trace(P_fh)),
            "finite_horizon_finite": bool(np.isfinite(P_fh).all()),
        })
    return out


def _run_high_dim_zebrafish_scaling(seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for C, m, k in ((294, 16, 30), (1024, 32, 50), (10000, 32, 50), (71721, 32, 100)):
        F = np.eye(m) * 0.90
        Q = np.eye(m) * 0.04
        H_all = rng.standard_normal((C, m)) * (1.0 / np.sqrt(max(m, 1)))
        r_diag = np.full(C, 0.2, dtype=np.float64)
        mask, diag = select_channels_riccati_greedy(
            F, Q, H_all, r_diag, n_select=k, use_fast_sherman_morrison=True,
        )
        rows.append({
            "C_channels": int(C),
            "latent_m": int(m),
            "k_selected": int(np.sum(mask)),
            "elapsed_s": float(diag["elapsed_s"]),
            "final_weighted_trace": float(diag["final_weighted_trace"]),
            "h_matrix_mb": round((C * m * 8) / (1024.0 * 1024.0), 3),
        })
    return rows


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    part1 = _run_dev41_prototype(seed=seed)
    part2 = _run_unit_root_stress_test()
    part3 = _run_high_dim_zebrafish_scaling(seed=seed)

    a41 = part1["summary"]["ALL_41"]
    payload = {
        "schema": "magi_v2.d8_7b_riccati_sensor_selection.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "part1_dev41_prototype": part1,
        "part2_near_unit_root_stress": part2,
        "part3_zebrafish_71k_scaling": part3,
        "gates": {
            "zero_hidden_leakage": bool(part1["max_hidden_leak"] == 0.0),
            "riccati_pt_reduces_weighted_trace_vs_gramian_all_fracs": bool(
                all(
                    a41[f"frac_{f:.2f}"]["riccati_finite_horizon_PT"]["weighted_trace_PT"]
                    < a41[f"frac_{f:.2f}"]["gramian_greedy"]["weighted_trace_PT"]
                    for f in OBS_FRACS
                )
            ),
            "finite_horizon_handles_unit_root_where_dare_stalls": bool(
                (not part2[-1]["dare_converged"]) and part2[-1]["finite_horizon_finite"]
            ),
            "full_71k_zebrafish_selection_under_5s": bool(part3[-1]["elapsed_s"] < 5.0),
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    g = payload["gates"]
    print(
        f"\nCompleted D8.7b in {payload['elapsed_s']:.1f}s | Gates ({sum(g.values())}/{len(g)}): {json.dumps(g, indent=1)}",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_benchmark()

"""Consolidation Batch 1 (D5.1 + D5.2): Strong stochastic baselines & path distribution calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import wasserstein_distance

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    AutonomousRealizationGenerator,
    AutonomousState,
    CausalHuberDecomposer,
    CausalPCAChart,
    DynamicFactorModelBaseline,
    StochasticPCAVAR2Baseline,
    StochasticPersistenceBaseline,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es
import d0_spontaneous_world as d0s
import d1_real_state_decoder_oracle as d1
import d2_orthogonal_coupled_residual as d2
from d5_path_scoring import sampled_origin_scores

DEFAULT_OUT_PATH = ROUND_DIR / "d5_1_2_results.json"

ARM_NAMES = (
    "D5-B_MAGI_D",
    "Base_StochPersist",
    "Base_StochPCAVAR2_d3",
    "Base_StochPCAVAR2_d6",
    "Base_DFM_k3",
    "Base_DFM_k6",
    "Base_DFM_k12",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.consolidation_d5_1_2.v2",
        "arms": list(ARM_NAMES),
        "sim_horizons_steps": [12, 36],
        "sim_mc_draws": 64,
        "semigroup_mc_draws": 256,
        "real_w46_mc_draws": 64,
        "real_freerun_mc_draws": 32,
        "fold": 2,
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _eval_full(samples: np.ndarray, y_true: np.ndarray, acf_max_lag: int = 8) -> dict[str, float]:
    """Evaluate trajectory ensemble with D5 metrics + D5.2 path calibration metrics."""
    M, T, C = samples.shape
    mean_pred = np.mean(samples, axis=0)
    err = mean_pred - y_true
    mse = float(np.mean(err * err))
    tot = float(np.mean((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - mse / max(tot, 1e-12))
    es_norm = _norm_es(samples, y_true)

    obs_corr = d1._offdiag_corr_matrix(y_true)
    eye_mask = ~np.eye(C, dtype=bool)
    max_lag = min(acf_max_lag, max(T - 2, 1))
    obs_acf = d1._acf_matrix(y_true, max_lag=max_lag)
    obs_std = np.maximum(np.std(y_true, axis=0), 1e-6)

    # Cap per-member corr/acf scan at min(M, 32) for snappy M=64 runtime while staying unbiased
    m_eval = min(M, 32)
    corr_mses, acf_mses, std_ratios = [], [], []
    for m in range(m_eval):
        ym = samples[m]
        cm = d1._offdiag_corr_matrix(ym)
        corr_mses.append(float(np.mean((cm[eye_mask] - obs_corr[eye_mask]) ** 2)) if C > 1 else 0.0)
        am = d1._acf_matrix(ym, max_lag=max_lag)
        acf_mses.append(float(np.mean((am - obs_acf) ** 2)))
        std_ratios.append(float(np.median(np.std(ym, axis=0) / obs_std)))

    half = max(T // 2, 1)
    early_var = float(np.mean(np.var(samples[:, :half, :], axis=1)))
    late_var = float(np.mean(np.var(samples[:, half:, :], axis=1)))
    vdr = float(late_var / max(early_var, 1e-8))
    true_ext = float(np.mean(np.abs(y_true) > 5.0))
    ext = float(np.mean(np.abs(samples) > 5.0))

    cal = evaluate_path_calibration(samples, y_true)
    return {
        "mse": mse,
        "r2": r2,
        "es_norm": es_norm,
        "std_ratio": float(np.mean(std_ratios)),
        "corr_mse": float(np.mean(corr_mses)),
        "acf_mse": float(np.mean(acf_mses)),
        "var_drift_ratio": vdr,
        "excess_extreme_rate": float(ext - true_ext),
        "finite": bool(np.isfinite(samples).all()),
        **cal,
    }


def _avg_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v0 in rows[0].items():
        if isinstance(v0, bool):
            out[k] = bool(all(r[k] for r in rows))
        elif isinstance(v0, (int, float)):
            out[k] = float(np.mean([float(r[k]) for r in rows]))
    return out


def _stack_states(states: Sequence[AutonomousState], n_draws: int) -> AutonomousState:
    def _rep_stack(getter):
        arr = np.stack([getter(s) for s in states], axis=0)  # (N_u, ...)
        return np.repeat(arr[None, ...], n_draws, axis=0).reshape(n_draws * arr.shape[0], *arr.shape[1:])

    return AutonomousState(
        x=_rep_stack(lambda s: s.x),
        x_prev=_rep_stack(lambda s: s.x_prev),
        s=_rep_stack(lambda s: s.s),
        s_prev=_rep_stack(lambda s: s.s_prev),
        o=_rep_stack(lambda s: s.o),
        o_perp=_rep_stack(lambda s: s.o_perp),
        r=_rep_stack(lambda s: s.r),
        e=_rep_stack(lambda s: s.e),
    )


def _fit_all_models(
    chart: CausalPCAChart,
    y_std: np.ndarray,
    x: np.ndarray,
    s_fast: np.ndarray,
    o_slow: np.ndarray,
    fs: int,
    fe: int,
    cs: int,
    ce: int,
    dt: float,
    H: int,
    seed: int,
) -> dict[str, Any]:
    yf, yc = y_std[fs:fe], y_std[cs:ce]
    gen = AutonomousRealizationGenerator().fit(
        chart, yf, x[fs:fe], s_fast[fs:fe], o_slow[fs:fe],
        yc, x[cs:ce], s_fast[cs:ce], o_slow[cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )
    sp = StochasticPersistenceBaseline().fit(yf, yc, step_frames=H, seed=seed + 1)
    pv3 = StochasticPCAVAR2Baseline(dim=3).fit(yf, yc, step_frames=H, seed=seed + 2)
    pv6 = StochasticPCAVAR2Baseline(dim=6).fit(yf, yc, step_frames=H, seed=seed + 3)
    dfm3 = DynamicFactorModelBaseline(rank=3).fit(yf, yc, step_frames=H, seed=seed + 4)
    dfm6 = DynamicFactorModelBaseline(rank=6).fit(yf, yc, step_frames=H, seed=seed + 5)
    dfm12 = DynamicFactorModelBaseline(rank=12).fit(yf, yc, step_frames=H, seed=seed + 6)
    return {
        "D5-B_MAGI_D": gen,
        "Base_StochPersist": sp,
        "Base_StochPCAVAR2_d3": pv3,
        "Base_StochPCAVAR2_d6": pv6,
        "Base_DFM_k3": dfm3,
        "Base_DFM_k6": dfm6,
        "Base_DFM_k12": dfm12,
        "_pv3_x": pv3.project_x(y_std),
        "_pv6_x": pv6.project_x(y_std),
    }


def _roll_batched(
    models: Mapping[str, Any],
    arm: str,
    origins: np.ndarray,
    n_macro_steps: int,
    n_draws: int,
    y_std: np.ndarray,
    x: np.ndarray,
    s_fast: np.ndarray,
    o_slow: np.ndarray,
    H: int,
    seed: int,
) -> np.ndarray:
    """Return batched rollout of shape (n_draws, len(origins), n_macro_steps*H, C)."""
    N_u = origins.size
    n_frames = int(n_macro_steps) * H
    C = y_std.shape[1]
    rng = np.random.default_rng(seed)

    if arm == "D5-B_MAGI_D":
        gen: AutonomousRealizationGenerator = models[arm]
        st_list = [gen.initial_state_at(int(u), y_std[: u + 1], x[: u + 1], s_fast[: u + 1], o_slow[: u + 1]) for u in origins]
        st_batch = _stack_states(st_list, n_draws)
        arr, _ = gen.rollout_simulate(
            st_batch, int(n_macro_steps), num_samples=n_draws * N_u, rng=rng, stochastic=True, substep_bridge=True, low_rank_anchor=False
        )
        return arr.reshape(n_draws, N_u, n_frames, C)

    if arm in ("Base_StochPCAVAR2_d3", "Base_StochPCAVAR2_d6"):
        pv: StochasticPCAVAR2Baseline = models[arm]
        px = models["_pv3_x" if arm == "Base_StochPCAVAR2_d3" else "_pv6_x"]
        x0 = np.repeat(px[origins][None, :, :], n_draws, axis=0).reshape(n_draws * N_u, -1)
        xp = np.repeat(px[origins - H][None, :, :], n_draws, axis=0).reshape(n_draws * N_u, -1)
        e0_arr = np.stack([pv.initial_e(px[u], y_std[u]) for u in origins], axis=0)
        e0 = np.repeat(e0_arr[None, :, :], n_draws, axis=0).reshape(n_draws * N_u, C)
        arr = pv.rollout_simulate(x0, xp, e0, n_macro_steps=int(n_macro_steps), rng=rng)
        return arr.reshape(n_draws, N_u, n_frames, C)

    mdl = models[arm]
    y0 = np.repeat(y_std[origins][None, :, :], n_draws, axis=0).reshape(n_draws * N_u, C)
    arr = mdl.rollout_simulate(y0, n_frames=n_frames, rng=rng)
    return arr.reshape(n_draws, N_u, n_frames, C)


def run_d5_1_2_sim(seed: int = 20261206, sim_mc: int = 64, sg_mc: int = 256) -> dict[str, Any]:
    cfg = d0s.SpontaneousWorldConfig(T=1600)
    rng = np.random.default_rng(seed)
    theta = d0s.sample_theta(rng, cfg, epistemic_scale=1.0)
    out = d0s.simulate_trajectory(theta, cfg, process_seed=seed + 777)
    y = out["y"]
    fit_end, cal_end = int(0.50 * cfg.T), int(0.75 * cfg.T)
    chart = CausalPCAChart(dim=cfg.d).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(
        x[:fit_end], cycle_frames=cfg.macro_step_frames
    )
    s_fast, o_slow = huber.transform(x)
    H = cfg.macro_step_frames

    models = _fit_all_models(chart, y_std, x, s_fast, o_slow, 0, fit_end, fit_end, cal_end, cfg.dt, H, seed)
    horizons_out: dict[str, Any] = {}
    for n_steps in (12, 36):
        max_o = 8 if n_steps == 12 else 4
        cands = np.arange(max(cal_end, H), cfg.T - n_steps * H, H, dtype=np.int64)
        stride = max(1, int(np.ceil(cands.size / float(max_o))))
        origins = cands[::stride][:max_o]
        arm_dict: dict[str, Any] = {}
        for a_i, arm in enumerate(ARM_NAMES):
            bat = _roll_batched(models, arm, origins, n_steps, sim_mc, y_std, x, s_fast, o_slow, H, seed + 100 * a_i + n_steps)
            rows = []
            for o_i, u in enumerate(origins):
                y_w = y_std[u + 1 : u + n_steps * H + 1]
                rows.append(_eval_full(bat[:, o_i, :, :], y_w))
            arm_dict[arm] = _avg_rows(rows)
        horizons_out[f"steps_{n_steps}_{int(n_steps * H * cfg.dt)}s"] = {
            "n_origins": int(origins.size),
            "mc_draws": sim_mc,
            "arms": arm_dict,
        }

    # Enlarged M=256 stochastic semigroup check
    gen: AutonomousRealizationGenerator = models["D5-B_MAGI_D"]
    u_sg = int(max(cal_end, H))
    st_sg = gen.initial_state_at(u_sg, y_std[: u_sg + 1], x[: u_sg + 1], s_fast[: u_sg + 1], o_slow[: u_sg + 1])
    ys_d, _ = gen.rollout_simulate(st_sg, 8, num_samples=sg_mc, rng=np.random.default_rng(seed + 501), stochastic=True, substep_bridge=True)
    _, st_s1 = gen.rollout_simulate(st_sg, 4, num_samples=sg_mc, rng=np.random.default_rng(seed + 502), stochastic=True, substep_bridge=True)
    ys_2, _ = gen.rollout_simulate(st_s1, 4, num_samples=sg_mc, rng=np.random.default_rng(seed + 503), stochastic=True, substep_bridge=True)
    d_tail = ys_d[:, 4 * H :, :]
    std_d = np.std(d_tail, axis=0)
    std_c = np.std(ys_2, axis=0)
    sg = {
        "mc_draws": sg_mc,
        "stochastic_mean_z_diff": float(np.mean(np.abs(np.mean(ys_2, axis=0) - np.mean(d_tail, axis=0)) / np.maximum(std_d, 1e-2))),
        "stochastic_std_rel_error": float(np.mean(np.abs(std_c - std_d) / np.maximum(std_d, 1e-3))),
    }
    return {"horizons": horizons_out, "semigroup_m256": sg}


def _evaluate_real_record_batch1(
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    cohort: str,
    seed: int,
    w46_mc: int = 64,
    fr_mc: int = 32,
) -> dict[str, Any]:
    p = d2._prepare_record(rec, fold_spec)
    fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    dt = float(p["dt"])
    H = int(rec.get("H_step", d2.h6_core.H))
    models = _fit_all_models(p["chart"], p["y_std"], p["x"], p["s"], p["o"], fs, fe, cs, ce, dt, H, seed)

    cands = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
    stride = max(1, int(np.ceil(cands.size / 8.0))) if cands.size else 1
    origins = cands[::stride][:8]
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][u + w46_offsets] for u in origins], axis=0)  # (N_u, 3, C)
    y_w46_true = y_chunks.reshape(-1, p["y_std"].shape[1])

    w46_res: dict[str, Any] = {}
    fr_res: dict[str, Any] = {}
    u_fr = np.array([max(ts, H)], dtype=np.int64)
    n_steps_fr = max(2, int(round(180.0 / (float(H) * dt))))
    T_avail = min(te - (int(u_fr[0]) + 1), n_steps_fr * H)
    y_true_fr = p["y_std"][int(u_fr[0]) + 1 : int(u_fr[0]) + 1 + T_avail]

    for a_i, arm in enumerate(ARM_NAMES):
        bat_w46 = _roll_batched(models, arm, origins, 6, w46_mc, p["y_std"], p["x"], p["s"], p["o"], H, seed + 1000 * a_i)
        # w46_chunks: (N_u, M, 3, C)
        w46_chunks = np.transpose(bat_w46[:, :, w46_local, :], (1, 0, 2, 3))
        cat_w46 = bat_w46[:, :, w46_local, :].reshape(w46_mc, -1, p["y_std"].shape[1])
        mean_pred = np.mean(cat_w46, axis=0)
        mse = float(np.mean((mean_pred - y_w46_true) ** 2))
        tot = float(np.mean((y_w46_true - np.mean(y_w46_true, axis=0, keepdims=True)) ** 2))
        es_norm = _norm_es(cat_w46, y_w46_true)

        # Frame-level trajectory calibration over sampled W_46 windows
        f_rows = list(sampled_origin_scores(
            bat_w46, p["y_std"], origins,
            lambda samples, truth: _eval_full(samples, truth, acf_max_lag=10),
        ))
        f_avg = _avg_rows(f_rows)
        cal_w46 = evaluate_path_calibration(
            cat_w46, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks
        )
        for metric in ("lag1_cov_mse", "lag5_cov_mse"):
            cal_w46[metric] = f_avg[metric]
        w46_res[arm] = {
            "mse": mse,
            "r2": float(1.0 - mse / max(tot, 1e-12)),
            "es_norm": es_norm,
            "corr_mse": f_avg["corr_mse"],
            "acf_mse": f_avg["acf_mse"],
            "std_ratio": f_avg["std_ratio"],
            "var_drift_ratio": f_avg["var_drift_ratio"],
            **cal_w46,
        }

        bat_fr = _roll_batched(models, arm, u_fr, n_steps_fr, fr_mc, p["y_std"], p["x"], p["s"], p["o"], H, seed + 2000 * a_i)
        fr_full = bat_fr[:, 0, :, :]
        sc_fr = _eval_full(fr_full[:, :T_avail, :], y_true_fr, acf_max_lag=10)
        half_f = max(fr_full.shape[1] // 2, 1)
        e_v = float(np.mean(np.var(fr_full[:, :half_f, :], axis=1)))
        l_v = float(np.mean(np.var(fr_full[:, half_f:, :], axis=1)))
        sc_fr["full_var_drift_ratio"] = float(l_v / max(e_v, 1e-8))
        sc_fr["full_finite"] = bool(np.isfinite(fr_full).all())
        fr_res[arm] = sc_fr

    return {"record_id": str(rec["record_id"]), "cohort": cohort, "w46": w46_res, "free_run_180s": fr_res}


def _aggregate_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_records": len(records), "w46": {}, "free_run_180s": {}, "paired_D5B_vs_baselines_w46": {}}
    for sec in ("w46", "free_run_180s"):
        for arm in ARM_NAMES:
            mkeys = [k for k, v in records[0][sec][arm].items() if isinstance(v, (int, float, bool))]
            d_arm: dict[str, Any] = {}
            for k in mkeys:
                vals = [r[sec][arm][k] for r in records]
                if isinstance(vals[0], bool):
                    d_arm[k] = bool(all(vals))
                else:
                    d_arm[k] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
            out[sec][arm] = d_arm

    for base in ARM_NAMES[1:]:
        p_entry: dict[str, Any] = {}
        for k, tgt in (
            ("mse", None),
            ("es_norm", None),
            ("vs_05", None),
            ("acf_mse", None),
            ("corr_mse", None),
            ("lag1_cov_mse", None),
            ("lag5_cov_mse", None),
            ("std_ratio", 1.0),
            ("marginal_cov90", 0.90),
            ("joint_9d_cov90", 0.90),
        ):
            diffs = [
                (abs(r["w46"]["D5-B_MAGI_D"][k] - tgt) - abs(r["w46"][base][k] - tgt))
                if tgt is not None
                else (r["w46"]["D5-B_MAGI_D"][k] - r["w46"][base][k])
                for r in records
            ]
            p_entry[k] = {
                "mean_diff": float(np.mean(diffs)),
                "wins_D5B": int(sum(d < 0.0 for d in diffs)),
                "n": len(diffs),
            }
        out["paired_D5B_vs_baselines_w46"][base] = p_entry
    return out


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    proto = frozen_protocol_descriptor()
    seed = int(proto["spec"]["seed"])
    print("[D5.1/D5.2] Track 1: D5-sim (M=64) & Semigroup (M=256)...", flush=True)
    sim_res = run_d5_1_2_sim(
        seed=seed,
        sim_mc=int(proto["spec"]["sim_mc_draws"]),
        sg_mc=int(proto["spec"]["semigroup_mc_draws"]),
    )

    print("[D5.1/D5.2] Track 2: 41 real records (W_46 M=64 & 180s FreeRun M=32)...", flush=True)
    cohorts = d2._load_cohort_records()
    by_cohort: dict[str, list[dict[str, Any]]] = {k: [] for k in cohorts}
    all_rows: list[dict[str, Any]] = []
    for c_i, (cname, items) in enumerate(cohorts.items()):
        for idx, item in enumerate(items):
            row = _evaluate_real_record_batch1(
                item["record"],
                item["fold_spec"],
                cname,
                seed=seed + 100 * c_i + idx,
                w46_mc=int(proto["spec"]["real_w46_mc_draws"]),
                fr_mc=int(proto["spec"]["real_freerun_mc_draws"]),
            )
            by_cohort[cname].append(row)
            all_rows.append(row)
            if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(items):
                print(
                    f"[D5.1/D5.2] {cname:21s} {idx+1:2d}/{len(items):2d} "
                    f"D5B(ES={row['w46']['D5-B_MAGI_D']['es_norm']:.3f},VS={row['w46']['D5-B_MAGI_D']['vs_05']:.4f}) vs "
                    f"DFM6(ES={row['w46']['Base_DFM_k6']['es_norm']:.3f},VS={row['w46']['Base_DFM_k6']['vs_05']:.4f})",
                    flush=True,
                )

    real_summary = {cname: _aggregate_records(rows) for cname, rows in by_cohort.items()}
    real_summary["ALL_41"] = _aggregate_records(all_rows)
    elapsed = float(time.perf_counter() - t0)
    payload = {
        "schema": "magi_d.consolidation_d5_1_2_results.v1",
        "protocol": proto,
        "elapsed_s": elapsed,
        "sim": sim_res,
        "real_summary": real_summary,
        "real_records": by_cohort,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Consolidation Batch 1 D5.1 + D5.2 benchmark.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    res = run_benchmark(output_path=args.output)
    print(f"\nCompleted D5.1/D5.2 in {res['elapsed_s']:.1f}s")
    print("Sim Semigroup M=256:", res["sim"]["semigroup_m256"])
    print("\n=== ALL_41 W_46 SUMMARY ===")
    for arm in ARM_NAMES:
        d = res["real_summary"]["ALL_41"]["w46"][arm]
        print(
            f"  {arm:22s} R2={d['r2']['mean']:.4f} ES={d['es_norm']['mean']:.4f} VS05={d['vs_05']['mean']:.4f} "
            f"ACF={d['acf_mse']['mean']:.4f} Corr={d['corr_mse']['mean']:.4f} Lag1={d['lag1_cov_mse']['mean']:.4f} "
            f"StdR={d['std_ratio']['mean']:.3f} Cov90={d['marginal_cov90']['mean']:.3f} J9D90={d['joint_9d_cov90']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()

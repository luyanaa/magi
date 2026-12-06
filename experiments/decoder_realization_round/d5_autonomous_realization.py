"""D5: Explicit-state stochastic autonomous slow-fast realization benchmark (sim + 41 real records)."""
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
    CausalHuberDecomposer,
    CausalPCAChart,
    OrthogonalCoupledDecoder,
    SlowFastLinearMacro,
    StatefulCalciumDecoder,
    orthogonal_residual_std,
)
import d0_spontaneous_world as d0s
import d1_real_state_decoder_oracle as d1
import d2_orthogonal_coupled_residual as d2

DEFAULT_OUT_PATH = ROUND_DIR / "d5_results.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.d5_autonomous_realization.v1",
        "fold": 2,
        "cohorts": ["Toyoshima_Benchmark5", "HF_Venkatachalam2024", "RawRandi_clean14"],
        "arms": [
            "D5-0_DetMean_OU",
            "D5-A_DetMean_AdaptiveAnchor",
            "D5-B_StochMacro_AdaptiveAnchor",
            "D5-C_StochMacro_LowRankAnchor",
        ],
        "sim_horizons_steps": [12, 36],
        "sim_num_draws": 32,
        "real_num_draws": 16,
        "free_run_seconds": [60.0, 180.0],
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _eval_trajectory_ensemble(
    samples: np.ndarray,
    y_true: np.ndarray,
    acf_max_lag: int = 8,
) -> dict[str, float]:
    """Evaluate (M, T, C) simulated trajectories against (T, C) truth."""
    M, T, C = samples.shape
    mean_pred = np.mean(samples, axis=0)
    err = mean_pred - y_true
    mse = float(np.mean(err * err))
    tot = float(np.mean((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - mse / max(tot, 1e-12))
    es_norm = d1._normalized_energy_score(samples, y_true)

    obs_corr = d1._offdiag_corr_matrix(y_true)
    eye_mask = ~np.eye(C, dtype=bool)
    max_lag = min(acf_max_lag, max(T - 2, 1))
    obs_acf = d1._acf_matrix(y_true, max_lag=max_lag)
    obs_psd = d1._log_psd(y_true)
    obs_std = np.maximum(np.std(y_true, axis=0), 1e-6)

    corr_mses, acf_mses, psd_mses, std_ratios = [], [], [], []
    for m in range(M):
        ym = samples[m]
        cm = d1._offdiag_corr_matrix(ym)
        corr_mses.append(float(np.mean((cm[eye_mask] - obs_corr[eye_mask]) ** 2)) if C > 1 else 0.0)
        am = d1._acf_matrix(ym, max_lag=max_lag)
        acf_mses.append(float(np.mean((am - obs_acf) ** 2)))
        pm = d1._log_psd(ym)
        psd_mses.append(float(np.mean((pm - obs_psd) ** 2)))
        std_ratios.append(float(np.median(np.std(ym, axis=0) / obs_std)))

    ch_idx = np.linspace(0, C - 1, num=min(C, 48), dtype=int)
    w1_vals = [float(wasserstein_distance(y_true[:, c], samples[:, :, c].reshape(-1))) for c in ch_idx]

    true_ext = float(np.mean(np.abs(y_true) > 5.0))
    ext = float(np.mean(np.abs(samples) > 5.0))
    half = max(T // 2, 1)
    early_var = float(np.mean(np.var(samples[:, :half, :], axis=1)))
    late_var = float(np.mean(np.var(samples[:, half:, :], axis=1)))
    vdr = float(late_var / max(early_var, 1e-8))
    return {
        "mse": mse,
        "r2": r2,
        "es_norm": es_norm,
        "std_ratio": float(np.mean(std_ratios)),
        "wasserstein_1": float(np.mean(w1_vals)),
        "corr_mse": float(np.mean(corr_mses)),
        "acf_mse": float(np.mean(acf_mses)),
        "psd_mse": float(np.mean(psd_mses)),
        "true_extreme_rate": true_ext,
        "extreme_rate": ext,
        "excess_extreme_rate": float(ext - true_ext),
        "var_drift_ratio": vdr,
        "finite": bool(np.isfinite(samples).all()),
    }


def _avg_dicts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float, bool))]
    out: dict[str, Any] = {}
    for k in keys:
        if isinstance(rows[0][k], bool):
            out[k] = bool(all(r[k] for r in rows))
        else:
            out[k] = float(np.mean([float(r[k]) for r in rows]))
    return out


def run_d5_sim(seed: int = 20261206, num_draws: int = 32) -> dict[str, Any]:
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

    gen = AutonomousRealizationGenerator().fit(
        chart,
        y_std[:fit_end], x[:fit_end], s_fast[:fit_end], o_slow[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s_fast[fit_end:cal_end], o_slow[fit_end:cal_end],
        dt=cfg.dt,
        step_frames=cfg.macro_step_frames,
        seed=seed,
    )
    H = cfg.macro_step_frames
    test_start, test_end = cal_end, cfg.T

    horizons_out: dict[str, Any] = {}
    for n_steps in (12, 36):
        max_origins = 16 if n_steps == 12 else 6
        origins = np.arange(max(test_start, H), test_end - n_steps * H, H, dtype=np.int64)[:max_origins]
        arm_rows: dict[str, list[dict[str, float]]] = {
            "Oracle_PersistAnchor": [],
            "D5-0_DetMean_OU": [],
            "D5-A_DetMean_AdaptiveAnchor": [],
            "D5-B_StochMacro_AdaptiveAnchor": [],
            "D5-C_StochMacro_LowRankAnchor": [],
        }
        for idx_o, u in enumerate(origins):
            st0 = gen.initial_state_at(int(u), y_std[: u + 1], x[: u + 1], s_fast[: u + 1], o_slow[: u + 1])
            frame_idx = np.arange(u + 1, u + n_steps * H + 1)
            y_true_w = y_std[frame_idx]

            # Oracle mean + persisted o_perp(u) at frame resolution.
            r_o, _ = gen.decoder.stateful.predict_mean_sequence(
                x[frame_idx], s_fast[frame_idx], o_slow[frame_idx],
                dt=cfg.dt, r0=st0.r, s_prev_init=s_fast[u],
            )
            y_oracle = (r_o + st0.o_perp[None, :])[None, :, :]
            arm_rows["Oracle_PersistAnchor"].append(_eval_trajectory_ensemble(y_oracle, y_true_w))

            y0, _ = gen.rollout_simulate(st0, n_steps, num_samples=1, stochastic=False, substep_bridge=False, lam_override=1.0)
            yA, _ = gen.rollout_simulate(st0, n_steps, num_samples=1, stochastic=False, substep_bridge=False)
            yB, _ = gen.rollout_simulate(st0, n_steps, num_samples=num_draws, rng=np.random.default_rng(seed + 1000 + idx_o), stochastic=True, substep_bridge=True, low_rank_anchor=False)
            yC, _ = gen.rollout_simulate(st0, n_steps, num_samples=num_draws, rng=np.random.default_rng(seed + 2000 + idx_o), stochastic=True, substep_bridge=True, low_rank_anchor=True)

            arm_rows["D5-0_DetMean_OU"].append(_eval_trajectory_ensemble(y0, y_true_w))
            arm_rows["D5-A_DetMean_AdaptiveAnchor"].append(_eval_trajectory_ensemble(yA, y_true_w))
            arm_rows["D5-B_StochMacro_AdaptiveAnchor"].append(_eval_trajectory_ensemble(yB, y_true_w))
            arm_rows["D5-C_StochMacro_LowRankAnchor"].append(_eval_trajectory_ensemble(yC, y_true_w))

        horizons_out[f"steps_{n_steps}_{int(n_steps * H * cfg.dt)}s"] = {
            "n_origins": int(origins.size),
            "n_macro_steps": int(n_steps),
            "arms": {k: _avg_dicts(v) for k, v in arm_rows.items()},
        }

    # Deterministic and stochastic ensemble semigroup consistency on 6 + 6 vs 12 steps.
    u_sg = int(max(test_start, H))
    st_sg = gen.initial_state_at(u_sg, y_std[: u_sg + 1], x[: u_sg + 1], s_fast[: u_sg + 1], o_slow[: u_sg + 1])
    yd, _ = gen.rollout_simulate(st_sg, 12, num_samples=1, stochastic=False, substep_bridge=False)
    y1, st1 = gen.rollout_simulate(st_sg, 6, num_samples=1, stochastic=False, substep_bridge=False)
    y2, _ = gen.rollout_simulate(st1, 6, num_samples=1, stochastic=False, substep_bridge=False)
    det_sg_err = float(np.linalg.norm(np.concatenate([y1, y2], axis=1) - yd) / max(np.linalg.norm(yd), 1e-12))

    M_sg = 64
    ys_d, _ = gen.rollout_simulate(st_sg, 8, num_samples=M_sg, rng=np.random.default_rng(seed + 51), stochastic=True, substep_bridge=True)
    _, st_s1 = gen.rollout_simulate(st_sg, 4, num_samples=M_sg, rng=np.random.default_rng(seed + 52), stochastic=True, substep_bridge=True)
    ys_2, _ = gen.rollout_simulate(st_s1, 4, num_samples=M_sg, rng=np.random.default_rng(seed + 53), stochastic=True, substep_bridge=True)
    d_tail = ys_d[:, 4 * H :, :]
    std_d = np.std(d_tail, axis=0)
    std_c = np.std(ys_2, axis=0)
    stoch_mean_z = float(np.mean(np.abs(np.mean(ys_2, axis=0) - np.mean(d_tail, axis=0)) / np.maximum(std_d, 1e-2)))
    stoch_std_rel = float(np.mean(np.abs(std_c - std_d) / np.maximum(std_d, 1e-3)))

    return {
        "fitted_params": {
            "macro_noise_temp": float(gen.macro.noise_temp_),
            "macro_o_shrink": float(gen.macro.o_shrink_),
            "anchor_lambda_shrink": float(gen.adaptive_anchor.lambda_shrink_),
            "anchor_temp": float(gen.adaptive_anchor.anchor_temp_),
            "anchor_rank_perp": int(gen.adaptive_anchor.rank_perp_),
        },
        "horizons": horizons_out,
        "semigroup": {
            "deterministic_rel_error": det_sg_err,
            "stochastic_mean_z_diff": stoch_mean_z,
            "stochastic_std_rel_error": stoch_std_rel,
        },
    }


def _evaluate_real_record(
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    cohort: str,
    seed: int,
    num_draws: int = 16,
) -> dict[str, Any]:
    p = d2._prepare_record(rec, fold_spec)
    fs, fe, cs, ce, ts, te = (
        p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    )
    dt = float(p["dt"])
    H = int(rec.get("H_step", d2.h6_core.H))

    gen = AutonomousRealizationGenerator().fit(
        p["chart"],
        p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt,
        step_frames=H,
        seed=seed,
    )

    # Also keep D2-0 reference for W_46 continuity.
    _, dec0 = d2._fit_and_predict_baseline(p, seed)
    macro_det = SlowFastLinearMacro(step_frames=H).fit(
        x_full=p["x"], s_full=p["s"], o_full=p["o"], fit_end=fe, cal_end=ce, eval_steps=(4, 5, 6)
    )
    r_prefix_0, _ = dec0.predict_mean_sequence(p["x"][:te], p["s"][:te], p["o"][:te], dt=dt)

    # Track 2A: W_46 open-loop (0 future test-y inside (u, u+6H]).
    origins = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    stride = max(1, int(np.ceil(origins.size / 12.0))) if origins.size else 1
    sampled_set = set(origins[::stride].tolist())

    w46_truth = []
    w46_samples: dict[str, list[np.ndarray]] = {
        "NaiveOriginPersist_W46": [],
        "D2-0_AutoRollout_W46": [],
        "D5-0_DetMean_OU": [],
        "D5-A_DetMean_AdaptiveAnchor": [],
        "D5-B_StochMacro_AdaptiveAnchor": [],
        "D5-C_StochMacro_LowRankAnchor": [],
    }
    frame_rows: dict[str, list[dict[str, float]]] = {
        k: [] for k in ("D5-0_DetMean_OU", "D5-A_DetMean_AdaptiveAnchor", "D5-B_StochMacro_AdaptiveAnchor", "D5-C_StochMacro_LowRankAnchor")
    }

    for idx_u, u in enumerate(origins):
        w46_truth.append(p["y_std"][u + w46_offsets])
        w46_samples["NaiveOriginPersist_W46"].append(np.repeat(p["y_std"][u : u + 1], 3, axis=0)[None, :, :])

        x_roll, s_roll, o_roll = macro_det.rollout_autonomous(
            p["x"][u], p["x"][u - H], p["s"][u], p["s"][u - H], p["o"][u], n_steps=6
        )
        xs, ss, os_ = d2._substep_macro(p["x"][u], p["s"][u], p["o"][u], x_roll, s_roll, o_roll, H)
        r0_r, _ = dec0.predict_mean_sequence(xs, ss, os_, dt=dt, r0=r_prefix_0[u], s_prev_init=p["s"][u])
        w46_samples["D2-0_AutoRollout_W46"].append(r0_r[w46_local][None, :, :])

        st0 = gen.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1])
        y0, _ = gen.rollout_simulate(st0, 6, num_samples=1, stochastic=False, substep_bridge=False, lam_override=1.0)
        yA, _ = gen.rollout_simulate(st0, 6, num_samples=1, stochastic=False, substep_bridge=False)
        yB, _ = gen.rollout_simulate(st0, 6, num_samples=num_draws, rng=np.random.default_rng(seed + 100 + idx_u), stochastic=True, substep_bridge=True, low_rank_anchor=False)
        yC, _ = gen.rollout_simulate(st0, 6, num_samples=num_draws, rng=np.random.default_rng(seed + 200 + idx_u), stochastic=True, substep_bridge=True, low_rank_anchor=True)

        for k_arm, arr in (
            ("D5-0_DetMean_OU", y0),
            ("D5-A_DetMean_AdaptiveAnchor", yA),
            ("D5-B_StochMacro_AdaptiveAnchor", yB),
            ("D5-C_StochMacro_LowRankAnchor", yC),
        ):
            w46_samples[k_arm].append(arr[:, w46_local, :])
            if int(u) in sampled_set:
                frame_rows[k_arm].append(_eval_trajectory_ensemble(arr, p["y_std"][u + 1 : u + 6 * H + 1], acf_max_lag=10))

    y_w46_true = np.concatenate(w46_truth, axis=0)
    w46_metrics: dict[str, Any] = {}
    for k_arm, chunks in w46_samples.items():
        cat = np.concatenate(chunks, axis=1)  # (M, 3*n_origins, C)
        mean_pred = np.mean(cat, axis=0)
        mse = float(np.mean((mean_pred - y_w46_true) ** 2))
        tot = float(np.mean((y_w46_true - np.mean(y_w46_true, axis=0, keepdims=True)) ** 2))
        es = d1._normalized_energy_score(cat, y_w46_true)
        obs_std = np.maximum(np.std(y_w46_true, axis=0), 1e-6)
        sr = float(np.mean([np.median(np.std(cat[m], axis=0) / obs_std) for m in range(cat.shape[0])]))
        m_entry = {
            "mse": mse,
            "r2": float(1.0 - mse / max(tot, 1e-12)),
            "es_norm": es,
            "std_ratio_w46": sr,
        }
        if k_arm in frame_rows and frame_rows[k_arm]:
            f_avg = _avg_dicts(frame_rows[k_arm])
            m_entry.update(
                {
                    "corr_mse": f_avg["corr_mse"],
                    "acf_mse": f_avg["acf_mse"],
                    "psd_mse": f_avg["psd_mse"],
                    "std_ratio": f_avg["std_ratio"],
                    "wasserstein_1": f_avg["wasserstein_1"],
                    "excess_extreme_rate": f_avg["excess_extreme_rate"],
                    "var_drift_ratio": f_avg["var_drift_ratio"],
                }
            )
        else:
            C = y_w46_true.shape[1]
            eye = ~np.eye(C, dtype=bool)
            cm = d1._offdiag_corr_matrix(mean_pred)
            ct = d1._offdiag_corr_matrix(y_w46_true)
            m_entry["corr_mse"] = float(np.mean((cm[eye] - ct[eye]) ** 2)) if C > 1 else 0.0
        w46_metrics[k_arm] = m_entry

    # Track 2B: Free-Run 60s and 180s from test_start (zero future y assimilation).
    u_fr = max(ts, H)
    st_fr = gen.initial_state_at(int(u_fr), p["y_std"][: u_fr + 1], p["x"][: u_fr + 1], p["s"][: u_fr + 1], p["o"][: u_fr + 1])
    free_runs: dict[str, Any] = {}
    for sec in (60.0, 180.0):
        n_steps = max(2, int(round(sec / (float(H) * dt))))
        y0_f, _ = gen.rollout_simulate(st_fr, n_steps, num_samples=1, stochastic=False, substep_bridge=False, lam_override=1.0)
        yA_f, _ = gen.rollout_simulate(st_fr, n_steps, num_samples=1, stochastic=False, substep_bridge=False)
        yB_f, _ = gen.rollout_simulate(st_fr, n_steps, num_samples=num_draws, rng=np.random.default_rng(seed + int(sec) + 1), stochastic=True, substep_bridge=True, low_rank_anchor=False)
        yC_f, _ = gen.rollout_simulate(st_fr, n_steps, num_samples=num_draws, rng=np.random.default_rng(seed + int(sec) + 2), stochastic=True, substep_bridge=True, low_rank_anchor=True)
        T_avail = min(te - (u_fr + 1), n_steps * H)
        y_true_fr = p["y_std"][u_fr + 1 : u_fr + 1 + T_avail]
        fr_arms: dict[str, Any] = {}
        for k_arm, arr in (
            ("D5-0_DetMean_OU", y0_f),
            ("D5-A_DetMean_AdaptiveAnchor", yA_f),
            ("D5-B_StochMacro_AdaptiveAnchor", yB_f),
            ("D5-C_StochMacro_LowRankAnchor", yC_f),
        ):
            sc = _eval_trajectory_ensemble(arr[:, :T_avail, :], y_true_fr, acf_max_lag=10)
            half_f = max(arr.shape[1] // 2, 1)
            e_v = float(np.mean(np.var(arr[:, :half_f, :], axis=1)))
            l_v = float(np.mean(np.var(arr[:, half_f:, :], axis=1)))
            sc["full_var_drift_ratio"] = float(l_v / max(e_v, 1e-8))
            sc["full_finite"] = bool(np.isfinite(arr).all())
            fr_arms[k_arm] = sc
        free_runs[f"free_run_{int(sec)}s"] = {"n_macro_steps": int(n_steps), "eval_frames": int(T_avail), "arms": fr_arms}

    return {
        "record_id": str(rec["record_id"]),
        "cohort": cohort,
        "channels": int(p["y_std"].shape[1]),
        "rate_hz": float(rec["rate_hz"]),
        "fitted_params": {
            "macro_noise_temp": float(gen.macro.noise_temp_),
            "macro_o_shrink": float(gen.macro.o_shrink_),
            "anchor_lambda_shrink": float(gen.adaptive_anchor.lambda_shrink_),
            "anchor_temp": float(gen.adaptive_anchor.anchor_temp_),
            "anchor_rank_perp": int(gen.adaptive_anchor.rank_perp_),
        },
        "w46": w46_metrics,
        **free_runs,
    }


def _aggregate_real(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    w46_arms = list(records[0]["w46"].keys())
    w46_agg: dict[str, Any] = {}
    for arm in w46_arms:
        mkeys = [k for k in records[0]["w46"][arm] if isinstance(records[0]["w46"][arm][k], (int, float))]
        w46_agg[arm] = {
            k: {
                "mean": float(np.mean([r["w46"][arm][k] for r in records])),
                "median": float(np.median([r["w46"][arm][k] for r in records])),
            }
            for k in mkeys
        }

    def _paired(section: str, lhs: str, rhs: str, key: str, target_val: float | None = None) -> dict[str, Any]:
        if target_val is None:
            diffs = [float((r["w46"][lhs][key] if section == "w46" else r[section]["arms"][lhs][key]) - (r["w46"][rhs][key] if section == "w46" else r[section]["arms"][rhs][key])) for r in records]
        else:
            diffs = [float(abs(r["w46"][lhs][key] - target_val) - abs(r["w46"][rhs][key] - target_val)) for r in records]
        return {"mean_diff": float(np.mean(diffs)), "wins_lt0": int(sum(d < 0.0 for d in diffs)), "n": len(diffs)}

    fr_agg: dict[str, Any] = {}
    for fr_key in ("free_run_60s", "free_run_180s"):
        fr_arms = list(records[0][fr_key]["arms"].keys())
        fr_agg[fr_key] = {}
        for arm in fr_arms:
            mkeys = [k for k in records[0][fr_key]["arms"][arm] if isinstance(records[0][fr_key]["arms"][arm][k], (int, float, bool))]
            arm_d: dict[str, Any] = {}
            for k in mkeys:
                vals = [r[fr_key]["arms"][arm][k] for r in records]
                if isinstance(vals[0], bool):
                    arm_d[k] = bool(all(vals))
                else:
                    arm_d[k] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
            fr_agg[fr_key][arm] = arm_d

    return {
        "n_records": len(records),
        "anchor_lambda_shrink_median": float(np.median([r["fitted_params"]["anchor_lambda_shrink"] for r in records])),
        "anchor_lambda_shrink_mean": float(np.mean([r["fitted_params"]["anchor_lambda_shrink"] for r in records])),
        "w46": w46_agg,
        "paired_w46_D5B_vs_D50": {
            "es_norm": _paired("w46", "D5-B_StochMacro_AdaptiveAnchor", "D5-0_DetMean_OU", "es_norm"),
            "std_ratio_abs_err": _paired("w46", "D5-B_StochMacro_AdaptiveAnchor", "D5-0_DetMean_OU", "std_ratio", target_val=1.0),
            "acf_mse": _paired("w46", "D5-B_StochMacro_AdaptiveAnchor", "D5-0_DetMean_OU", "acf_mse"),
            "corr_mse": _paired("w46", "D5-B_StochMacro_AdaptiveAnchor", "D5-0_DetMean_OU", "corr_mse"),
        },
        **fr_agg,
    }


def _gate_summary(sim: Mapping[str, Any], real_summary: Mapping[str, Any], real_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for hk in sim["horizons"]:
        h = sim["horizons"][hk]["arms"]
        oracle = h["Oracle_PersistAnchor"]
        d5b = h["D5-B_StochMacro_AdaptiveAnchor"]
        gates[f"sim_{hk}_acf_le_1.5x_oracle"] = bool(d5b["acf_mse"] <= 1.5 * max(oracle["acf_mse"], 1e-12))
        gates[f"sim_{hk}_corr_le_1.5x_oracle"] = bool(d5b["corr_mse"] <= 1.5 * max(oracle["corr_mse"], 1e-12))
        gates[f"sim_{hk}_vdr_in_0.5_2.0"] = bool(0.5 <= d5b["var_drift_ratio"] <= 2.0)
        gates[f"sim_{hk}_std_ratio_in_0.7_1.4"] = bool(0.7 <= d5b["std_ratio"] <= 1.4)
    sg = sim["semigroup"]
    gates["sim_det_semigroup_lt_1e-6"] = bool(sg["deterministic_rel_error"] < 1e-6)
    gates["sim_stoch_moment_semigroup_lt_10pct"] = bool(sg["stochastic_std_rel_error"] < 0.10)

    gates["real_venkat_w46_r2_ge_0.55"] = bool(real_summary["HF_Venkatachalam2024"]["w46"]["D5-B_StochMacro_AdaptiveAnchor"]["r2"]["mean"] >= 0.55)
    gates["real_toyoshima_w46_mse_le_0.85"] = bool(real_summary["Toyoshima_Benchmark5"]["w46"]["D5-B_StochMacro_AdaptiveAnchor"]["mse"]["mean"] <= 0.85)
    gates["real_rawrandi_w46_med_r2_ge_0"] = bool(real_summary["RawRandi_clean14"]["w46"]["D5-B_StochMacro_AdaptiveAnchor"]["r2"]["median"] >= 0.0)

    n_tot = len(real_records)
    for mkey, tgt in (("es_norm", None), ("std_ratio", 1.0), ("acf_mse", None), ("corr_mse", None)):
        wins = sum(
            (abs(r["w46"]["D5-B_StochMacro_AdaptiveAnchor"][mkey] - tgt) < abs(r["w46"]["D5-0_DetMean_OU"][mkey] - tgt))
            if tgt is not None
            else (r["w46"]["D5-B_StochMacro_AdaptiveAnchor"][mkey] < r["w46"]["D5-0_DetMean_OU"][mkey])
            for r in real_records
        )
        gates[f"real_D5B_beats_D50_{mkey}_ge_75pct"] = bool(wins >= 0.75 * n_tot)

    gates["real_freerun_all_finite"] = bool(
        all(r["free_run_180s"]["arms"]["D5-B_StochMacro_AdaptiveAnchor"]["full_finite"] for r in real_records)
    )
    gates["real_freerun_180s_std_ratio_med_in_0.5_1.8"] = bool(
        all(0.5 <= real_summary[c]["free_run_180s"]["D5-B_StochMacro_AdaptiveAnchor"]["std_ratio"]["median"] <= 1.8 for c in real_summary)
    )
    gates["real_freerun_180s_vdr_med_in_0.5_2.0"] = bool(
        all(0.5 <= real_summary[c]["free_run_180s"]["D5-B_StochMacro_AdaptiveAnchor"]["full_var_drift_ratio"]["median"] <= 2.0 for c in real_summary)
    )
    gates["real_freerun_180s_excess_ext_le_0.02"] = bool(
        all(real_summary[c]["free_run_180s"]["D5-B_StochMacro_AdaptiveAnchor"]["excess_extreme_rate"]["mean"] <= 0.02 for c in real_summary)
    )
    return gates


def run_d5(output_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.time()
    proto = frozen_protocol_descriptor()
    seed = int(proto["spec"]["seed"])
    print("[D5] Running Track 1: D5-sim (D0-spontaneous 60s & 180s)...", flush=True)
    sim_res = run_d5_sim(seed=seed, num_draws=int(proto["spec"]["sim_num_draws"]))

    print("[D5] Running Track 2: D5-real (41 records)...", flush=True)
    cohorts = d2._load_cohort_records()
    records_by_cohort: dict[str, list[dict[str, Any]]] = {k: [] for k in cohorts}
    all_records: list[dict[str, Any]] = []
    for c_idx, (cname, entries) in enumerate(cohorts.items()):
        for idx, entry in enumerate(entries):
            print(f"[D5] {cname} {idx + 1}/{len(entries)} record={entry['record']['record_id']}", flush=True)
            row = _evaluate_real_record(
                entry["record"],
                entry["fold_spec"],
                cname,
                seed=seed + 100 * c_idx + idx,
                num_draws=int(proto["spec"]["real_num_draws"]),
            )
            records_by_cohort[cname].append(row)
            all_records.append(row)

    real_summary = {cname: _aggregate_real(recs) for cname, recs in records_by_cohort.items()}
    gates = _gate_summary(sim_res, real_summary, all_records)
    payload = {
        "schema": "magi_d.d5_results.v1",
        "protocol": proto,
        "elapsed_s": float(time.time() - t0),
        "sim": sim_res,
        "real_summary": real_summary,
        "real_records": records_by_cohort,
        "gates": gates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D5 stochastic autonomous realization benchmark.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    res = run_d5(output_path=args.output)
    print(f"\nCompleted D5 in {res['elapsed_s']:.2f}s (sha256={res['protocol']['protocol_sha256'][:16]})")
    print("Sim gates & metrics:")
    for hk, h in res["sim"]["horizons"].items():
        print(f"  {hk}:")
        for arm, vals in h["arms"].items():
            print(f"    {arm:32s} MSE={vals['mse']:.4f} ACF={vals['acf_mse']:.4f} Corr={vals['corr_mse']:.4f} StdR={vals['std_ratio']:.3f} VDR={vals['var_drift_ratio']:.3f}")
    print("Semigroup:", res["sim"]["semigroup"])
    print("\nReal W46 summary:")
    for cname, agg in res["real_summary"].items():
        print(f"=== {cname} (n={agg['n_records']}, med_lam={agg['anchor_lambda_shrink_median']:.2f}) ===")
        for arm, vals in agg["w46"].items():
            print(f"  {arm:32s} MSE={vals['mse']['mean']:.4f}(med {vals['mse']['median']:.4f}) R2={vals['r2']['mean']:.4f}(med {vals['r2']['median']:.4f}) ES={vals['es_norm']['mean']:.4f}")
    print("\nGates:", json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()

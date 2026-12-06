"""D1: Real-State Whole-Brain Decoder Oracle Bake-off (MAGI-D Stage II)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import wasserstein_distance

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for p in (REPO_ROOT, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    IndependentGaussianDecoder,
    LowRankColoredDecoder,
    PCAInverseDecoder,
    RidgeLinearDecoder,
    SlowFastLinearMacro,
    StatefulCalciumDecoder,
)
import h6_core
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_late_path_replication_card as h6_late


DEFAULT_OUT_PATH = ROUND_DIR / "d1_results.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.decoder_realization.d1_oracle.v1",
        "fold": 2,
        "cohorts": ["Toyoshima_Benchmark5", "HF_Venkatachalam2024", "RawRandi_clean14"],
        "arms": [
            "D1-A_PCAInverse",
            "D1-B_RidgeLinear",
            "D1-C_IndepGaussian",
            "D1-D_LowRankColored",
            "D1-E_StatefulCalcium",
        ],
        "rollout_comparison": "D1-F_AutonomousW46_vs_OracleW46",
        "num_trajectory_draws": 16,
        "acf_max_lag": 10,
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _acf_matrix(y: np.ndarray, max_lag: int = 10) -> np.ndarray:
    """Compute per-channel autocorrelation up to max_lag: returns (max_lag, C)."""
    T, C = y.shape
    yc = y - np.mean(y, axis=0, keepdims=True)
    var = np.sum(yc * yc, axis=0)
    out = np.zeros((max_lag, C), dtype=np.float64)
    valid = var > 1e-12
    for lag in range(1, max_lag + 1):
        if T <= lag:
            break
        cov = np.sum(yc[lag:] * yc[:-lag], axis=0)
        out[lag - 1, valid] = cov[valid] / var[valid]
    return out


def _offdiag_corr_matrix(y: np.ndarray) -> np.ndarray:
    """Compute (C, C) Pearson correlation matrix with zeroed invalid channels."""
    yc = y - np.mean(y, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(yc * yc, axis=0))
    safe = np.where(norms > 1e-12, norms, 1.0)
    yn = yc / safe[None, :]
    corr = yn.T @ yn
    zero_mask = norms <= 1e-12
    if np.any(zero_mask):
        corr[zero_mask, :] = 0.0
        corr[:, zero_mask] = 0.0
    return np.clip(corr, -1.0, 1.0)


def _log_psd(y: np.ndarray) -> np.ndarray:
    """Compute log power spectrum (F, C) averaged across windows or full test."""
    yc = y - np.mean(y, axis=0, keepdims=True)
    fft = np.fft.rfft(yc, axis=0)
    psd = (fft.real ** 2 + fft.imag ** 2) / float(max(y.shape[0], 1))
    return np.log(psd + 1e-8)


def _normalized_energy_score(samples: np.ndarray, target: np.ndarray) -> float:
    """Mean per-frame Energy Score normalized by sqrt(C): samples is (M, T, C), target is (T, C)."""
    M, T, C = samples.shape
    scale = math.sqrt(float(max(C, 1)))
    # Term 1: E ||Y - y||_2 / sqrt(C)
    diff1 = samples - target[None, :, :]
    t1 = float(np.mean(np.sqrt(np.sum(diff1 * diff1, axis=2) + 1e-12) / scale))
    if M < 2:
        return t1
    # Term 2: 0.5 * E ||Y - Y'||_2 / sqrt(C) over distinct pairs (i < j)
    pair_sum = 0.0
    n_pairs = 0
    for i in range(M):
        for j in range(i + 1, M):
            d = samples[i] - samples[j]
            pair_sum += float(np.mean(np.sqrt(np.sum(d * d, axis=1) + 1e-12) / scale))
            n_pairs += 1
    t2 = 0.5 * (pair_sum / float(max(n_pairs, 1)))
    return float(t1 - t2)


def _evaluate_whole_brain_arm(
    y_true: np.ndarray,
    mean_pred: np.ndarray,
    dist: Any,
    rng: np.random.Generator,
    num_draws: int = 16,
    acf_max_lag: int = 10,
) -> dict[str, float]:
    T, C = y_true.shape
    err = mean_pred - y_true
    mse = float(np.mean(err * err))
    tot = float(np.mean((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - mse / max(tot, 1e-12))

    ll = dist.log_prob_sequence(y_true, mean_seq=mean_pred)
    nll_per_ch = float(-np.mean(ll) / float(max(C, 1)))

    samples = dist.sample_sequence(mean_pred, rng=rng, num_samples=num_draws)  # (M, T, C)
    es_norm = _normalized_energy_score(samples, y_true)

    # Spatial & temporal structure averaged over draws
    obs_corr = _offdiag_corr_matrix(y_true)
    eye_mask = ~np.eye(C, dtype=bool)
    obs_acf = _acf_matrix(y_true, max_lag=acf_max_lag)
    obs_psd = _log_psd(y_true)
    obs_std = np.maximum(np.std(y_true, axis=0), 1e-6)

    corr_mses = []
    acf_mses = []
    psd_mses = []
    std_ratios = []
    for m in range(num_draws):
        ym = samples[m]
        cm = _offdiag_corr_matrix(ym)
        corr_mses.append(float(np.mean((cm[eye_mask] - obs_corr[eye_mask]) ** 2)) if C > 1 else 0.0)
        am = _acf_matrix(ym, max_lag=acf_max_lag)
        acf_mses.append(float(np.mean((am - obs_acf) ** 2)))
        pm = _log_psd(ym)
        psd_mses.append(float(np.mean((pm - obs_psd) ** 2)))
        std_ratios.append(float(np.median(np.std(ym, axis=0) / obs_std)))

    # 1D Wasserstein on pooled draws vs observed per channel (subsample channels if C > 64 for speed)
    ch_idx = np.linspace(0, C - 1, num=min(C, 48), dtype=int)
    w1_vals = [
        float(wasserstein_distance(y_true[:, c], samples[:, :, c].reshape(-1)))
        for c in ch_idx
    ]

    extreme_rate = float(np.mean(np.abs(samples) > 5.0))
    half = max(T // 2, 1)
    early_var = float(np.mean(np.var(samples[:, :half, :], axis=1)))
    late_var = float(np.mean(np.var(samples[:, half:, :], axis=1)))
    var_drift_ratio = float(late_var / max(early_var, 1e-8))

    return {
        "mse": mse,
        "r2": r2,
        "nll_per_ch": nll_per_ch,
        "es_norm": es_norm,
        "std_ratio": float(np.mean(std_ratios)),
        "wasserstein_1": float(np.mean(w1_vals)),
        "corr_mse": float(np.mean(corr_mses)),
        "acf_mse": float(np.mean(acf_mses)),
        "psd_mse": float(np.mean(psd_mses)),
        "extreme_rate": extreme_rate,
        "var_drift_ratio": var_drift_ratio,
    }


def _evaluate_record(
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    cohort_name: str,
    seed: int,
) -> dict[str, Any]:
    y = np.asarray(rec["y"], dtype=np.float64)
    edges = np.asarray(rec["edges"], dtype=np.int64)
    rate_hz = float(rec["rate_hz"])
    dt = 1.0 / rate_hz
    H = int(rec.get("H_step", h6_core.H))
    cycle_frames = int(rec.get("cycle_frames", int(edges[1] - edges[0])))

    fit_rng = fold_spec["final"]["fit_cycles"]
    cal_rng = fold_spec["final"]["calibration_cycles"]
    test_rng = fold_spec["final"]["test_cycles"]

    fit_start, fit_end = int(edges[int(fit_rng[0])]), int(edges[int(fit_rng[1])])
    cal_start, cal_end = int(edges[int(cal_rng[0])]), int(edges[int(cal_rng[1])])
    test_start, test_end = int(edges[int(test_rng[0])]), int(edges[int(test_rng[1])])

    chart = CausalPCAChart(dim=3).fit(y[fit_start:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)

    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[fit_start:fit_end], cycle_frames=cycle_frames)
    s, o = huber.transform(x)

    x_fit, s_fit, o_fit, y_fit = x[fit_start:fit_end], s[fit_start:fit_end], o[fit_start:fit_end], y_std[fit_start:fit_end]
    x_cal, s_cal, o_cal, y_cal = x[cal_start:cal_end], s[cal_start:cal_end], o[cal_start:cal_end], y_std[cal_start:cal_end]
    x_test, s_test, o_test, y_test = x[test_start:test_end], s[test_start:test_end], o[test_start:test_end], y_std[test_start:test_end]

    arms = {
        "D1-A_PCAInverse": PCAInverseDecoder(chart),
        "D1-B_RidgeLinear": RidgeLinearDecoder(),
        "D1-C_IndepGaussian": IndependentGaussianDecoder(),
        "D1-D_LowRankColored": LowRankColoredDecoder(rank_grid=(0, 4, 8, 16)),
        "D1-E_StatefulCalcium": StatefulCalciumDecoder(
            tau_grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0),
            rank_grid=(0, 4, 8, 16),
        ),
    }

    arm_metrics: dict[str, Any] = {}
    oracle_preds: dict[str, np.ndarray] = {}
    r_cal_end_stateful: np.ndarray | None = None

    for arm_name, dec in arms.items():
        dec.fit(x_fit, s_fit, o_fit, y_fit, x_cal, s_cal, o_cal, y_cal, dt=dt)
        if arm_name == "D1-E_StatefulCalcium":
            _, r_cal_end_stateful = dec.predict_mean_sequence(
                x_cal, s_cal, o_cal, dt=dt, s_prev_init=s[cal_start - 1]
            )
            mean_test, _ = dec.predict_mean_sequence(
                x_test, s_test, o_test, dt=dt, r0=r_cal_end_stateful, s_prev_init=s[test_start - 1]
            )
        else:
            mean_test, _ = dec.predict_mean_sequence(
                x_test, s_test, o_test, dt=dt, s_prev_init=s[test_start - 1]
            )
        dist_test = dec.distribution(mean_test)
        # Common random numbers across arms within a recording for clean paired comparisons
        rng = np.random.default_rng(seed)
        metrics = _evaluate_whole_brain_arm(y_test, mean_test, dist_test, rng=rng, num_draws=16, acf_max_lag=10)
        if hasattr(dec, "tau_per_channel_") and dec.tau_per_channel_ is not None:
            metrics["median_tau_s"] = float(np.median(dec.tau_per_channel_))
        if hasattr(dec, "low_rank_factor_") and dec.low_rank_factor_ is not None:
            metrics["selected_rank"] = int(dec.low_rank_factor_.shape[1])
        else:
            metrics["selected_rank"] = 0
        arm_metrics[arm_name] = metrics
        oracle_preds[arm_name] = mean_test

    # D1-F: Autonomous 6H macro rollout vs Oracle on matched W_46 (steps 4, 5, 6) frames
    macro = SlowFastLinearMacro(step_frames=H).fit(
        x_full=x, s_full=s, o_full=o, fit_end=fit_end, cal_end=cal_end, eval_steps=(4, 5, 6)
    )
    origins = np.arange(max(test_start, H), test_end - 6 * H, H, dtype=np.int64)
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_idx = (origins[:, None] + w46_offsets[None, :]).reshape(-1)
    y_w46_true = y_std[w46_idx]

    dec_d = arms["D1-D_LowRankColored"]
    dec_e = arms["D1-E_StatefulCalcium"]
    oracle_d_w46 = oracle_preds["D1-D_LowRankColored"][w46_idx - test_start]
    oracle_e_w46 = oracle_preds["D1-E_StatefulCalcium"][w46_idx - test_start]

    roll_d_preds = []
    roll_e_preds = []
    for u in origins:
        x_roll, s_roll, o_roll = macro.rollout_autonomous(
            x[u], x[u - H], s[u], s[u - H], o[u], n_steps=6
        )
        # Note: D1-D/E were fit at frame resolution; macro rollout advances at H-step macro resolution
        md, _ = dec_d.predict_mean_sequence(
            x_roll, s_roll, o_roll, dt=dt * H, s_prev_init=s[u]
        )
        me, _ = dec_e.predict_mean_sequence(
            x_roll, s_roll, o_roll, dt=dt * H, r0=y_std[u], s_prev_init=s[u]
        )
        roll_d_preds.append(md[3:6])
        roll_e_preds.append(me[3:6])
    roll_d_w46 = np.concatenate(roll_d_preds, axis=0)
    roll_e_w46 = np.concatenate(roll_e_preds, axis=0)

    def _w46_summary(pred: np.ndarray) -> dict[str, float]:
        mse = float(np.mean((pred - y_w46_true) ** 2))
        tot = float(np.mean((y_w46_true - np.mean(y_w46_true, axis=0, keepdims=True)) ** 2))
        C_loc = y_w46_true.shape[1]
        eye_mask = ~np.eye(C_loc, dtype=bool)
        cm = _offdiag_corr_matrix(pred)
        ct = _offdiag_corr_matrix(y_w46_true)
        corr_mse = float(np.mean((cm[eye_mask] - ct[eye_mask]) ** 2)) if C_loc > 1 else 0.0
        return {"mse": mse, "r2": float(1.0 - mse / max(tot, 1e-12)), "corr_mse": corr_mse}

    return {
        "record_id": str(rec["record_id"]),
        "cohort": cohort_name,
        "channels": int(y.shape[1]),
        "rate_hz": rate_hz,
        "H_step": H,
        "pca3_ev_fit": float(chart.explained_variance_ratio_ or 0.0),
        "test_frames": int(test_end - test_start),
        "w46_origins": int(origins.size),
        "arms": arm_metrics,
        "d1_f_w46": {
            "oracle_D": _w46_summary(oracle_d_w46),
            "rollout_D": _w46_summary(roll_d_w46),
            "oracle_E": _w46_summary(oracle_e_w46),
            "rollout_E": _w46_summary(roll_e_w46),
        },
    }


def _aggregate_cohort(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    arm_names = list(records[0]["arms"].keys())
    metric_keys = list(records[0]["arms"][arm_names[0]].keys())
    arms_agg: dict[str, Any] = {}
    for arm in arm_names:
        arms_agg[arm] = {
            k: {
                "mean": float(np.mean([r["arms"][arm][k] for r in records])),
                "median": float(np.median([r["arms"][arm][k] for r in records])),
            }
            for k in metric_keys
        }

    # Paired comparisons: D1-E vs D1-D, D1-D vs D1-C, D1-B vs D1-A
    def _paired(lhs: str, rhs: str, key: str) -> dict[str, Any]:
        diffs = [float(r["arms"][lhs][key] - r["arms"][rhs][key]) for r in records]
        wins = sum(1 for d in diffs if d < 0.0)
        return {"mean_diff": float(np.mean(diffs)), "median_diff": float(np.median(diffs)), "wins_lt0": wins, "n": len(diffs)}

    w46_keys = ("oracle_D", "rollout_D", "oracle_E", "rollout_E")
    w46_agg = {
        wk: {
            mk: float(np.mean([r["d1_f_w46"][wk][mk] for r in records]))
            for mk in ("mse", "r2", "corr_mse")
        }
        for wk in w46_keys
    }

    return {
        "n_records": len(records),
        "mean_channels": float(np.mean([r["channels"] for r in records])),
        "mean_pca3_ev_fit": float(np.mean([r["pca3_ev_fit"] for r in records])),
        "arms": arms_agg,
        "paired": {
            "D1-E_vs_D1-D_mse": _paired("D1-E_StatefulCalcium", "D1-D_LowRankColored", "mse"),
            "D1-E_vs_D1-D_acf_mse": _paired("D1-E_StatefulCalcium", "D1-D_LowRankColored", "acf_mse"),
            "D1-E_vs_D1-D_nll": _paired("D1-E_StatefulCalcium", "D1-D_LowRankColored", "nll_per_ch"),
            "D1-D_vs_D1-C_nll": _paired("D1-D_LowRankColored", "D1-C_IndepGaussian", "nll_per_ch"),
            "D1-D_vs_D1-C_corr_mse": _paired("D1-D_LowRankColored", "D1-C_IndepGaussian", "corr_mse"),
            "D1-D_vs_D1-C_acf_mse": _paired("D1-D_LowRankColored", "D1-C_IndepGaussian", "acf_mse"),
            "D1-B_vs_D1-A_mse": _paired("D1-B_RidgeLinear", "D1-A_PCAInverse", "mse"),
        },
        "d1_f_w46": w46_agg,
    }


def run_d1(output_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.time()
    proto = frozen_protocol_descriptor()
    seed_base = int(proto["spec"]["seed"])

    records_by_cohort: dict[str, list[dict[str, Any]]] = {
        "Toyoshima_Benchmark5": [],
        "HF_Venkatachalam2024": [],
        "RawRandi_clean14": [],
    }

    # 1. Toyoshima Benchmark 5
    b1_proto = h6_core.strict_json_load(
        h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
    )
    manifest_rows = h6_late.load_manifest_records()
    for idx, rid in enumerate(h6_late.ALL_RECORDS):
        rec = h6_late.load_verified_record(str(rid), manifest_rows[str(rid)], b1_proto)
        fold_spec = next(
            f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == 2
        )
        # Ensure test_cycles extends to n_cycles
        fold_spec = {
            "final": {
                "fit_cycles": list(fold_spec["final"]["fit_cycles"]),
                "calibration_cycles": list(fold_spec["final"]["calibration_cycles"]),
                "test_cycles": [int(fold_spec["final"]["test_cycles"][0]), int(rec["n_cycles"])],
            }
        }
        records_by_cohort["Toyoshima_Benchmark5"].append(
            _evaluate_record(rec, fold_spec, "Toyoshima_Benchmark5", seed=seed_base + idx)
        )

    # 2. Venkatachalam2024
    venk_entries = h6_c15.list_hf_origin_candidates("Venkatachalam2024")
    for idx, entry in enumerate(venk_entries):
        rec = h6_c15.load_hf_record_from_entry(entry)
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        records_by_cohort["HF_Venkatachalam2024"].append(
            _evaluate_record(rec, fold_spec, "HF_Venkatachalam2024", seed=seed_base + 100 + idx)
        )

    # 3. RawRandi clean14 (opto_mode="none")
    randi_entries = h6_c15.list_raw_randi_candidates(stratum="clean14")
    for idx, entry in enumerate(randi_entries):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="none")
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        records_by_cohort["RawRandi_clean14"].append(
            _evaluate_record(rec, fold_spec, "RawRandi_clean14", seed=seed_base + 200 + idx)
        )

    summary = {cohort: _aggregate_cohort(recs) for cohort, recs in records_by_cohort.items()}
    payload = {
        "schema": "magi_d.d1_oracle_results.v1",
        "protocol": proto,
        "elapsed_s": float(time.time() - t0),
        "summary": summary,
        "records": records_by_cohort,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D1 Real-State Whole-Brain Decoder Oracle Bake-off.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    res = run_d1(output_path=args.output)
    print(f"Completed D1 in {res['elapsed_s']:.2f}s (protocol_sha256={res['protocol']['protocol_sha256'][:16]})")
    for cname, agg in res["summary"].items():
        print(f"\n=== {cname} (n={agg['n_records']}, mean_C={agg['mean_channels']:.1f}, PCA3_EV={agg['mean_pca3_ev_fit']:.3f}) ===")
        for arm, vals in agg["arms"].items():
            print(
                f"  {arm:22s}: MSE={vals['mse']['mean']:.4f} R2={vals['r2']['mean']:.4f} "
                f"NLL/ch={vals['nll_per_ch']['mean']:.4f} ES={vals['es_norm']['mean']:.4f} "
                f"CorrMSE={vals['corr_mse']['mean']:.4f} ACFMSE={vals['acf_mse']['mean']:.4f} "
                f"StdR={vals['std_ratio']['mean']:.3f} W1={vals['wasserstein_1']['mean']:.4f}"
            )
        w = agg["d1_f_w46"]
        print(
            f"  [W_46 Gap] Oracle_D MSE={w['oracle_D']['mse']:.4f} (Corr={w['oracle_D']['corr_mse']:.4f}) -> "
            f"Rollout_D MSE={w['rollout_D']['mse']:.4f} (Corr={w['rollout_D']['corr_mse']:.4f}) | "
            f"Oracle_E MSE={w['oracle_E']['mse']:.4f} -> Rollout_E MSE={w['rollout_E']['mse']:.4f}"
        )


if __name__ == "__main__":
    main()

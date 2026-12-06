"""D2: Orthogonal slow anchor + spatially coupled colored residual bake-off."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for p in (REPO_ROOT, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    CoupledNoAnchorDecoder,
    ObservationDistribution,
    OrthogonalCoupledDecoder,
    OrthogonalStatefulDecoder,
    SlowFastLinearMacro,
    StatefulCalciumDecoder,
    orthogonal_residual_std,
)
from decoder.dynamical_decoder import _fit_ar1_and_lowrank_noise
import h6_core
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_late_path_replication_card as h6_late
import d1_real_state_decoder_oracle as d1

DEFAULT_OUT_PATH = ROUND_DIR / "d2_results.json"
DEFAULT_BUDGET_PATH = ROUND_DIR / "d2_variance_budget.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.d2_orthogonal_coupled.v2",
        "fold": 2,
        "cohorts": ["Toyoshima_Benchmark5", "HF_Venkatachalam2024", "RawRandi_clean14"],
        "arms": [
            "D2-0_StatefulBaseline",
            "D2-A_OrthogonalStateful",
            "D2-B_OrthogonalCoupled",
            "D2-B-noanchor",
            "NaiveLag1",
            "PCA3_Plus_Lag1Perp",
        ],
        "w46_arms": [
            "NaiveOriginPersist_W46",
            "D2-0_OracleMacro_W46",
            "D2-0_AutoRollout_W46",
            "D2-A_OracleMacro_PersistAnchor_W46",
            "D2-A_AutoRollout_PersistAnchor_W46",
            "D2-A_AutoRollout_OUAnchor_W46",
        ],
        "num_trajectory_draws": 16,
        "acf_max_lag": 10,
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _load_cohort_records() -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {
        "Toyoshima_Benchmark5": [],
        "HF_Venkatachalam2024": [],
        "RawRandi_clean14": [],
    }
    b1_proto = h6_core.strict_json_load(
        h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
    )
    manifest_rows = h6_late.load_manifest_records()
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(str(rid), manifest_rows[str(rid)], b1_proto)
        fold_spec = next(
            f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == 2
        )
        fold_spec = {
            "final": {
                "fit_cycles": list(fold_spec["final"]["fit_cycles"]),
                "calibration_cycles": list(fold_spec["final"]["calibration_cycles"]),
                "test_cycles": [int(fold_spec["final"]["test_cycles"][0]), int(rec["n_cycles"])],
            }
        }
        records["Toyoshima_Benchmark5"].append(
            {"cohort": "Toyoshima_Benchmark5", "record": rec, "fold_spec": fold_spec}
        )

    for entry in h6_c15.list_hf_origin_candidates("Venkatachalam2024"):
        rec = h6_c15.load_hf_record_from_entry(entry)
        records["HF_Venkatachalam2024"].append(
            {"cohort": "HF_Venkatachalam2024", "record": rec, "fold_spec": h6_c15.build_fold_spec(2, int(rec["n_cycles"]))}
        )

    for entry in h6_c15.list_raw_randi_candidates(stratum="clean14"):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="none")
        records["RawRandi_clean14"].append(
            {"cohort": "RawRandi_clean14", "record": rec, "fold_spec": h6_c15.build_fold_spec(2, int(rec["n_cycles"]))}
        )
    return records


def _split_indices(edges: np.ndarray, fold_spec: Mapping[str, Any]) -> tuple[int, int, int, int]:
    fin = fold_spec["final"]
    fit_start, fit_end = int(edges[int(fin["fit_cycles"][0])]), int(edges[int(fin["fit_cycles"][1])])
    cal_start, cal_end = int(edges[int(fin["calibration_cycles"][0])]), int(edges[int(fin["calibration_cycles"][1])])
    test_start, test_end = int(edges[int(fin["test_cycles"][0])]), int(edges[int(fin["test_cycles"][1])])
    return fit_start, fit_end, cal_start, cal_end, test_start, test_end


def _prepare_record(rec: Mapping[str, Any], fold_spec: Mapping[str, Any]):
    y = np.asarray(rec["y"], dtype=np.float64)
    edges = np.asarray(rec["edges"], dtype=np.int64)
    dt = 1.0 / float(rec["rate_hz"])
    cycle_frames = int(rec.get("cycle_frames", int(edges[1] - edges[0])))
    fit_start, fit_end, cal_start, cal_end, test_start, test_end = _split_indices(edges, fold_spec)
    chart = CausalPCAChart(dim=3).fit(y[fit_start:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(
        x[fit_start:fit_end], cycle_frames=cycle_frames
    )
    s, o = huber.transform(x)
    return {
        "y": y,
        "y_std": y_std,
        "x": x,
        "s": s,
        "o": o,
        "dt": dt,
        "fit_start": fit_start,
        "fit_end": fit_end,
        "cal_start": cal_start,
        "cal_end": cal_end,
        "test_start": test_start,
        "test_end": test_end,
        "chart": chart,
        "pca3_ev_fit": float(chart.explained_variance_ratio_ or 0.0),
    }


def _variance_budget(rec: Mapping[str, Any], fold_spec: Mapping[str, Any]) -> dict[str, Any]:
    p = _prepare_record(rec, fold_spec)
    y_std, chart = p["y_std"], p["chart"]
    fs, fe, cs, ce, ts, te = (
        p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    )
    anchor = OrthogonalStatefulDecoder().anchor
    anchor.fit(chart, y_std[fs:fe], y_std[cs:ce], dt=p["dt"])
    from decoder import orthogonal_residual_std

    z_fit = orthogonal_residual_std(chart, y_std[fs:fe])
    z_cal = orthogonal_residual_std(chart, y_std[cs:ce])
    z_test = orthogonal_residual_std(chart, y_std[ts:te])
    o_fit, state_fit = anchor.predict_sequence(z_fit)
    o_cal, state_cal = anchor.predict_sequence(z_cal, o0=state_fit)
    o_test, _ = anchor.predict_sequence(z_test, o0=state_cal)
    x_test = p["x"][ts:te]
    y_test = y_std[ts:te]
    tot_var = float(np.mean((y_test - np.mean(y_test, axis=0, keepdims=True)) ** 2))
    fit_mean_pred = np.repeat(np.mean(y_std[fs:fe], axis=0, keepdims=True), y_test.shape[0], axis=0)
    fit_mean_mse = float(np.mean((y_test - fit_mean_pred) ** 2))
    pca_pred = chart.inverse_standard(x_test)
    pca_mse = float(np.mean((y_test - pca_pred) ** 2))
    pca_anchor_mse = float(np.mean((y_test - (pca_pred + o_test)) ** 2))
    z_var = np.maximum(np.var(z_test, axis=0), 1e-12)
    o_var = np.var(o_test, axis=0)
    return {
        "record_id": str(rec["record_id"]),
        "channels": int(y_std.shape[1]),
        "pca3_ev_fit": p["pca3_ev_fit"],
        "test_total_var": tot_var,
        "test_var_over_fit_var": float(tot_var),
        "fit_mean_mse": fit_mean_mse,
        "pca3_only_mse": pca_mse,
        "pca3_plus_anchor_mse": pca_anchor_mse,
        "anchor_mse_reduction_frac": float((pca_mse - pca_anchor_mse) / max(pca_mse, 1e-12)),
        "z_perp_var_over_test_var": float(np.mean(z_var) / max(tot_var, 1e-12)),
        "orthogonal_anchor_variance_ratio_test": float(np.mean(o_var / z_var)),
        "selected_tau_s": float(anchor.tau_ or 0.0),
        "slow_variance_ratio_by_tau_test": anchor.slow_variance_ratio_by_tau(z_test),
    }


def _fit_and_predict_baseline(p, seed: int) -> tuple[np.ndarray, Any]:
    fs, fe, cs, ce, ts, te = (
        p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    )
    dec = StatefulCalciumDecoder(tau_grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0), rank_grid=(0, 4, 8, 16))
    dec.fit(
        p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], p["y_std"][fs:fe],
        p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], p["y_std"][cs:ce],
        dt=p["dt"],
    )
    _, r_cal_end = dec.predict_mean_sequence(
        p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=p["dt"], s_prev_init=p["s"][cs - 1]
    )
    mean, _ = dec.predict_mean_sequence(
        p["x"][ts:te], p["s"][ts:te], p["o"][ts:te], dt=p["dt"],
        r0=r_cal_end, s_prev_init=p["s"][ts - 1],
    )
    return mean, dec


def _fit_and_predict_d2(p, cls, seed: int):
    fs, fe, cs, ce, ts, te = (
        p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    )
    dec = cls(rank_grid=(4, 8, 16), temp_grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0))
    dec.fit(
        p["chart"],
        p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=p["dt"],
    )
    cal_mean, (r_cal_end, o_cal_end) = dec.predict_mean_sequence(
        p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=p["dt"], s_prev_init=p["s"][cs - 1],
    )
    mean, _ = dec.predict_mean_sequence(
        p["chart"], p["y_std"][ts:te], p["x"][ts:te], p["s"][ts:te], p["o"][ts:te],
        dt=p["dt"], o_perp0=o_cal_end, r0=r_cal_end, s_prev_init=p["s"][ts - 1],
    )
    return mean, dec, cal_mean


def _interp_macro_steps(prev: np.ndarray, curr: np.ndarray, n_sub: int) -> np.ndarray:
    """Linear interpolation from prev (exclusive) to curr (inclusive) over n_sub frames."""
    frac = np.arange(1, n_sub + 1, dtype=np.float64)[:, None] / float(n_sub)
    return prev[None, :] + frac * (curr - prev)[None, :]


def _substep_macro(
    x0: np.ndarray,
    s0: np.ndarray,
    o0: np.ndarray,
    x_roll: np.ndarray,
    s_roll: np.ndarray,
    o_roll: np.ndarray,
    H: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_sub, s_sub, o_sub = [], [], []
    px, ps, po = x0, s0, o0
    for k in range(x_roll.shape[0]):
        x_sub.append(_interp_macro_steps(px, x_roll[k], H))
        s_sub.append(_interp_macro_steps(ps, s_roll[k], H))
        o_sub.append(_interp_macro_steps(po, o_roll[k], H))
        px, ps, po = x_roll[k], s_roll[k], o_roll[k]
    return np.concatenate(x_sub, axis=0), np.concatenate(s_sub, axis=0), np.concatenate(o_sub, axis=0)


def _w46_summary(pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((pred - y_true) ** 2))
    tot = float(np.mean((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    C_loc = y_true.shape[1]
    eye_mask = ~np.eye(C_loc, dtype=bool)
    cm = d1._offdiag_corr_matrix(pred)
    ct = d1._offdiag_corr_matrix(y_true)
    corr_mse = float(np.mean((cm[eye_mask] - ct[eye_mask]) ** 2)) if C_loc > 1 else 0.0
    return {"mse": mse, "r2": float(1.0 - mse / max(tot, 1e-12)), "corr_mse": corr_mse}


def _evaluate_record(rec: Mapping[str, Any], fold_spec: Mapping[str, Any], cohort: str, seed: int) -> dict[str, Any]:
    p = _prepare_record(rec, fold_spec)
    fs, fe, cs, ce, ts, te = (
        p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    )
    y_test = p["y_std"][ts:te]
    true_extreme_rate = float(np.mean(np.abs(y_test) > 5.0))
    arms: dict[str, Any] = {}

    def _stability_fields(mean_pred: np.ndarray, dist: Any, metrics: dict[str, Any]) -> None:
        samples = dist.sample_sequence(mean_pred, rng=np.random.default_rng(seed), num_samples=16)
        metrics["true_extreme_rate"] = true_extreme_rate
        metrics["excess_extreme_rate"] = float(metrics["extreme_rate"] - true_extreme_rate)
        metrics["residual_extreme_rate"] = float(np.mean(np.abs(samples - mean_pred[None, :, :]) > 5.0))

    mean0, dec0 = _fit_and_predict_baseline(p, seed)
    dist0 = dec0.distribution(mean0)
    arms["D2-0_StatefulBaseline"] = d1._evaluate_whole_brain_arm(
        y_test, mean0, dist0, rng=np.random.default_rng(seed), num_draws=16, acf_max_lag=10
    )
    _stability_fields(mean0, dist0, arms["D2-0_StatefulBaseline"])
    arms["D2-0_StatefulBaseline"].update(
        {
            "median_tau_s": float(np.median(dec0.tau_per_channel_)),
            "selected_rank": 0 if dec0.low_rank_factor_ is None else int(dec0.low_rank_factor_.shape[1]),
            "orthogonal_variance_ratio": 0.0,
            "phi_spectral_radius": 0.0,
        }
    )

    fitted_d2: dict[str, Any] = {}
    for arm_name, cls in (
        ("D2-A_OrthogonalStateful", OrthogonalStatefulDecoder),
        ("D2-B_OrthogonalCoupled", OrthogonalCoupledDecoder),
        ("D2-B-noanchor", CoupledNoAnchorDecoder),
    ):
        mean, dec, _ = _fit_and_predict_d2(p, cls, seed)
        fitted_d2[arm_name] = dec
        dist = dec.distribution(mean)
        metrics = d1._evaluate_whole_brain_arm(
            y_test, mean, dist, rng=np.random.default_rng(seed), num_draws=16, acf_max_lag=10
        )
        _stability_fields(mean, dist, metrics)
        metrics.update(
            {
                "median_tau_s": float(np.median(dec.tau_per_channel_)),
                "selected_rank": int(dec.selected_rank),
                "orthogonal_variance_ratio": float(dec.orthogonal_variance_ratio_),
                "phi_spectral_radius": float(dec.phi_spectral_radius),
                "slow_variance_ratio_by_tau": dec.slow_variance_ratio_,
            }
        )
        arms[arm_name] = metrics

    # Track A matched-information 1-step full-channel baselines.
    y_fit = p["y_std"][fs:fe]
    y_cal = p["y_std"][cs:ce]
    lag1_fit = np.vstack([y_fit[:1], y_fit[:-1]])
    lag1_cal = p["y_std"][cs - 1 : ce - 1] if cs > 0 else np.vstack([y_cal[:1], y_cal[:-1]])
    lag1_test = p["y_std"][ts - 1 : te - 1] if ts > 0 else np.vstack([y_test[:1], y_test[:-1]])
    d_naive, _, _, _ = _fit_ar1_and_lowrank_noise(
        y_fit - lag1_fit, y_cal - lag1_cal,
        rank_grid=(0,), temp_grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0), use_ar1=False,
    )
    dist_naive = ObservationDistribution(mean=lag1_test, diag_std=d_naive)
    arms["NaiveLag1"] = d1._evaluate_whole_brain_arm(
        y_test, lag1_test, dist_naive, rng=np.random.default_rng(seed), num_draws=16, acf_max_lag=10
    )
    _stability_fields(lag1_test, dist_naive, arms["NaiveLag1"])
    arms["NaiveLag1"].update({"median_tau_s": 0.0, "selected_rank": 0, "orthogonal_variance_ratio": 0.0, "phi_spectral_radius": 0.0})

    z_full = orthogonal_residual_std(p["chart"], p["y_std"])
    pca_fit = p["chart"].inverse_standard(p["x"][fs:fe])
    pca_cal = p["chart"].inverse_standard(p["x"][cs:ce])
    pca_test = p["chart"].inverse_standard(p["x"][ts:te])
    z_lag_fit = np.vstack([z_full[fs : fs + 1], z_full[fs : fe - 1]])
    z_lag_cal = z_full[cs - 1 : ce - 1] if cs > 0 else np.vstack([z_full[cs : cs + 1], z_full[cs : ce - 1]])
    z_lag_test = z_full[ts - 1 : te - 1] if ts > 0 else np.vstack([z_full[ts : ts + 1], z_full[ts : te - 1]])
    p3l1_fit = pca_fit + z_lag_fit
    p3l1_cal = pca_cal + z_lag_cal
    p3l1_test = pca_test + z_lag_test
    d_p3l1, _, _, _ = _fit_ar1_and_lowrank_noise(
        y_fit - p3l1_fit, y_cal - p3l1_cal,
        rank_grid=(0,), temp_grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0), use_ar1=False,
    )
    dist_p3l1 = ObservationDistribution(mean=p3l1_test, diag_std=d_p3l1)
    arms["PCA3_Plus_Lag1Perp"] = d1._evaluate_whole_brain_arm(
        y_test, p3l1_test, dist_p3l1, rng=np.random.default_rng(seed), num_draws=16, acf_max_lag=10
    )
    _stability_fields(p3l1_test, dist_p3l1, arms["PCA3_Plus_Lag1Perp"])
    arms["PCA3_Plus_Lag1Perp"].update({"median_tau_s": 0.0, "selected_rank": 0, "orthogonal_variance_ratio": 0.0, "phi_spectral_radius": 0.0})

    # Track B: strictly open-loop W_46 (6H ahead) evaluation with ZERO test-y assimilation inside (u, u+6H].
    H = int(rec.get("H_step", h6_core.H))
    origins = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
    w46_open_loop: dict[str, Any] = {}
    if origins.size > 0:
        macro = SlowFastLinearMacro(step_frames=H).fit(
            x_full=p["x"], s_full=p["s"], o_full=p["o"], fit_end=fe, cal_end=ce, eval_steps=(4, 5, 6)
        )
        dec_A = fitted_d2["D2-A_OrthogonalStateful"]
        r_prefix_0, _ = dec0.predict_mean_sequence(p["x"][:te], p["s"][:te], p["o"][:te], dt=p["dt"])
        r_prefix_A, _ = dec_A.stateful.predict_mean_sequence(p["x"][:te], p["s"][:te], p["o"][:te], dt=p["dt"])
        o_perp_pred_prefix, _ = dec_A.anchor.predict_sequence(z_full[:te])
        w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
        w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
        preds_w46: dict[str, list[np.ndarray]] = {
            "NaiveOriginPersist_W46": [],
            "D2-0_OracleMacro_W46": [],
            "D2-0_AutoRollout_W46": [],
            "D2-A_OracleMacro_PersistAnchor_W46": [],
            "D2-A_AutoRollout_PersistAnchor_W46": [],
            "D2-A_AutoRollout_OUAnchor_W46": [],
        }
        truth_w46 = []
        for u in origins:
            truth_w46.append(p["y_std"][u + w46_offsets])
            preds_w46["NaiveOriginPersist_W46"].append(np.repeat(p["y_std"][u : u + 1], 3, axis=0))

            x_o = p["x"][u + 1 : u + 6 * H + 1]
            s_o = p["s"][u + 1 : u + 6 * H + 1]
            o_o = p["o"][u + 1 : u + 6 * H + 1]
            o_perp_u = dec_A.anchor.step(o_perp_pred_prefix[u], z_full[u])

            r0_o, _ = dec0.predict_mean_sequence(x_o, s_o, o_o, dt=p["dt"], r0=r_prefix_0[u], s_prev_init=p["s"][u])
            rA_o, _ = dec_A.stateful.predict_mean_sequence(x_o, s_o, o_o, dt=p["dt"], r0=r_prefix_A[u], s_prev_init=p["s"][u])
            preds_w46["D2-0_OracleMacro_W46"].append(r0_o[w46_local])
            preds_w46["D2-A_OracleMacro_PersistAnchor_W46"].append(rA_o[w46_local] + o_perp_u[None, :])

            x_roll, s_roll, o_roll = macro.rollout_autonomous(
                p["x"][u], p["x"][u - H], p["s"][u], p["s"][u - H], p["o"][u], n_steps=6
            )
            x_sub, s_sub, o_sub = _substep_macro(
                p["x"][u], p["s"][u], p["o"][u], x_roll, s_roll, o_roll, H
            )
            r0_r, _ = dec0.predict_mean_sequence(x_sub, s_sub, o_sub, dt=p["dt"], r0=r_prefix_0[u], s_prev_init=p["s"][u])
            rA_r, _ = dec_A.stateful.predict_mean_sequence(x_sub, s_sub, o_sub, dt=p["dt"], r0=r_prefix_A[u], s_prev_init=p["s"][u])
            o_perp_ou = dec_A.anchor.rollout(o_perp_u, 6 * H, rng=None, persist=False)
            preds_w46["D2-0_AutoRollout_W46"].append(r0_r[w46_local])
            preds_w46["D2-A_AutoRollout_PersistAnchor_W46"].append(rA_r[w46_local] + o_perp_u[None, :])
            preds_w46["D2-A_AutoRollout_OUAnchor_W46"].append((rA_r + o_perp_ou)[w46_local])

        y_w46_true = np.concatenate(truth_w46, axis=0)
        for k_arm, chunks in preds_w46.items():
            w46_open_loop[k_arm] = _w46_summary(np.concatenate(chunks, axis=0), y_w46_true)

    # Test-split orthogonal variance diagnostics.
    z_test = orthogonal_residual_std(p["chart"], y_test)
    anchor = fitted_d2["D2-A_OrthogonalStateful"].anchor
    z_fit = orthogonal_residual_std(p["chart"], p["y_std"][fs:fe])
    z_cal = orthogonal_residual_std(p["chart"], p["y_std"][cs:ce])
    _, state_fit = anchor.predict_sequence(z_fit)
    _, state_cal = anchor.predict_sequence(z_cal, o0=state_fit)
    o_test, _ = anchor.predict_sequence(z_test, o0=state_cal)
    budget = {
        "orthogonal_variance_ratio_test": float(np.mean(np.var(o_test, axis=0) / np.maximum(np.var(z_test, axis=0), 1e-12))),
        "z_perp_var_over_test_var": float(np.mean(np.var(z_test, axis=0)) / max(np.mean((y_test - np.mean(y_test, axis=0, keepdims=True)) ** 2), 1e-12)),
        "selected_tau_s": float(anchor.tau_ or 0.0),
    }

    return {
        "record_id": str(rec["record_id"]),
        "cohort": cohort,
        "channels": int(y_test.shape[1]),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": H,
        "pca3_ev_fit": p["pca3_ev_fit"],
        "test_frames": int(te - ts),
        "w46_origins": int(origins.size),
        "variance_budget": budget,
        "arms": arms,
        "w46_open_loop": w46_open_loop,
    }


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    arm_names = list(records[0]["arms"].keys())
    metric_keys = [k for k in records[0]["arms"][arm_names[0]].keys() if isinstance(records[0]["arms"][arm_names[0]][k], (int, float))]
    agg: dict[str, Any] = {}
    for arm in arm_names:
        agg[arm] = {
            k: {
                "mean": float(np.mean([r["arms"][arm][k] for r in records])),
                "median": float(np.median([r["arms"][arm][k] for r in records])),
            }
            for k in metric_keys
        }

    def _paired(lhs: str, rhs: str, key: str) -> dict[str, Any]:
        diffs = [float(r["arms"][lhs][key] - r["arms"][rhs][key]) for r in records]
        return {
            "mean_diff": float(np.mean(diffs)),
            "median_diff": float(np.median(diffs)),
            "wins_lt0": int(sum(d < 0.0 for d in diffs)),
            "n": len(diffs),
        }

    w46_recs = [r for r in records if r.get("w46_open_loop")]
    w46_agg: dict[str, Any] = {}
    if w46_recs:
        w46_arms = list(w46_recs[0]["w46_open_loop"].keys())
        for warm in w46_arms:
            w46_agg[warm] = {
                mk: {
                    "mean": float(np.mean([r["w46_open_loop"][warm][mk] for r in w46_recs])),
                    "median": float(np.median([r["w46_open_loop"][warm][mk] for r in w46_recs])),
                }
                for mk in ("mse", "r2", "corr_mse")
            }

    return {
        "n_records": len(records),
        "mean_channels": float(np.mean([r["channels"] for r in records])),
        "mean_pca3_ev_fit": float(np.mean([r["pca3_ev_fit"] for r in records])),
        "arms": agg,
        "w46_open_loop": w46_agg,
        "paired": {
            "D2-A_vs_D2-0_mse": _paired("D2-A_OrthogonalStateful", "D2-0_StatefulBaseline", "mse"),
            "D2-A_vs_D2-0_nll": _paired("D2-A_OrthogonalStateful", "D2-0_StatefulBaseline", "nll_per_ch"),
            "D2-A_vs_D2-0_corr_mse": _paired("D2-A_OrthogonalStateful", "D2-0_StatefulBaseline", "corr_mse"),
            "D2-A_vs_D2-0_acf_mse": _paired("D2-A_OrthogonalStateful", "D2-0_StatefulBaseline", "acf_mse"),
            "D2-A_vs_NaiveLag1_mse": _paired("D2-A_OrthogonalStateful", "NaiveLag1", "mse"),
            "D2-A_vs_NaiveLag1_nll": _paired("D2-A_OrthogonalStateful", "NaiveLag1", "nll_per_ch"),
            "D2-A_vs_PCA3PlusLag1Perp_mse": _paired("D2-A_OrthogonalStateful", "PCA3_Plus_Lag1Perp", "mse"),
            "D2-A_vs_PCA3PlusLag1Perp_nll": _paired("D2-A_OrthogonalStateful", "PCA3_Plus_Lag1Perp", "nll_per_ch"),
            "D2-B_vs_D2-0_mse": _paired("D2-B_OrthogonalCoupled", "D2-0_StatefulBaseline", "mse"),
            "D2-B_vs_D2-A_mse": _paired("D2-B_OrthogonalCoupled", "D2-A_OrthogonalStateful", "mse"),
            "D2-B_vs_D2-0_corr_mse": _paired("D2-B_OrthogonalCoupled", "D2-0_StatefulBaseline", "corr_mse"),
            "D2-B_vs_D2-A_corr_mse": _paired("D2-B_OrthogonalCoupled", "D2-A_OrthogonalStateful", "corr_mse"),
            "D2-B_vs_D2-0_acf_mse": _paired("D2-B_OrthogonalCoupled", "D2-0_StatefulBaseline", "acf_mse"),
            "D2-B_vs_D2-A_acf_mse": _paired("D2-B_OrthogonalCoupled", "D2-A_OrthogonalStateful", "acf_mse"),
            "D2-B_vs_D2-0_nll": _paired("D2-B_OrthogonalCoupled", "D2-0_StatefulBaseline", "nll_per_ch"),
            "D2-B_vs_D2-A_nll": _paired("D2-B_OrthogonalCoupled", "D2-A_OrthogonalStateful", "nll_per_ch"),
        },
        "variance_budget": {
            "mean_orthogonal_variance_ratio_test": float(np.mean([r["variance_budget"]["orthogonal_variance_ratio_test"] for r in records])),
            "mean_z_perp_var_over_test_var": float(np.mean([r["variance_budget"]["z_perp_var_over_test_var"] for r in records])),
        },
    }


def run_d2(output_path: Path = DEFAULT_OUT_PATH, budget_path: Path = DEFAULT_BUDGET_PATH, budget_only: bool = False) -> dict[str, Any]:
    t0 = time.time()
    proto = frozen_protocol_descriptor()
    seed_base = int(proto["spec"]["seed"])
    cohorts = _load_cohort_records()

    if budget_only:
        budget_records = []
        for cohort, entries in cohorts.items():
            for idx, entry in enumerate(entries):
                if cohort != "HF_Venkatachalam2024" and cohort != "RawRandi_clean14":
                    continue
                budget_records.append(_variance_budget(entry["record"], entry["fold_spec"]))
        payload = {
            "schema": "magi_d.d2_variance_budget.v1",
            "protocol": proto,
            "elapsed_s": float(time.time() - t0),
            "records": budget_records,
        }
        budget_path.parent.mkdir(parents=True, exist_ok=True)
        budget_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    records_by_cohort: dict[str, list[dict[str, Any]]] = {k: [] for k in cohorts}
    for cohort, entries in cohorts.items():
        for idx, entry in enumerate(entries):
            print(f"[D2] {cohort} {idx + 1}/{len(entries)} record={entry['record']['record_id']}", flush=True)
            records_by_cohort[cohort].append(
                _evaluate_record(entry["record"], entry["fold_spec"], cohort, seed=seed_base + (100 * list(cohorts).index(cohort)) + idx)
            )
    summary = {cohort: _aggregate(recs) for cohort, recs in records_by_cohort.items()}
    payload = {
        "schema": "magi_d.d2_results.v1",
        "protocol": proto,
        "elapsed_s": float(time.time() - t0),
        "summary": summary,
        "records": records_by_cohort,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D2 orthogonal slow-anchor and coupled-residual bake-off.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    parser.add_argument("--budget-only", action="store_true")
    args = parser.parse_args()
    res = run_d2(output_path=args.output, budget_path=args.budget, budget_only=args.budget_only)
    print(f"Completed in {res['elapsed_s']:.2f}s (protocol_sha256={res['protocol']['protocol_sha256'][:16]})")
    if args.budget_only:
        for r in res["records"]:
            print(
                f"  {r['record_id']}: pca3_ev={r['pca3_ev_fit']:.3f} "
                f"fit_mean_mse={r['fit_mean_mse']:.3f} pca_mse={r['pca3_only_mse']:.3f} "
                f"anchor_mse={r['pca3_plus_anchor_mse']:.3f} "
                f"slow_ratio={r['orthogonal_anchor_variance_ratio_test']:.3f} tau={r['selected_tau_s']:.1f}s"
            )
        return
    for cname, agg in res["summary"].items():
        print(f"\n=== {cname} (n={agg['n_records']}, C={agg['mean_channels']:.1f}, EV={agg['mean_pca3_ev_fit']:.3f}) ===")
        for arm, vals in agg["arms"].items():
            print(
                f"  {arm:28s} MSE={vals['mse']['mean']:.4f} R2={vals['r2']['mean']:.4f} "
                f"NLL/ch={vals['nll_per_ch']['mean']:.4f} CorrMSE={vals['corr_mse']['mean']:.4f} "
                f"ACF={vals['acf_mse']['mean']:.4f} rank={vals['selected_rank']['mean']:.1f}"
            )


if __name__ == "__main__":
    main()

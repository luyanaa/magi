"""C19b: Repaired Fold-2 low-rank residual readouts (safe scaling + extended ridge grid + Z-only arms)."""
from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c18_anchor_observer_card as h6_c18
import h6_c19_low_rank_residual_card as h6_c19


OUTPUT_DIR = ROUND_DIR / "c19b_fold2_results"
INDEX_PATH = OUTPUT_DIR / "c19b_low_rank_residual_fix_results.json"
GROUP_ORDER = h6_c19.GROUP_ORDER
LAMBDA_GRID = (1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
RANKS = (2, 4)
ALPHA_COL_IDX = 21
SD_FLOOR = 0.25
ARM_NAMES = ("BaseRidge", "FullRidge", "RRR2", "RRR4", "ZOnlyRidge", "ZOnlyRRR2", "ZOnlyNoIntRidge", "ZOnlyNoIntRRR2")
CONTRASTS = (
    ("BaseRidge", "Frozen"),
    ("FullRidge", "Frozen"),
    ("RRR2", "Frozen"),
    ("RRR4", "Frozen"),
    ("ZOnlyRidge", "Frozen"),
    ("ZOnlyRRR2", "Frozen"),
    ("ZOnlyNoIntRidge", "Frozen"),
    ("ZOnlyNoIntRRR2", "Frozen"),
    ("FullRidge", "BaseRidge"),
    ("RRR2", "BaseRidge"),
    ("RRR2", "FullRidge"),
    ("ZOnlyRRR2", "ZOnlyRidge"),
    ("ZOnlyNoIntRRR2", "ZOnlyNoIntRidge"),
)
METRICS = h6_c19.METRICS
REPLAY_TOL = h6_c19.REPLAY_TOL
PAIR_TOL = h6_c19.PAIR_TOL


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c19b_low_rank_residual_fix.v1",
        "based_on": h6_c19.frozen_protocol_descriptor()["protocol_sha256"],
        "fixes": {
            "alpha_col_index": ALPHA_COL_IDX,
            "alpha_col_scaling": "weighted-centered only (scale=1.0); never divided by tiny calibration SD",
            "other_feature_sd_floor": SD_FLOOR,
            "lambda_grid": list(LAMBDA_GRID),
            "z_only_controls": ["ZOnlyRidge", "ZOnlyRRR2", "ZOnlyNoIntRidge", "ZOnlyNoIntRRR2"],
        },
        "arms": ["Frozen", *ARM_NAMES],
        "fold": 2,
        "outcome": "C17 Linear_PlainEWMA W46 9D residual in fit-only whitened PCA3 coordinates",
        "no_head": "explicit zero-correction candidate on inner.val; ties within 1e-12 prefer NoHead, then larger lambda",
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def _weighted_mean_scale_safe(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    sd_floor: float = SD_FLOOR,
    unscaled_cols: Sequence[int] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Fit-cal-only weighted centering and floored scaling (zero test peeking)."""
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[0] != w.size or w.size == 0:
        raise h6_core.H6Failure("head scaler shape mismatch", "invalid_shape")
    total = float(np.sum(w))
    if not math.isfinite(total) or total <= 0.0:
        raise h6_core.H6Failure("head scaler weights are invalid", "invalid_weights")
    w = w / total
    mean = np.sum(w[:, None] * x, axis=0)
    variance = np.sum(w[:, None] * np.square(x - mean[None, :]), axis=0)
    sd = np.sqrt(np.maximum(variance, 0.0))
    scale = np.maximum(sd, float(sd_floor))
    for col in unscaled_cols:
        idx = int(col)
        if idx < 0 or idx >= x.shape[1]:
            raise h6_core.H6Failure(f"unscaled_col {idx} out of range for width {x.shape[1]}", "invalid_configuration")
        scale[idx] = 1.0
    return mean, scale


def _ridge_family_predict_safe(
    x_fit: np.ndarray,
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    weights: np.ndarray,
    x_eval: np.ndarray,
    z_eval: np.ndarray,
    lambdas: Sequence[float],
    ranks: Sequence[int] = RANKS,
    *,
    sd_floor: float = SD_FLOOR,
    alpha_col_idx: int | None = ALPHA_COL_IDX,
) -> tuple[dict[float, dict[str, np.ndarray]], dict[str, float]]:
    """Fit safe-scaled Base/Full/RRR and Z-only Ridge/RRR predictions in residual coordinates."""
    x_fit_a = np.asarray(x_fit, dtype=np.float64)
    z_fit_a = np.asarray(z_fit, dtype=np.float64)
    y_fit_a = np.asarray(y_fit, dtype=np.float64)
    x_eval_a = np.asarray(x_eval, dtype=np.float64)
    z_eval_a = np.asarray(z_eval, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = int(w.size)
    if (
        n == 0 or x_fit_a.ndim != 2 or z_fit_a.ndim != 2 or y_fit_a.ndim != 2
        or x_fit_a.shape[0] != n or z_fit_a.shape[0] != n or y_fit_a.shape[0] != n
        or x_eval_a.ndim != 2 or z_eval_a.ndim != 2 or x_eval_a.shape[0] != z_eval_a.shape[0]
        or x_fit_a.shape[1] != x_eval_a.shape[1] or z_fit_a.shape[1] != z_eval_a.shape[1]
    ):
        raise h6_core.H6Failure("head fit/eval matrix shapes differ", "invalid_shape")
    if not all(np.isfinite(v).all() for v in (x_fit_a, z_fit_a, y_fit_a, x_eval_a, z_eval_a, w)):
        raise h6_core.H6Failure("head inputs contain nonfinite values", "nonfinite_data")
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise h6_core.H6Failure("head fit weights are invalid", "invalid_weights")

    w = w / float(np.sum(w))
    unscaled_x = (int(alpha_col_idx),) if (alpha_col_idx is not None and x_fit_a.shape[1] > int(alpha_col_idx)) else ()
    xm, xs = _weighted_mean_scale_safe(x_fit_a, w, sd_floor=sd_floor, unscaled_cols=unscaled_x)
    zm, zs = _weighted_mean_scale_safe(z_fit_a, w, sd_floor=sd_floor, unscaled_cols=())
    ym = np.sum(w[:, None] * y_fit_a, axis=0)

    xf = (x_fit_a - xm[None, :]) / xs[None, :]
    zf = (z_fit_a - zm[None, :]) / zs[None, :]
    xe = (x_eval_a - xm[None, :]) / xs[None, :]
    ze = (z_eval_a - zm[None, :]) / zs[None, :]

    sqrtw = np.sqrt(w)[:, None]
    xw = sqrtw * xf
    zw = sqrtw * zf
    yw = sqrtw * (y_fit_a - ym[None, :])

    kx = xw @ xw.T
    kz = zw @ zw.T
    eig_x, vec_x = np.linalg.eigh((kx + kx.T) * 0.5)
    eig_z, vec_z = np.linalg.eigh((kz + kz.T) * 0.5)
    eig_full, vec_full = np.linalg.eigh((kx + kz + (kx + kz).T) * 0.5)
    eig_x = np.maximum(eig_x, 0.0)
    eig_z = np.maximum(eig_z, 0.0)
    eig_full = np.maximum(eig_full, 0.0)

    ty_x = vec_x.T @ yw
    ty_z = vec_z.T @ yw
    ty_full = vec_full.T @ yw
    cross_z_only = zw.T @ yw

    result: dict[float, dict[str, np.ndarray]] = {}
    for raw_lam in lambdas:
        lam = float(raw_lam)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError("ridge lambda must be finite and positive")

        dual_x = vec_x @ (ty_x / (eig_x[:, None] + lam))
        beta_x = xw.T @ dual_x
        base = ym[None, :] + xe @ beta_x

        dual_full = vec_full @ (ty_full / (eig_full[:, None] + lam))
        beta_x_full = xw.T @ dual_full
        c_full = zw.T @ dual_full
        full = ym[None, :] + xe @ beta_x_full + ze @ c_full

        residual_without_z = yw - xw @ beta_x
        cross = zw.T @ residual_without_z
        delta = full - base

        dual_z = vec_z @ (ty_z / (eig_z[:, None] + lam))
        c_z_only = zw.T @ dual_z
        z_noint_full = ze @ c_z_only
        z_only_full = ym[None, :] + z_noint_full
        proj_z2, _ = h6_c19._rank_reduced_projection(cross_z_only, c_z_only, 2)
        z_noint_rrr2 = z_noint_full @ proj_z2
        z_only_rrr2 = ym[None, :] + z_noint_rrr2

        by_name: dict[str, np.ndarray] = {
            "BaseRidge": base,
            "FullRidge": full,
            "ZOnlyRidge": z_only_full,
            "ZOnlyRRR2": z_only_rrr2,
            "ZOnlyNoIntRidge": z_noint_full,
            "ZOnlyNoIntRRR2": z_noint_rrr2,
        }
        for rank in ranks:
            projection, _ = h6_c19._rank_reduced_projection(cross, c_full, int(rank))
            by_name[f"RRR{int(rank)}"] = base + delta @ projection
        result[lam] = by_name

    diag = {
        "max_abs_eval_x_scaled": float(np.max(np.abs(xe))) if xe.size else 0.0,
        "max_abs_eval_z_scaled": float(np.max(np.abs(ze))) if ze.size else 0.0,
        "alpha_col_eval_max_abs": float(np.max(np.abs(xe[:, int(alpha_col_idx)]))) if unscaled_x and xe.size else 0.0,
        "trace_kx": float(np.trace(kx)),
        "trace_kz": float(np.trace(kz)),
    }
    return result, diag


def _select_inner_options_safe(
    *,
    x_fit: np.ndarray,
    z_fit: np.ndarray,
    residual_fit: np.ndarray,
    fit_weights: np.ndarray,
    x_val: np.ndarray,
    z_val: np.ndarray,
    baseline_val: np.ndarray,
    target_val: np.ndarray,
    val_cids: np.ndarray,
    val_cycles: Sequence[int],
) -> dict[str, Any]:
    family, _ = _ridge_family_predict_safe(
        x_fit, z_fit, residual_fit, fit_weights, x_val, z_val, LAMBDA_GRID, RANKS,
    )
    no_head_score = h6_c19._cycle_equal_mse(baseline_val, target_val, val_cids, val_cycles)
    selected: dict[str, Any] = {}
    for arm in ARM_NAMES:
        candidates: list[dict[str, Any]] = [{"variant": "NoHead", "lambda": None, "score": no_head_score}]
        for lam in sorted(LAMBDA_GRID, reverse=True):
            pred = baseline_val + family[float(lam)][arm]
            candidates.append({
                "variant": "ridge",
                "lambda": float(lam),
                "score": h6_c19._cycle_equal_mse(pred, target_val, val_cids, val_cycles),
            })
        winner = candidates[0]
        for candidate in candidates[1:]:
            if float(candidate["score"]) < float(winner["score"]) - 1e-12:
                winner = candidate
        selected[arm] = {
            "selected_variant": str(winner["variant"]),
            "selected_lambda": None if winner["lambda"] is None else float(winner["lambda"]),
            "inner_val_w46_mse": float(winner["score"]),
            "candidate_scores": candidates,
        }
    return selected


def _contrast_summary(arm_values: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for candidate, baseline in CONTRASTS:
        key = f"{candidate}_vs_{baseline}"
        metrics: dict[str, Any] = {}
        for metric in METRICS:
            deltas = np.asarray([
                float(row[candidate][metric]) - float(row[baseline][metric])
                for row in arm_values.values()
            ], dtype=np.float64)
            base = np.asarray([float(row[baseline][metric]) for row in arm_values.values()], dtype=np.float64)
            rel = np.divide(deltas, base, out=np.full_like(deltas, np.nan), where=np.abs(base) > 1e-15)
            finite_rel = rel[np.isfinite(rel)]
            metrics[metric] = {
                "mean_delta": float(np.mean(deltas)) if deltas.size else None,
                "median_delta": float(np.median(deltas)) if deltas.size else None,
                "mean_relative_delta": float(np.mean(finite_rel)) if finite_rel.size else None,
                "median_relative_delta": float(np.median(finite_rel)) if finite_rel.size else None,
                "wins": int(np.count_nonzero(deltas < -PAIR_TOL)),
                "ties": int(np.count_nonzero(np.abs(deltas) <= PAIR_TOL)),
                "losses": int(np.count_nonzero(deltas > PAIR_TOL)),
                "p90_delta": float(np.percentile(deltas, 90)) if deltas.size else None,
                "worst_delta": float(np.max(deltas)) if deltas.size else None,
                "best_delta": float(np.min(deltas)) if deltas.size else None,
                "n_units": int(deltas.size),
            }
        out[key] = metrics
    return out


def _unit_summary(tasks: Mapping[str, Mapping[str, Any]], unit_key: str) -> dict[str, Any]:
    ok = [t for t in tasks.values() if t.get("status") == "ok"]
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for task in ok:
        grouped.setdefault(str(task[unit_key]), []).append(task)
    units: dict[str, dict[str, Any]] = {}
    for unit_id, unit_tasks in grouped.items():
        arm_values: dict[str, dict[str, float]] = {}
        for arm in ("Frozen", *ARM_NAMES):
            arm_values[arm] = {
                metric: float(np.mean([
                    float(task["arms"][arm]["W_46"]["cycle_equal_summary"][metric])
                    for task in unit_tasks
                ]))
                for metric in METRICS
            }
        units[unit_id] = {
            "record_count": int(len(unit_tasks)),
            "arms": arm_values,
            "paired_contrasts": _contrast_summary({unit_id: arm_values}),
        }
    unit_arm_values = {unit_id: value["arms"] for unit_id, value in units.items()}
    arm_summary: dict[str, Any] = {}
    for arm in ("Frozen", *ARM_NAMES):
        arm_summary[arm] = {
            metric: {
                "mean": float(np.mean([row[arm][metric] for row in unit_arm_values.values()])) if unit_arm_values else None,
                "median": float(np.median([row[arm][metric] for row in unit_arm_values.values()])) if unit_arm_values else None,
                "p90": float(np.percentile([row[arm][metric] for row in unit_arm_values.values()], 90)) if unit_arm_values else None,
                "worst": float(np.max([row[arm][metric] for row in unit_arm_values.values()])) if unit_arm_values else None,
                "n_units": int(len(unit_arm_values)),
            }
            for metric in METRICS
        }
    no_head_counts = {
        arm: int(sum(1 for t in ok if t["head"]["inner_selection"][arm]["selected_variant"] == "NoHead"))
        for arm in ARM_NAMES
    }
    return {
        "unit_key": unit_key,
        "unit_count": int(len(units)),
        "record_count_ok": int(len(ok)),
        "no_head_record_counts": no_head_counts,
        "arm_summary_animal_or_record_equal": arm_summary,
        "paired_contrasts_animal_or_record_equal": _contrast_summary(unit_arm_values),
        "units": units,
    }


def _summarize_group(group_id: str, tasks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    unit_key = "animal_id" if group_id == h6_c17.TOY_GROUP_KEY else "record_id"
    summary = _unit_summary(tasks, unit_key)
    if group_id != h6_c17.TOY_GROUP_KEY:
        return summary
    strata: dict[str, Any] = {}
    for label, anesthesia in (("awake_anesthesia_0", 0), ("anesthesia_1", 1)):
        subset = {k: v for k, v in tasks.items() if v.get("anesthesia") == anesthesia}
        strata[label] = {"anesthesia": anesthesia, "animal_equal": _unit_summary(subset, "animal_id")}
    summary["summary_by_anesthesia"] = strata
    return summary


def _evaluate_record(
    *,
    rec: Mapping[str, Any],
    old_task: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    cohort: str,
    extra_meta: Mapping[str, Any],
) -> dict[str, Any]:
    Hs = int(rec.get("H_step", h6_c11b.physical_step_frames(float(rec["rate_hz"]))))
    cycle_frames = int(rec.get("cycle_frames", h6_c17.h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))))
    min_origin = cycle_frames + Hs
    edges = np.asarray(rec["edges"], dtype=np.int64)
    selection = old_task["selection"]
    in_fit = list(fold_spec["inner"]["fit_cycles"])
    in_cal = list(fold_spec["inner"]["calibration_cycles"])
    in_val = list(fold_spec["inner"]["validation_cycles"])
    fin_fit = list(fold_spec["final"]["fit_cycles"])
    fin_cal = list(fold_spec["final"]["calibration_cycles"])
    test_cycles = list(fold_spec["final"]["test_cycles"])

    in_state = h6_c17._fit_chart_and_huber(rec, in_fit, cycle_frames)
    inner_raw, inner_hub = h6_c18._inner_fit_models(
        rec=rec, state=in_state, fit_cycles=in_fit, H_step=Hs, min_origin=min_origin,
        eta_raw=float(selection["eta_raw"]["selected_eta"]),
        eta_huber=float(selection["eta_huber_reconstructed_x"]["selected_eta"]),
    )
    in_cal_origins, _, in_cal_w = h6_c19._guarded_origins(edges, in_cal, Hs, min_origin)
    in_val_origins, in_val_cids, _ = h6_c19._guarded_origins(edges, in_val, Hs, min_origin)
    in_union = np.unique(np.concatenate((in_cal_origins, in_val_origins)))
    d_scale_inner = h6_c17._fit_branch_disagreement_scale(
        inner_raw, inner_hub, in_state, rec, in_fit, Hs, min_origin, float(selection["alpha_inner_cal"]),
    )
    inner_replay = h6_c19._replay_baseline(
        rec=rec, state=in_state, raw_branch=inner_raw, hub_branch=inner_hub, fit_cycles=in_fit,
        eval_origins=in_union, alpha_prior=float(selection["alpha_inner_cal"]),
        d_scale=float(d_scale_inner), kappa_prior=float(selection["kappa_prior_plain_ewma"]),
        cycle_frames=cycle_frames, H_step=Hs,
    )
    in_cal_idx = h6_c19._locate_rows(in_union, in_cal_origins)
    in_val_idx = h6_c19._locate_rows(in_union, in_val_origins)
    inner_x, inner_z = h6_c19._build_head_features(
        rec=rec, state=in_state, origins=in_union,
        base_prediction=inner_replay["pred_blend"], alpha=inner_replay["alpha"], H_step=Hs,
    )
    inner_targets = h6_c19._w46_target(np.asarray(in_state["x"]), in_union, Hs)
    inner_residual = inner_targets - inner_replay["pred_blend"][:, 9:18]
    inner_selection = _select_inner_options_safe(
        x_fit=inner_x[in_cal_idx], z_fit=inner_z[in_cal_idx], residual_fit=inner_residual[in_cal_idx],
        fit_weights=in_cal_w, x_val=inner_x[in_val_idx], z_val=inner_z[in_val_idx],
        baseline_val=inner_replay["pred_blend"][in_val_idx, 9:18],
        target_val=inner_targets[in_val_idx], val_cids=in_val_cids, val_cycles=in_val,
    )
    del inner_x, inner_z, inner_targets, inner_residual, in_state, inner_raw, inner_hub, inner_replay

    fin_state = h6_c17._fit_chart_and_huber(rec, fin_fit, cycle_frames)
    fin_cal_origins, _, fin_cal_w = h6_c19._guarded_origins(edges, fin_cal, Hs, min_origin)
    test_origins, test_cids, test_per_cycle = h6_c11b.enumerate_common_8h_origins_step(edges, test_cycles, Hs)
    support_check = h6_c19._check_reference_support(
        old_task, rec, test_cycles, Hs, test_origins, test_cids, test_per_cycle,
    )
    final_union = np.unique(np.concatenate((fin_cal_origins, test_origins)))
    final_replay = h6_c19._replay_baseline(
        rec=rec, state=fin_state,
        raw_branch=old_task["linear_coefficients"]["raw"],
        hub_branch=old_task["linear_coefficients"]["huber_s"],
        fit_cycles=fin_fit, eval_origins=final_union,
        alpha_prior=float(selection["alpha_final"]),
        d_scale=float(selection["d_scale_alpha_final"]),
        kappa_prior=float(selection["kappa_prior_plain_ewma"]),
        cycle_frames=cycle_frames, H_step=Hs,
    )
    fin_cal_idx = h6_c19._locate_rows(final_union, fin_cal_origins)
    test_idx = h6_c19._locate_rows(final_union, test_origins)
    final_x, final_z = h6_c19._build_head_features(
        rec=rec, state=fin_state, origins=final_union,
        base_prediction=final_replay["pred_blend"], alpha=final_replay["alpha"], H_step=Hs,
    )
    final_targets = h6_c19._w46_target(np.asarray(fin_state["x"]), final_union, Hs)
    final_residual = final_targets - final_replay["pred_blend"][:, 9:18]
    baseline_test = final_replay["pred_blend"][test_idx]
    target_test_18 = h6_c19._six_step_target(np.asarray(fin_state["x"]), test_origins, Hs)

    selected_lambdas = sorted({
        float(opt["selected_lambda"])
        for opt in inner_selection.values()
        if opt["selected_variant"] == "ridge" and opt["selected_lambda"] is not None
    })
    if selected_lambdas:
        final_family, scale_diag = _ridge_family_predict_safe(
            final_x[fin_cal_idx], final_z[fin_cal_idx], final_residual[fin_cal_idx], fin_cal_w,
            final_x[test_idx], final_z[test_idx], selected_lambdas, RANKS,
        )
    else:
        _, scale_diag = _ridge_family_predict_safe(
            final_x[fin_cal_idx], final_z[fin_cal_idx], final_residual[fin_cal_idx], fin_cal_w,
            final_x[test_idx], final_z[test_idx], (100.0,), RANKS,
        )
        final_family = {}

    predictions: dict[str, np.ndarray] = {"Frozen": baseline_test}
    for arm in ARM_NAMES:
        opt = inner_selection[arm]
        if opt["selected_variant"] == "NoHead":
            predictions[arm] = baseline_test
        else:
            pred = baseline_test.copy()
            pred[:, 9:18] += final_family[float(opt["selected_lambda"])][arm]
            predictions[arm] = pred

    arms = {
        arm: h6_c19._score_w46(pred, target_test_18, test_cids, test_cycles)
        for arm, pred in predictions.items()
    }
    replay_delta = h6_c19._max_score_delta(arms["Frozen"]["W_46"], old_task["arms"]["Linear_PlainEWMA"]["W_46"])
    if replay_delta > REPLAY_TOL:
        raise h6_core.H6Failure(f"C17 PlainEWMA replay exceeded {REPLAY_TOL:g}: {replay_delta:.9g}", "reference_replay_mismatch")

    task: dict[str, Any] = {
        "status": "ok",
        "record_id": str(rec["record_id"]),
        "fold": 2,
        "cohort": str(cohort),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": Hs,
        "channels": int(rec["channels"]),
        "support": support_check,
        "reference_replay_max_abs_delta": replay_delta,
        "scaling_diagnostics": scale_diag,
        "head": {
            "inner_selection": inner_selection,
            "selected_lambdas_refit": list(selected_lambdas),
            "no_head_selected": [arm for arm in ARM_NAMES if inner_selection[arm]["selected_variant"] == "NoHead"],
        },
        "arms": arms,
    }
    task.update(dict(extra_meta))
    del fin_state, final_x, final_z, final_targets, final_residual, final_family, predictions
    gc.collect()
    return task


def _run_group(group_id: str) -> dict[str, Any]:
    c17_index, c17_payload, _, c17_digest, toy_refs = h6_c18._load_c17_sources(group_id)
    record_ids = h6_c17._sort_ids([
        str(task["record_id"])
        for task in c17_payload["tasks"].values()
        if int(task.get("fold", -1)) == 2
    ])
    manifest_rows = h6_c17.h6_late.load_manifest_records() if group_id == h6_c17.TOY_GROUP_KEY else None
    b1_proto = None
    if group_id == h6_c17.TOY_GROUP_KEY:
        b1_path = h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
        b1_proto = h6_core.strict_json_load(b1_path)
    tasks: dict[str, Any] = {}
    for ordinal, rid in enumerate(record_ids, start=1):
        key = f"{rid}_fold_2"
        archived_task = c17_payload["tasks"][key]
        if group_id == h6_c17.TOY_GROUP_KEY:
            rec, toy_meta = h6_c17._load_toy_record(rid, manifest_rows, b1_proto)
            fold_spec = h6_c17._toy_fold_spec(b1_proto, 2, int(rec["n_cycles"]))
            meta = {**toy_meta, "unit_id": str(toy_meta["animal_id"])}
            cohort = "Toyoshima"
        else:
            config = h6_c17.STAGEIII_GROUPS[group_id]
            rec = h6_c17._load_stage_record(group_id, rid, config)
            fold_spec = h6_c17.h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
            meta = {"unit_id": str(rid)}
            cohort = str(config["cohort"])
        task = _evaluate_record(rec=rec, old_task=archived_task, fold_spec=fold_spec, cohort=cohort, extra_meta=meta)
        tasks[key] = task
        del rec
        gc.collect()
    return {
        "schema": "omp.toyoshima.rollout_h6_c19b_low_rank_residual_fix_group.v1",
        "status": "complete",
        "group": group_id,
        "fold": 2,
        "protocol_lock": frozen_protocol_descriptor(),
        "source_references": h6_c19._source_manifest(group_id, c17_index, c17_digest, toy_refs),
        "membership": {
            "n_records_expected": len(record_ids),
            "record_ids": record_ids,
            "n_tasks_completed": len(tasks),
            "n_tasks_failed": 0,
        },
        "summary": _summarize_group(group_id, tasks),
        "tasks": tasks,
    }


def _run(groups: Sequence[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index_groups: dict[str, Any] = {}
    if INDEX_PATH.is_file():
        prior = h6_core.strict_json_load(INDEX_PATH)
        if prior.get("protocol_lock", {}).get("protocol_sha256") == frozen_protocol_descriptor()["protocol_sha256"]:
            index_groups.update(prior.get("groups", {}))
    for group_id in groups:
        t0 = time.time()
        print(f"[C19b] running group={group_id} ...", flush=True)
        payload = _run_group(group_id)
        out_path = OUTPUT_DIR / f"c19b_low_rank_residual_fix_{group_id}.json"
        h6_c18._write_json_atomic(out_path, payload)
        index_groups[group_id] = {
            "status": payload["status"],
            "output_path": str(out_path.relative_to(ROUND_DIR)),
            "sha256": h6_core.sha256_file(out_path),
            "completed": payload["membership"]["n_tasks_completed"],
            "summary": payload["summary"],
        }
        all_done = set(index_groups) == set(GROUP_ORDER)
        h6_c18._write_json_atomic(INDEX_PATH, {
            "schema": "omp.toyoshima.rollout_h6_c19b_low_rank_residual_fix_index.v1",
            "status": "complete" if all_done else "partial",
            "protocol_lock": frozen_protocol_descriptor(),
            "group_order": list(GROUP_ORDER),
            "groups": index_groups,
        })
        print(f"[C19b] done group={group_id} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", choices=("all", *GROUP_ORDER), default=("all",))
    args = parser.parse_args()
    groups = GROUP_ORDER if "all" in args.group else tuple(g for g in GROUP_ORDER if g in set(args.group))
    _run(groups)


if __name__ == "__main__":
    main()

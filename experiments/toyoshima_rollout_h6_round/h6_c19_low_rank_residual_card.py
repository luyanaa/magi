"""C19: Fold-2 residual readouts from fit-only orthogonal-complement channels."""
from __future__ import annotations

import argparse
import gc
import hashlib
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
import h6_c2_late_target_baseline_card as h6_c2
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c18_anchor_observer_card as h6_c18
import h6_late_path_replication_card as h6_late


OUTPUT_DIR = ROUND_DIR / "c19_fold2_results"
INDEX_PATH = OUTPUT_DIR / "c19_low_rank_residual_results.json"
GROUP_ORDER = (
    "randi_clean14_none",
    "randi_top26_valid_pulse",
    "toyoshima_external",
    "kaplan2020",
    "nichols2017",
    "venkatachalam2024",
)
LAMBDA_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
RANKS = (2, 4)
ARM_NAMES = ("BaseRidge", "FullRidge", "RRR2", "RRR4")
CONTRASTS = (
    ("BaseRidge", "Frozen"),
    ("FullRidge", "BaseRidge"),
    ("RRR2", "BaseRidge"),
    ("RRR4", "BaseRidge"),
    ("RRR2", "FullRidge"),
    ("RRR4", "FullRidge"),
)
METRICS = ("trace_S_E", "trace_D_mean", "trace_centered")
REPLAY_TOL = 5e-6
PAIR_TOL = 1e-8


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c19_low_rank_residual.v1",
        "source": "C17 Fold-2 tasks only; C17 final affine coefficients are replayed, never refitted",
        "primary_group_order": list(GROUP_ORDER),
        "fold": 2,
        "outcome": "C17 Linear_PlainEWMA W46 9D residual in fit-only whitened PCA3 coordinates",
        "outer_support": "C11b exact common 8H support; require archived H, test cycles, origin SHA/counts, and channels to match",
        "head_splits": {
            "inner": "fit residual head on inner.cal [8,10); select lambda on inner.val [10,12)",
            "final": "refit with selected lambda on final.cal [10,12); score final.test [12,n)",
            "label_guard": "all W46 endpoints u+4H,u+5H,u+6H lie strictly inside their own half-open split",
        },
        "baseline": "replay archived C17 Linear_PlainEWMA alpha prior, d_scale, kappa prior, and causal alpha feedback",
        "common_X": [
            "x[u], x[u-H], s[u], s[u-H]",
            "C17 PlainEWMA W46 prediction (9D)",
            "the same causal alpha_u",
            "all six driver_features_step paths at u+jH, j=0..5 (H nominal frames + 8 phase harmonics)",
        ],
        "additional_Z": "all-channel fit-only standardized PCA3 orthogonal complement at u and u-H; no extra PCA truncation",
        "fit": "weighted-centered X/Z and residual; feature SD below 1e-6 set to 1; unscaled residual coordinates; unpenalized intercept",
        "objective": "weighted squared error + lambda*(||B_X||_F^2+||B_Z||_F^2), normalized cycle-equal sample weights",
        "arms": ["Frozen", "BaseRidge", "FullRidge", "RRR2", "RRR4"],
        "rank_constraint": "only Z coefficient is reduced-rank; target-space projection from the shared full/base fit",
        "lambda_grid": list(LAMBDA_GRID),
        "rank_fixed": list(RANKS),
        "no_head": "explicit zero-correction candidate on inner.val; ties within 1e-12 prefer NoHead, then larger lambda",
        "selection": "cycle-equal W46 total squared error; each active arm chooses its own lambda / explicit NoHead",
        "score": "C8 deterministic cycle-equal W46 SE, Dmean and centered decomposition only",
        "paired_tie_abs_tolerance": PAIR_TOL,
        "scope_limits": [
            "Fold-2 and the observed prefix only; external datasets are exploratory",
            "RawRandi top26 valid-pulse conditions remain separate from clean14 none",
            "No individual-all-win or equivalence claim; no inference that unused high-dimensional information is absent",
            "No W68 extrapolation or future-fluorescence feature",
        ],
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def _guarded_origins(
    edges: np.ndarray,
    cycle_range: Sequence[int],
    H_step: int,
    min_origin: int,
    future_steps: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return h6_c2.enumerate_guarded_origins(
        np.asarray(edges, dtype=np.int64),
        cycle_range,
        future_offset=int(future_steps) * int(H_step),
        min_origin=int(min_origin),
    )


def _weighted_mean_scale(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    scale = np.where(sd < 1e-6, 1.0, sd)
    return mean, scale


def _rank_reduced_projection(
    cross: np.ndarray,
    c_full: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return target-space projection and the rank-constrained Z coefficient."""
    cross_a = np.asarray(cross, dtype=np.float64)
    c_full_a = np.asarray(c_full, dtype=np.float64)
    if cross_a.ndim != 2 or c_full_a.ndim != 2 or cross_a.shape[1] != c_full_a.shape[1]:
        raise h6_core.H6Failure("RRR cross-product shape mismatch", "invalid_shape")
    target_gram = cross_a.T @ c_full_a
    target_gram = (target_gram + target_gram.T) * 0.5
    evals, evecs = np.linalg.eigh(target_gram)
    order = np.argsort(-evals, kind="stable")
    effective_rank = min(max(0, int(rank)), int(evecs.shape[1]))
    if effective_rank == 0:
        projection = np.zeros_like(target_gram)
    else:
        v = evecs[:, order[:effective_rank]]
        projection = v @ v.T
        projection = (projection + projection.T) * 0.5
    return projection, c_full_a @ projection


def _ridge_family_predict(
    x_fit: np.ndarray,
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    weights: np.ndarray,
    x_eval: np.ndarray,
    z_eval: np.ndarray,
    lambdas: Sequence[float],
    ranks: Sequence[int] = RANKS,
) -> dict[float, dict[str, np.ndarray]]:
    """Fit shared-lambda Base/Full ridge and Z-only RRR predictions in residual coordinates."""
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
    xm, xs = _weighted_mean_scale(x_fit_a, w)
    zm, zs = _weighted_mean_scale(z_fit_a, w)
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
    eig_full, vec_full = np.linalg.eigh((kx + kz + (kx + kz).T) * 0.5)
    transformed_y_x = vec_x.T @ yw
    transformed_y_full = vec_full.T @ yw
    result: dict[float, dict[str, np.ndarray]] = {}
    out_dim = int(y_fit_a.shape[1])
    for raw_lam in lambdas:
        lam = float(raw_lam)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError("ridge lambda must be finite and positive")
        dual_x = vec_x @ (transformed_y_x / (eig_x[:, None] + lam))
        beta_x = xw.T @ dual_x
        base = ym[None, :] + xe @ beta_x
        dual_full = vec_full @ (transformed_y_full / (eig_full[:, None] + lam))
        beta_x_full = xw.T @ dual_full
        c_full = zw.T @ dual_full
        full = ym[None, :] + xe @ beta_x_full + ze @ c_full
        residual_without_z = yw - xw @ beta_x
        cross = zw.T @ residual_without_z
        delta = full - base
        by_name: dict[str, np.ndarray] = {"BaseRidge": base, "FullRidge": full}
        for rank in ranks:
            projection, _ = _rank_reduced_projection(cross, c_full, int(rank))
            by_name[f"RRR{int(rank)}"] = base + delta @ projection
        if out_dim < max([int(r) for r in ranks], default=0):
            # Fixed ranks larger than the response dimension reduce to the full target space.
            pass
        result[lam] = by_name
    return result


def _cycle_equal_mse(
    prediction: np.ndarray,
    target: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
) -> float:
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    cids = np.asarray(cycle_ids, dtype=np.int64)
    if pred.shape != tgt.shape or pred.ndim != 2 or cids.shape != (pred.shape[0],):
        raise h6_core.H6Failure("cycle-equal score shape mismatch", "invalid_shape")
    per_cycle: list[float] = []
    for c in range(int(cycle_range[0]), int(cycle_range[1])):
        mask = cids == c
        if not np.any(mask):
            raise h6_core.H6Failure(f"empty guarded head-score cycle {c}", "support_failure")
        err = tgt[mask] - pred[mask]
        per_cycle.append(float(np.mean(np.sum(err * err, axis=1))))
    if not per_cycle:
        raise h6_core.H6Failure("empty cycle range for head selection", "support_failure")
    return float(np.mean(per_cycle))


def _select_inner_options(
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
    family = _ridge_family_predict(
        x_fit, z_fit, residual_fit, fit_weights, x_val, z_val, LAMBDA_GRID, RANKS,
    )
    no_head_score = _cycle_equal_mse(baseline_val, target_val, val_cids, val_cycles)
    selected: dict[str, Any] = {}
    for arm in ARM_NAMES:
        candidates: list[dict[str, Any]] = [{"variant": "NoHead", "lambda": None, "score": no_head_score}]
        for lam in sorted(LAMBDA_GRID, reverse=True):
            pred = baseline_val + family[float(lam)][arm]
            candidates.append({
                "variant": "ridge",
                "lambda": float(lam),
                "score": _cycle_equal_mse(pred, target_val, val_cids, val_cycles),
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


def _source_rows_at_origins(y: np.ndarray, chart: Any, origins: np.ndarray, H_step: int) -> np.ndarray:
    rows = np.asarray(origins, dtype=np.int64)
    n = int(rows.size)
    sample_rows = np.concatenate((rows, rows - int(H_step)))
    standardized = (np.asarray(y, dtype=np.float64)[sample_rows] - chart.mean[None, :]) / chart.scale[None, :]
    projected = standardized @ chart.components
    complement = standardized - projected @ chart.components.T
    return np.concatenate((complement[:n], complement[n:]), axis=1)


def _build_head_features(
    *,
    rec: Mapping[str, Any],
    state: Mapping[str, Any],
    origins: np.ndarray,
    base_prediction: np.ndarray,
    alpha: np.ndarray,
    H_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(origins, dtype=np.int64)
    h = int(H_step)
    x = np.asarray(state["x"], dtype=np.float64)
    s = np.asarray(state["s"], dtype=np.float64)
    base = np.asarray(base_prediction, dtype=np.float64)
    alpha_a = np.asarray(alpha, dtype=np.float64).reshape(-1)
    if base.shape[0] != rows.size or alpha_a.shape != (rows.size,):
        raise h6_core.H6Failure("head context rows differ from origins", "invalid_shape")
    driver_paths = np.stack([
        h6_c11b.driver_features_step(
            np.asarray(rec["u_nom"], dtype=np.float64), rows + j * h, h,
            float(rec["first_frame"]), float(rec["half_period"]),
        )
        for j in range(6)
    ], axis=1).reshape(rows.size, 6 * (h + 8))
    x_common = np.column_stack((
        x[rows], x[rows - h], s[rows], s[rows - h],
        base[:, 9:18], alpha_a, driver_paths,
    ))
    z_extra = _source_rows_at_origins(np.asarray(rec["y"], dtype=np.float64), state["chart"], rows, h)
    if not np.isfinite(x_common).all() or not np.isfinite(z_extra).all():
        raise h6_core.H6Failure("head features contain nonfinite values", "nonfinite_data")
    return x_common, z_extra


def _w46_target(x: np.ndarray, origins: np.ndarray, H_step: int) -> np.ndarray:
    return np.concatenate([np.asarray(x)[np.asarray(origins, dtype=np.int64) + j * int(H_step)] for j in (4, 5, 6)], axis=1)

def _six_step_target(x: np.ndarray, origins: np.ndarray, H_step: int) -> np.ndarray:
    return np.concatenate([
        np.asarray(x)[np.asarray(origins, dtype=np.int64) + (j + 1) * int(H_step)]
        for j in range(6)
    ], axis=1)


def _score_w46(
    prediction: np.ndarray,
    target: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
) -> dict[str, Any]:
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if pred.ndim != 2 or pred.shape[1] != 18 or tgt.shape != pred.shape:
        raise h6_core.H6Failure("W46 score endpoint requires matching six-step 18D paths", "invalid_shape")
    return h6_c8.score_deterministic_windows(
        pred_24=pred,
        tgt_24=tgt,
        cids=np.asarray(cycle_ids, dtype=np.int64),
        cycle_range=cycle_range,
        win_names=("W_46",),
    )

def _replay_baseline(
    *,
    rec: Mapping[str, Any],
    state: Mapping[str, Any],
    raw_branch: Mapping[str, Any],
    hub_branch: Mapping[str, Any],
    fit_cycles: Sequence[int],
    eval_origins: np.ndarray,
    alpha_prior: float,
    d_scale: float,
    kappa_prior: float,
    cycle_frames: int,
    H_step: int,
) -> dict[str, Any]:
    cache = h6_c18._prediction_cache(
        state=state,
        rec=rec,
        raw_branch=raw_branch,
        hub_branch=hub_branch,
        fit_cycles=fit_cycles,
        eval_origins=np.asarray(eval_origins, dtype=np.int64),
        H_step=int(H_step),
        steps=6,
    )
    residual = h6_c18._residual_cache(cache, cache["hub_all"], np.asarray(state["x"]), int(H_step))
    dual = h6_c18._dual_gate(
        residual=residual,
        eval_origins=np.asarray(eval_origins, dtype=np.int64),
        alpha_pre=float(alpha_prior),
        d_scale_alpha=float(d_scale),
        kappa_prior=float(kappa_prior),
        cycle_frames=int(cycle_frames),
        H_step=int(H_step),
    )
    return {
        "pred_blend": np.asarray(dual["pred_blend"], dtype=np.float64),
        "alpha": np.asarray(dual["alpha_3d_eval"], dtype=np.float64),
        "stream_origins": np.asarray(cache["stream_origins"], dtype=np.int64),
        "eval_origins": np.asarray(eval_origins, dtype=np.int64),
    }


def _locate_rows(all_origins: np.ndarray, selected_origins: np.ndarray) -> np.ndarray:
    all_rows = np.asarray(all_origins, dtype=np.int64)
    selected = np.asarray(selected_origins, dtype=np.int64)
    idx = np.searchsorted(all_rows, selected)
    if np.any(idx >= all_rows.size) or not np.array_equal(all_rows[idx], selected):
        raise h6_core.H6Failure("head split origins absent from shared replay", "support_failure")
    return idx


def _check_reference_support(
    old_task: Mapping[str, Any],
    rec: Mapping[str, Any],
    test_cycles: Sequence[int],
    H_step: int,
    origins: np.ndarray,
    cids: np.ndarray,
    per_cycle: Mapping[str, int],
) -> dict[str, Any]:
    origin_a = np.ascontiguousarray(origins, dtype=np.int64)
    support_sha = hashlib.sha256(origin_a.tobytes()).hexdigest()
    expected_counts = {str(k): int(v) for k, v in per_cycle.items()}
    archived_counts = {str(k): int(v) for k, v in old_task["test_origin_count_by_cycle"].items()}
    if (
        int(old_task["fold"]) != 2
        or int(old_task["H_step"]) != int(H_step)
        or [int(v) for v in old_task["test_cycles"]] != [int(v) for v in test_cycles]
        or int(old_task["n_test_origins"]) != int(origin_a.size)
        or int(old_task["channels"]) != int(rec["channels"])
        or str(old_task["test_origin_sha256"]) != support_sha
        or archived_counts != expected_counts
    ):
        raise h6_core.H6Failure("C19 outer support differs from archived C17 Fold-2", "support_mismatch")
    if cids.shape != (origin_a.size,) or int(np.sum(list(expected_counts.values()))) != int(origin_a.size):
        raise h6_core.H6Failure("C19 test cycle support is inconsistent", "support_failure")
    return {
        "H_step": int(H_step),
        "test_cycles": [int(v) for v in test_cycles],
        "test_origin_count": int(origin_a.size),
        "test_origin_sha256": support_sha,
        "test_origin_count_by_cycle": expected_counts,
        "channels": int(rec["channels"]),
    }


def _max_score_delta(replay: Mapping[str, Any], archived: Mapping[str, Any]) -> float:
    max_diff = 0.0
    for metric in METRICS:
        max_diff = max(max_diff, abs(float(replay["cycle_equal_summary"][metric]) - float(archived["cycle_equal_summary"][metric])))
    replay_cycles = replay["per_cycle"]
    archived_cycles = archived["per_cycle"]
    if set(replay_cycles) != set(archived_cycles):
        raise h6_core.H6Failure("C17 replay cycle keys differ from archived score", "support_mismatch")
    for cycle, metrics in replay_cycles.items():
        for metric in METRICS:
            max_diff = max(max_diff, abs(float(metrics[metric]) - float(archived_cycles[cycle][metric])))
        if int(metrics["origin_count"]) != int(archived_cycles[cycle]["origin_count"]):
            raise h6_core.H6Failure("C17 replay per-cycle origin count differs", "support_mismatch")
    return float(max_diff)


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
                "n_relative_units": int(finite_rel.size),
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
    return {
        "unit_key": unit_key,
        "unit_count": int(len(units)),
        "record_count_ok": int(len(ok)),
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


def _task_failure(rid: str, reason: str, error_class: str, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "failed",
        "record_id": str(rid),
        "fold": 2,
        "failure_class": str(error_class),
        "failure_reason": str(reason).splitlines()[0][:240] if str(reason) else str(error_class),
    }
    if metadata:
        result.update(dict(metadata))
    return result


def _evaluate_record(
    *,
    rec: Mapping[str, Any],
    old_task: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    cohort: str,
    extra_meta: Mapping[str, Any],
) -> dict[str, Any]:
    Hs = int(rec.get("H_step", h6_c11b.physical_step_frames(float(rec["rate_hz"]))))
    cycle_frames = int(rec.get("cycle_frames", h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))))
    min_origin = cycle_frames + Hs
    edges = np.asarray(rec["edges"], dtype=np.int64)
    y = np.asarray(rec["y"], dtype=np.float64)
    selection = old_task["selection"]
    in_fit = list(fold_spec["inner"]["fit_cycles"])
    in_cal = list(fold_spec["inner"]["calibration_cycles"])
    in_val = list(fold_spec["inner"]["validation_cycles"])
    fin_fit = list(fold_spec["final"]["fit_cycles"])
    fin_cal = list(fold_spec["final"]["calibration_cycles"])
    test_cycles = list(fold_spec["final"]["test_cycles"])

    in_state = h6_c17._fit_chart_and_huber(rec, in_fit, cycle_frames)
    inner_raw, inner_hub = h6_c18._inner_fit_models(
        rec=rec,
        state=in_state,
        fit_cycles=in_fit,
        H_step=Hs,
        min_origin=min_origin,
        eta_raw=float(selection["eta_raw"]["selected_eta"]),
        eta_huber=float(selection["eta_huber_reconstructed_x"]["selected_eta"]),
    )
    in_cal_origins, in_cal_cids, in_cal_w = _guarded_origins(edges, in_cal, Hs, min_origin)
    in_val_origins, in_val_cids, _ = _guarded_origins(edges, in_val, Hs, min_origin)
    in_union = np.unique(np.concatenate((in_cal_origins, in_val_origins)))
    d_scale_inner = h6_c17._fit_branch_disagreement_scale(
        inner_raw, inner_hub, in_state, rec, in_fit, Hs, min_origin, float(selection["alpha_inner_cal"]),
    )
    inner_replay = _replay_baseline(
        rec=rec,
        state=in_state,
        raw_branch=inner_raw,
        hub_branch=inner_hub,
        fit_cycles=in_fit,
        eval_origins=in_union,
        alpha_prior=float(selection["alpha_inner_cal"]),
        d_scale=float(d_scale_inner),
        kappa_prior=float(selection["kappa_prior_plain_ewma"]),
        cycle_frames=cycle_frames,
        H_step=Hs,
    )
    in_cal_idx = _locate_rows(in_union, in_cal_origins)
    in_val_idx = _locate_rows(in_union, in_val_origins)
    inner_x, inner_z = _build_head_features(
        rec=rec,
        state=in_state,
        origins=in_union,
        base_prediction=inner_replay["pred_blend"],
        alpha=inner_replay["alpha"],
        H_step=Hs,
    )
    inner_targets = _w46_target(np.asarray(in_state["x"]), in_union, Hs)
    inner_residual = inner_targets - inner_replay["pred_blend"][:, 9:18]
    inner_selection = _select_inner_options(
        x_fit=inner_x[in_cal_idx],
        z_fit=inner_z[in_cal_idx],
        residual_fit=inner_residual[in_cal_idx],
        fit_weights=in_cal_w,
        x_val=inner_x[in_val_idx],
        z_val=inner_z[in_val_idx],
        baseline_val=inner_replay["pred_blend"][in_val_idx, 9:18],
        target_val=inner_targets[in_val_idx],
        val_cids=in_val_cids,
        val_cycles=in_val,
    )
    del inner_x, inner_z, inner_targets, inner_residual, in_state, inner_raw, inner_hub, inner_replay

    fin_state = h6_c17._fit_chart_and_huber(rec, fin_fit, cycle_frames)
    fin_cal_origins, fin_cal_cids, fin_cal_w = _guarded_origins(edges, fin_cal, Hs, min_origin)
    test_origins, test_cids, test_per_cycle = h6_c11b.enumerate_common_8h_origins_step(edges, test_cycles, Hs)
    if test_origins.size == 0:
        raise h6_core.H6Failure("empty C17 common 8H test origin set", "support_failure")
    support_check = _check_reference_support(
        old_task, rec, test_cycles, Hs, test_origins, test_cids, test_per_cycle,
    )
    final_union = np.unique(np.concatenate((fin_cal_origins, test_origins)))
    archived_raw = old_task["linear_coefficients"]["raw"]
    archived_hub = old_task["linear_coefficients"]["huber_s"]
    final_replay = _replay_baseline(
        rec=rec,
        state=fin_state,
        raw_branch=archived_raw,
        hub_branch=archived_hub,
        fit_cycles=fin_fit,
        eval_origins=final_union,
        alpha_prior=float(selection["alpha_final"]),
        d_scale=float(selection["d_scale_alpha_final"]),
        kappa_prior=float(selection["kappa_prior_plain_ewma"]),
        cycle_frames=cycle_frames,
        H_step=Hs,
    )
    fin_cal_idx = _locate_rows(final_union, fin_cal_origins)
    test_idx = _locate_rows(final_union, test_origins)
    final_x, final_z = _build_head_features(
        rec=rec,
        state=fin_state,
        origins=final_union,
        base_prediction=final_replay["pred_blend"],
        alpha=final_replay["alpha"],
        H_step=Hs,
    )
    final_targets = _w46_target(np.asarray(fin_state["x"]), final_union, Hs)
    final_residual = final_targets - final_replay["pred_blend"][:, 9:18]
    baseline_test = final_replay["pred_blend"][test_idx]
    target_test_18 = _six_step_target(np.asarray(fin_state["x"]), test_origins, Hs)
    selected_lambdas = [
        float(opt["selected_lambda"])
        for opt in inner_selection.values()
        if opt["selected_variant"] == "ridge" and opt["selected_lambda"] is not None
    ]
    unique_lambdas = tuple(sorted(set(selected_lambdas)))
    final_family = _ridge_family_predict(
        final_x[fin_cal_idx],
        final_z[fin_cal_idx],
        final_residual[fin_cal_idx],
        fin_cal_w,
        final_x[test_idx],
        final_z[test_idx],
        unique_lambdas,
        RANKS,
    ) if unique_lambdas else {}

    predictions: dict[str, np.ndarray] = {"Frozen": baseline_test}
    for arm in ARM_NAMES:
        option = inner_selection[arm]
        if option["selected_variant"] == "NoHead":
            predictions[arm] = baseline_test
            continue
        lam = float(option["selected_lambda"])
        pred = baseline_test.copy()
        pred[:, 9:18] += final_family[lam][arm]
        predictions[arm] = pred
    arms = {
        arm: _score_w46(prediction, target_test_18, test_cids, test_cycles)
        for arm, prediction in predictions.items()
    }
    for arm, score in arms.items():
        counts = {str(k): int(v["origin_count"]) for k, v in score["W_46"]["per_cycle"].items()}
        if counts != {str(k): int(v) for k, v in test_per_cycle.items()}:
            raise h6_core.H6Failure(f"C19 {arm}/W46 support differs from archived C17", "support_mismatch")
    old_baseline = old_task["arms"]["Linear_PlainEWMA"]["W_46"]
    replay_delta = _max_score_delta(arms["Frozen"]["W_46"], old_baseline)
    if replay_delta > REPLAY_TOL:
        raise h6_core.H6Failure(
            f"C17 PlainEWMA replay exceeded {REPLAY_TOL:g}: {replay_delta:.9g}",
            "reference_replay_mismatch",
        )
    paired: dict[str, Any] = {}
    arm_values = {
        arm: {metric: float(score["W_46"]["cycle_equal_summary"][metric]) for metric in METRICS}
        for arm, score in arms.items()
    }
    for candidate, baseline in CONTRASTS:
        paired[f"{candidate}_vs_{baseline}"] = {
            metric: {
                "delta": arm_values[candidate][metric] - arm_values[baseline][metric],
                "relative_delta": (
                    (arm_values[candidate][metric] - arm_values[baseline][metric]) / arm_values[baseline][metric]
                    if abs(arm_values[baseline][metric]) > 1e-15 else None
                ),
            }
            for metric in METRICS
        }

    fit_inner_origins, _, _ = _guarded_origins(edges, in_fit, Hs, min_origin, future_steps=2)
    fit_final_origins, _, _ = _guarded_origins(edges, fin_fit, Hs, min_origin, future_steps=2)
    task: dict[str, Any] = {
        "status": "ok",
        "record_id": str(rec["record_id"]),
        "fold": 2,
        "cohort": str(cohort),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": Hs,
        "cycle_frames": cycle_frames,
        "n_blocks_total": int(rec["n_cycles"]),
        "channels": int(rec["channels"]),
        "inner_cycles": {"fit": in_fit, "cal": in_cal, "val": in_val},
        "final_cycles": {"fit": fin_fit, "cal": fin_cal, "test": test_cycles},
        "support": {
            "inner_fit_origins": int(fit_inner_origins.size),
            "inner_cal_origins": int(in_cal_origins.size),
            "inner_val_origins": int(in_val_origins.size),
            "final_fit_origins": int(fit_final_origins.size),
            "final_cal_origins": int(fin_cal_origins.size),
            "test_origins": int(test_origins.size),
            "test_origin_sha256": support_check["test_origin_sha256"],
            "test_origin_count_by_cycle": support_check["test_origin_count_by_cycle"],
        },
        "reference_replay": {
            "arm": "C17 Linear_PlainEWMA",
            "compared_metrics": list(METRICS),
            "max_abs_score_delta": replay_delta,
            "tolerance": REPLAY_TOL,
            "support_check": support_check,
        },
        "head": {
            "inner_selection": inner_selection,
            "inner_d_scale_reconstructed": float(d_scale_inner),
            "final_alpha_prior": float(selection["alpha_final"]),
            "final_d_scale_archived": float(selection["d_scale_alpha_final"]),
            "kappa_prior_archived": float(selection["kappa_prior_plain_ewma"]),
            "selected_lambdas_refit": list(unique_lambdas),
            "no_head_selected": [arm for arm in ARM_NAMES if inner_selection[arm]["selected_variant"] == "NoHead"],
        },
        "arms": arms,
        "paired_contrasts": paired,
    }
    task.update(dict(extra_meta))
    del fin_state, final_x, final_z, final_targets, final_residual, final_family, predictions
    gc.collect()
    return task


def _source_manifest(group_id: str, c17_index: Mapping[str, Any], c17_digest: str, toy_refs: Mapping[str, Any] | None) -> dict[str, Any]:
    sources: dict[str, Any] = {
        "c17_index": {"path": Path(h6_c17.DEFAULT_INDEX).name, "sha256": h6_core.sha256_file(h6_c17.DEFAULT_INDEX)},
        "c17_group": {"path": f"c17_linear_slow_fast_{group_id}.json", "sha256": c17_digest},
    }
    if toy_refs is not None:
        sources["toy_c13"] = {"path": h6_c17.TOY_C13_SOURCE.name, "sha256": str(toy_refs["c13_source_sha256"])}
        sources["toy_c14"] = {"path": h6_c17.TOY_C14_SOURCE.name, "sha256": str(toy_refs["c14_source_sha256"])}
        proto_path = h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
        sources["b1_model_protocol"] = {"path": proto_path.name, "sha256": h6_core.sha256_file(proto_path)}
    return sources


def _run_group(group_id: str) -> dict[str, Any]:
    c17_index, c17_payload, c17_path, c17_digest, toy_refs = h6_c18._load_c17_sources(group_id)
    group_meta = c17_index["groups"][group_id]
    record_ids = h6_c17._sort_ids([
        str(task["record_id"])
        for task in c17_payload["tasks"].values()
        if int(task.get("fold", -1)) == 2
    ])
    expected_records = int(group_meta["expected_tasks"]) // 2
    if len(record_ids) != expected_records:
        raise h6_core.H6Failure(f"C17 Fold-2 membership count mismatch for {group_id}", "reference_mismatch")
    archived_ids = [str(v) for v in c17_payload.get("membership", {}).get("record_ids", [])]
    if record_ids != archived_ids:
        raise h6_core.H6Failure(f"C17 Fold-2 IDs differ from archived membership for {group_id}", "reference_mismatch")
    manifest_rows = h6_c17.h6_late.load_manifest_records() if group_id == h6_c17.TOY_GROUP_KEY else None
    b1_proto = None
    if group_id == h6_c17.TOY_GROUP_KEY:
        b1_path = h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
        b1_proto = h6_core.strict_json_load(b1_path)
        if toy_refs is None or record_ids != toy_refs["record_ids"]:
            raise h6_core.H6Failure("C17 Toy membership differs from saved C13/C14 references", "reference_mismatch")
    tasks: dict[str, Any] = {}
    total = len(record_ids)
    for ordinal, rid in enumerate(record_ids, start=1):
        key = f"{rid}_fold_2"
        archived_task = c17_payload["tasks"].get(key)
        meta: dict[str, Any] = {}
        try:
            if not isinstance(archived_task, Mapping) or archived_task.get("status") != "ok":
                reason = "archived C17 Fold-2 task is missing or failed"
                tasks[key] = _task_failure(rid, reason, "ReferenceFailure")
                print(f"[C19 {group_id} {ordinal}/{total}] record={rid} failed: {reason}", flush=True)
            else:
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
                print(f"[C19 {group_id} {ordinal}/{total}] record={rid} fold=2", flush=True)
                task = _evaluate_record(
                    rec=rec,
                    old_task=archived_task,
                    fold_spec=fold_spec,
                    cohort=cohort,
                    extra_meta=meta,
                )
                tasks[key] = task
                print(
                    "   n={n} replay_max={d:.3g} Frozen={f:.6f} RRR2={r:.6f}".format(
                        n=task["support"]["test_origins"],
                        d=task["reference_replay"]["max_abs_score_delta"],
                        f=task["arms"]["Frozen"]["W_46"]["cycle_equal_summary"]["trace_S_E"],
                        r=task["arms"]["RRR2"]["W_46"]["cycle_equal_summary"]["trace_S_E"],
                    ),
                    flush=True,
                )
                del rec, task
        except Exception as exc:
            reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
            tasks[key] = _task_failure(rid, reason, type(exc).__name__, meta)
            print(f"   failed ({type(exc).__name__}): {reason}", flush=True)
        gc.collect()
    succeeded = sum(1 for task in tasks.values() if task.get("status") == "ok")
    failed = len(record_ids) - succeeded
    payload: dict[str, Any] = {
        "schema": "omp.toyoshima.rollout_h6_c19_low_rank_residual_group.v1",
        "status": "complete" if failed == 0 and len(tasks) == expected_records else "partial",
        "group": group_id,
        "fold": 2,
        "protocol_lock": frozen_protocol_descriptor(),
        "source_references": _source_manifest(group_id, c17_index, c17_digest, toy_refs),
        "membership": {
            "n_records_expected": expected_records,
            "record_ids": record_ids,
            "n_tasks_expected": expected_records,
            "n_tasks_completed": succeeded,
            "n_tasks_failed": failed,
        },
        "summary": _summarize_group(group_id, tasks),
        "tasks": tasks,
    }
    if group_id == h6_c17.TOY_GROUP_KEY:
        payload["membership"].update({
            "awake_record_count_expected": 7,
            "anesthesia_record_count_expected": 8,
            "awake_animal_count_expected": 6,
            "anesthesia_animal_count_expected": 8,
            "blindness_claim": False,
        })
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h6_c18._write_json_atomic(path, payload)


def _load_prior_groups() -> dict[str, Any]:
    if not INDEX_PATH.is_file():
        return {}
    payload = h6_core.strict_json_load(INDEX_PATH)
    if (
        payload.get("schema") != "omp.toyoshima.rollout_h6_c19_low_rank_residual_index.v1"
        or payload.get("protocol_lock", {}).get("protocol_sha256") != frozen_protocol_descriptor()["protocol_sha256"]
    ):
        raise h6_core.H6Failure("existing C19 index has a different protocol", "protocol_mismatch")
    valid: dict[str, Any] = {}
    for group_id, entry in payload.get("groups", {}).items():
        if group_id not in GROUP_ORDER:
            raise h6_core.H6Failure(f"unexpected group in existing C19 index: {group_id}", "protocol_mismatch")
        expected_rel = f"c19_fold2_results/c19_low_rank_residual_{group_id}.json"
        if str(entry.get("output_path")) != expected_rel:
            raise h6_core.H6Failure(f"existing C19 output path differs for {group_id}", "reference_mismatch")
        artifact = ROUND_DIR / expected_rel
        if not artifact.is_file() or h6_core.sha256_file(artifact) != str(entry.get("sha256")):
            raise h6_core.H6Failure(f"existing C19 output hash mismatch for {group_id}", "reference_hash_mismatch")
        valid[group_id] = dict(entry)
    return valid


def _update_index(
    group_payloads: Mapping[str, Mapping[str, Any]],
    failures: Mapping[str, Mapping[str, Any]],
    previous_groups: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for group_id in GROUP_ORDER:
        if group_id in group_payloads:
            payload = group_payloads[group_id]
            if payload.get("status") == "failed":
                groups[group_id] = dict(failures[group_id])
            else:
                path = OUTPUT_DIR / f"c19_low_rank_residual_{group_id}.json"
                groups[group_id] = {
                    "status": str(payload["status"]),
                    "output_path": str(path.relative_to(ROUND_DIR)),
                    "sha256": h6_core.sha256_file(path),
                    "expected_tasks": int(payload["membership"]["n_tasks_expected"]),
                    "completed": int(payload["membership"]["n_tasks_completed"]),
                    "failed": int(payload["membership"]["n_tasks_failed"]),
                    "summary": payload["summary"],
                }
        elif group_id in failures:
            groups[group_id] = dict(failures[group_id])
        elif group_id in previous_groups:
            groups[group_id] = dict(previous_groups[group_id])
    all_present = set(groups) == set(GROUP_ORDER)
    all_complete = all(groups[g].get("status") == "complete" for g in groups)
    return {
        "schema": "omp.toyoshima.rollout_h6_c19_low_rank_residual_index.v1",
        "status": "complete" if all_present and all_complete else "partial",
        "protocol_lock": frozen_protocol_descriptor(),
        "group_order": list(GROUP_ORDER),
        "groups": groups,
        "engineering_trial_note": "An initial clean14 engineering trial exposed the 9D-vs-18D W46 scoring seam; it is superseded and is not a scientific result.",
    }


def _run(groups: Sequence[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    previous_groups = _load_prior_groups()
    results: dict[str, Mapping[str, Any]] = {}
    failures: dict[str, Mapping[str, Any]] = {}
    for group_id in groups:
        start = time.time()
        print(f"[C19] begin group={group_id}", flush=True)
        try:
            payload = _run_group(group_id)
            output = OUTPUT_DIR / f"c19_low_rank_residual_{group_id}.json"
            _write_json(output, payload)
            results[group_id] = payload
        except Exception as exc:
            reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
            output = OUTPUT_DIR / f"c19_low_rank_residual_{group_id}.json"
            failed_payload = {
                "schema": "omp.toyoshima.rollout_h6_c19_low_rank_residual_group.v1",
                "status": "failed",
                "group": group_id,
                "fold": 2,
                "failure": {"class": type(exc).__name__, "reason": reason},
                "protocol_lock": frozen_protocol_descriptor(),
                "tasks": {},
            }
            _write_json(output, failed_payload)
            results[group_id] = failed_payload
            failures[group_id] = {
                "status": "failed",
                "output_path": str(output.relative_to(ROUND_DIR)),
                "sha256": h6_core.sha256_file(output),
                "failure_class": type(exc).__name__,
                "failure_reason": reason,
            }
            print(f"[C19] group={group_id} failed ({type(exc).__name__}): {reason}", flush=True)
        _write_json(INDEX_PATH, _update_index(results, failures, previous_groups))
        print(f"[C19] end group={group_id} elapsed_s={time.time() - start:.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", choices=("all", *GROUP_ORDER), default=("all",))
    args = parser.parse_args()
    if "all" in args.group:
        if len(args.group) != 1:
            parser.error("--group all cannot be combined with individual groups")
        groups = GROUP_ORDER
    else:
        selected = set(args.group)
        groups = tuple(group for group in GROUP_ORDER if group in selected)
    _run(groups)


if __name__ == "__main__":
    main()

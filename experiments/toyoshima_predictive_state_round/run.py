"""CLI for the toyoshima predictive-state round.

All three cards are implemented and executable: Card 1 source-only ridge,
Card 2 richer-C shape x same-H, and Card 3 non-overlap local-invariant state
one/two-step affine prediction. Accepted cardN artifacts are read-only inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from experiments.toyoshima_predictive_state_round import core

SMOKE_TARGET_ANIMALS = ("1", "15", "17", "23")
LITERAL_NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
CARD2_CELLS = ("B1", "BH", "C_plus", "C_plus_H")
CARD2_NEW_CELLS = ("C_plus", "C_plus_H")
OLD_PRIMARY_MEAN = 0.0034329927346839735
OLD_PRIMARY_MEDIAN = 0.0005603873049494044
OLD_H_VS_Q_MEAN = 3.285388244919963e-06


def _json_safe(value: Any) -> Any:
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _close(left: float, right: float, tol: float = 1e-10) -> bool:
    return abs(float(left) - float(right)) <= tol * max(1.0, abs(float(right)))


def _median(values: Sequence[float]) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _payload(episodes: Mapping[str, core.Episode], row: core.SourceRow) -> dict[str, Any]:
    episode = episodes[row.episode_id]
    return {
        "sign_C": int(episode.sign_C),
        "psi_C": float(episode.psi_C),
        "psi_H": float(episode.psi_H),
        "psi_F": float(episode.psi_F),
    }


def _old_unit_losses(
    unit_id: str,
    membership: Sequence[tuple[str, Fraction]],
    episodes: Mapping[str, core.Episode],
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    model_rows = {
        str(row["episode_id"]): row
        for row in snapshot["episode_rows"]
        if str(row.get("target_unit_id")) == unit_id
    }
    result: dict[str, Any] = {}
    for model in ("B0", "B1", "BH"):
        losses: dict[str, float | None] = {}
        for episode_id, _ in membership:
            entry = model_rows.get(episode_id, {}).get("models", {}).get(model, {})
            prediction = entry.get("prediction")
            if entry.get("status") != "scored" or prediction is None:
                losses[episode_id] = None
                continue
            episode = episodes[episode_id]
            losses[episode_id] = float((float(episode.psi_F) - float(prediction)) ** 2)
        result[model] = core.weighted_loss(membership, losses)
    return result


def preflight(
    snapshot: Mapping[str, Any],
    ss_snapshot: Mapping[str, Any],
    bq_snapshot: Mapping[str, Any],
    plan: Mapping[str, Any],
    episodes: Mapping[str, core.Episode],
    folds: Sequence[core.Fold],
) -> dict[str, Any]:
    checks = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        if not ok:
            raise core.RoundError(f"preflight failed: {name} ({detail})")
        checks.append({"name": name, "status": "passed"})

    check("episode_slots_260", len(episodes) == 260, len(episodes))
    check("fold_slots_76", len(folds) == 76, len(folds))
    old_status = [fold.old_status for fold in folds]
    check("old_scored_62", old_status.count("scored") == 62, old_status.count("scored"))
    check("old_unsupported_14", old_status.count("unsupported_target_unit") == 14, old_status.count("unsupported_target_unit"))

    # Two pinned caches must describe identical frozen features and frozen old predictions.
    ss_blocks = {str(row["block_id"]): row for row in ss_snapshot["block_rows"]}
    history_blocks = {str(row["block_id"]): row for row in snapshot["block_rows"]}
    check("cache_block_ids_match", set(ss_blocks) == set(history_blocks), len(history_blocks))
    psi_mismatch = [key for key in history_blocks if ss_blocks[key].get("psi") != history_blocks[key].get("psi")]
    check("cache_block_psi_identical", not psi_mismatch, psi_mismatch[:3])
    ss_episodes = {str(row["episode_id"]): row for row in ss_snapshot["episode_rows"]}
    history_episodes = {str(row["episode_id"]): row for row in snapshot["episode_rows"]}
    pred_mismatch = [
        key
        for key in history_episodes
        if ss_episodes[key]["models"]["B1"]["prediction"] != history_episodes[key]["models"]["B1"]["prediction"]
    ]
    check("cache_old_B1_predictions_identical", not pred_mismatch, pred_mismatch[:3])

    anchor_counts = {str(row["sample_id"]): int(row["anchor_count"]) for row in plan["records"]}
    unit_rows = {str(row["target_unit_id"]): row for row in snapshot["unit_rows"]}
    quad_units = {str(row["target_unit_id"]): row for row in bq_snapshot["unit_rows"]}
    check("bq_unit_slots_76", len(quad_units) == 76, len(quad_units))
    check("bq_scored_62", sum(row["status"] == "scored" for row in quad_units.values()) == 62)

    old_recomputed: dict[str, dict[str, Any]] = {}
    target_counts = 0
    for fold in folds:
        membership = core.target_membership(fold, episodes, anchor_counts)
        target_counts += len(membership)
        old = _old_unit_losses(fold.target_unit_id, membership, episodes, snapshot)
        old_recomputed[fold.target_unit_id] = old
        if fold.old_status == "scored":
            cached = unit_rows[fold.target_unit_id]["losses"]
            for model in ("B0", "B1", "BH"):
                value = old[model]["loss"]
                check(
                    f"old_unit_loss_recompute_{fold.target_unit_id}_{model}",
                    value is not None and _close(value, cached[model], 1e-10),
                    (value, cached.get(model)),
                )
            for episode_id, weight in membership:
                row = history_episodes[episode_id]
                if row["target_weight_exact"] != core.fraction_text(weight):
                    raise core.RoundError(f"target weight mismatch: {episode_id}")
                for model in ("B0", "B1", "BH"):
                    entry = row["models"][model]
                    recomputed = (float(episodes[episode_id].psi_F) - float(entry["prediction"])) ** 2
                    if not _close(recomputed, float(entry["loss"]), 1e-10):
                        raise core.RoundError(f"cached episode loss mismatch: {episode_id} {model}")
        else:
            cached = unit_rows[fold.target_unit_id]
            if cached.get("losses") is not None:
                raise core.RoundError(f"unsupported unit unexpectedly carries losses: {fold.target_unit_id}")
    check("target_episode_slots_260", target_counts == 260, target_counts)

    # Old BQ cache must agree on the shared frozen quantities and give the stored global contrast.
    for unit_id, quad in quad_units.items():
        if quad["status"] != "scored":
            check(f"bq_unsupported_no_losses_{unit_id}", quad.get("losses") is None)
            continue
        history = unit_rows[unit_id]["losses"]
        for model in ("B0", "B1", "BH"):
            if not _close(quad["losses"][model], history[model], 1e-12):
                raise core.RoundError(f"BQ cache disagrees with history cache: {unit_id} {model}")
    old_units = []
    for fold in folds:
        if fold.old_status != "scored":
            old_units.append({"animal": fold.animal, "AN": fold.AN, "neuron": fold.neuron, "old_delta_H": None, "old_delta_Q": None, "old_delta_B0": None})
            continue
        losses = unit_rows[fold.target_unit_id]["losses"]
        qloss = quad_units[fold.target_unit_id]["losses"]["BQ"]
        old_units.append(
            {
                "animal": fold.animal,
                "AN": fold.AN,
                "neuron": fold.neuron,
                "old_delta_H": float(losses["BH"]) - float(losses["B1"]),
                "old_delta_Q": float(losses["BH"]) - float(qloss),
                "old_delta_B0": float(losses["BH"]) - float(losses["B0"]),
            }
        )
    old_summary = core.summarize_values(core.unit_animal_summary(old_units, "old_delta_H"))
    check("old_primary_mean_pin", _close(old_summary["mean"], OLD_PRIMARY_MEAN, 1e-12), old_summary["mean"])
    check("old_primary_median_pin", _close(old_summary["median"], OLD_PRIMARY_MEDIAN, 1e-12), old_summary["median"])
    check("old_primary_negative_animals_8", old_summary["negative"] == 8, old_summary["negative"])
    old_q_summary = core.summarize_values(core.unit_animal_summary(old_units, "old_delta_Q"))
    check("old_H_vs_Q_mean_pin", _close(old_q_summary["mean"], OLD_H_VS_Q_MEAN, 1e-12), old_q_summary["mean"])

    return {
        "status": "passed",
        "checks": checks,
        "check_count": len(checks),
        "target_episode_slots": target_counts,
        "old_primary": old_summary,
        "old_H_vs_Q": old_q_summary,
        "anchor_counts": anchor_counts,
        "old_unit_losses": old_recomputed,
    }


def fit_and_score_fold(
    fold: core.Fold,
    episodes: Mapping[str, core.Episode],
    membership: Sequence[tuple[str, Fraction]],
    selection: Mapping[str, Any],
    old_losses: Mapping[str, Any],
) -> dict[str, Any]:
    reasons: list[str] = []
    if selection["status"] != "selected":
        return {
            "target_unit_id": fold.target_unit_id,
            "animal": fold.animal,
            "AN": fold.AN,
            "neuron": fold.neuron,
            "old_status": fold.old_status,
            "donors": list(fold.donors),
            "source_episode_count": len(fold.rows),
            "source_rows": [
                {
                    "episode_id": row.episode_id,
                    "animal": row.animal,
                    "record_id": row.record_id,
                    "anchor_index": row.anchor_index,
                    "weight_exact": core.fraction_text(row.weight),
                }
                for row in fold.rows
            ],
            "categories": list(fold.categories),
            "cv": selection,
            "outer_fit": None,
            "target_predictions": [],
            "unit_losses": {"B0_cached": old_losses.get("B0", {}).get("loss") if fold.old_status == "scored" else None},
            "unit_contributions_BH": None,
            "status": "tuning_unsupported" if fold.old_status == "scored" else "unsupported_target_unit",
            "reasons": ["tuning_unsupported"],
        }
    lam = float(selection["selected_lambda"])
    payload = [_payload(episodes, row) for row in fold.rows]
    weights = [row.weight for row in fold.rows]
    fits = {model: core.fit_ridge(model, payload, fold.categories, weights, lam) for model in core.CARD1_MODELS}
    fit_rows = {
        model: {
            "status": fit.status,
            "lambda": fit.lam,
            "n_rows": fit.n_rows,
            "categories": list(fit.categories),
            "column_names": list(fit.column_names),
            "column_norms": list(fit.column_norms),
            "scale": list(fit.scale),
            "beta_scaled": None if fit.beta_scaled is None else list(fit.beta_scaled),
            "beta_raw": None if fit.beta_raw is None else list(fit.beta_raw),
            "rank": fit.rank,
            "zero_norm_columns": list(fit.zero_norm_columns),
        }
        for model, fit in fits.items()
    }
    for model, fit in fits.items():
        if fit.status != "ok":
            reasons.append(f"{model}_fit_{fit.status}")

    episode_losses: dict[str, dict[str, float | None]] = {model: {} for model in core.CARD1_MODELS}
    predictions: list[dict[str, Any]] = []
    contributions: dict[str, list[float]] = {"psi_C": [], "psi_H": []}
    contribution_weights: list[float] = []
    for episode_id, weight in membership:
        episode = episodes[episode_id]
        values = {"psi_C": episode.psi_C, "psi_H": episode.psi_H, "psi_F": episode.psi_F}
        row: dict[str, Any] = {
            "episode_id": episode_id,
            "record_id": episode.record_id,
            "anchor_index": episode.anchor_index,
            "weight_exact": core.fraction_text(weight),
            "feature_status": episode.status,
            "sign_C": episode.sign_C,
            "psi_C": episode.psi_C,
            "psi_H": episode.psi_H,
            "psi_F": episode.psi_F,
            "predictions": {},
            "losses": {},
        }
        for model in core.CARD1_MODELS:
            if fold.old_status != "scored":
                row["predictions"][model] = None
                row["losses"][model] = None
                episode_losses[model][episode_id] = None
                continue
            if episode.status != "supported":
                row["predictions"][model] = None
                row["losses"][model] = None
                episode_losses[model][episode_id] = None
                continue
            predicted = core.predict_row(fits[model], int(episode.sign_C), values)
            if predicted["status"] != "supported":
                row["predictions"][model] = None
                row["losses"][model] = None
                episode_losses[model][episode_id] = None
                reasons.append(f"{model}_prediction_{predicted['status']}")
                continue
            prediction = float(predicted["prediction"])
            loss = float((float(episode.psi_F) - prediction) ** 2)
            row["predictions"][model] = prediction
            row["losses"][model] = loss
            episode_losses[model][episode_id] = loss
            if model == "BH":
                row["contributions_BH"] = predicted["contributions"]
                contributions["psi_C"].append(float(predicted["contributions"]["psi_C"]))
                contributions["psi_H"].append(float(predicted["contributions"]["psi_H"]))
                contribution_weights.append(float(weight))
        predictions.append(row)

    unit_losses: dict[str, Any] = {
        "B0_cached": old_losses.get("B0", {}).get("loss") if fold.old_status == "scored" else None
    }
    for model in core.CARD1_MODELS:
        aggregate = core.weighted_loss(membership, episode_losses[model])
        unit_losses[model] = aggregate["loss"]
        if fold.old_status == "scored" and aggregate["status"] != "complete":
            reasons.append(f"{model}_unit_loss_{aggregate['status']}")
    unit_contrib: dict[str, float] | None = None
    if contributions["psi_C"] and len(contributions["psi_C"]) == len(membership):
        total_weight = sum(contribution_weights)
        unit_contrib = {
            name: float(sum(value * weight for value, weight in zip(values, contribution_weights)) / total_weight)
            for name, values in contributions.items()
        }
    if unit_contrib is not None:
        unit_contrib["category"] = float(
            sum(
                float(row["contributions_BH"]["onehot_s_C=-1"] if row["sign_C"] == -1 else row["contributions_BH"]["onehot_s_C=+1"]) * float(Fraction(row["weight_exact"]))
                for row in predictions
                if row.get("contributions_BH")
            )
        )
    if fold.old_status != "scored":
        status = "unsupported_target_unit"
    elif any(unit_losses[model] is None for model in core.CARD1_MODELS):
        status = "undefined"
    else:
        status = "scored"
    return {
        "target_unit_id": fold.target_unit_id,
        "animal": fold.animal,
        "AN": fold.AN,
        "neuron": fold.neuron,
        "old_status": fold.old_status,
        "donors": list(fold.donors),
        "source_episode_count": len(fold.rows),
        "source_rows": [
            {
                "episode_id": row.episode_id,
                "animal": row.animal,
                "record_id": row.record_id,
                "anchor_index": row.anchor_index,
                "weight_exact": core.fraction_text(row.weight),
            }
            for row in fold.rows
        ],
        "categories": list(fold.categories),
        "cv": selection,
        "outer_fit": fit_rows,
        "target_predictions": predictions,
        "unit_losses": unit_losses,
        "unit_contributions_BH": unit_contrib,
        "status": status,
        "reasons": sorted(set(reasons)),
    }


def run_card1(phase: str) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = core.read_json(core.project_path(core.PROTOCOL_REL))
    pins = core.verify_protocol_pins(protocol)
    snapshot = core.read_json(core.project_path(core.HISTORY_RESULTS_REL))
    ss_snapshot = core.read_json(core.project_path(core.SS_RESULTS_REL))
    bq_snapshot = core.read_json(core.project_path(core.CURRENT_QUADRATIC_RESULTS_REL))
    plan = core.read_json(core.project_path(core.PLAN_REL))
    episodes = core.build_episodes(snapshot)
    folds = core.build_folds(snapshot, plan, episodes)
    checks = preflight(snapshot, ss_snapshot, bq_snapshot, plan, episodes, folds)
    anchor_counts = checks["anchor_counts"]
    old_unit_losses = checks["old_unit_losses"]
    old_units = {str(row["target_unit_id"]): row for row in snapshot["unit_rows"]}
    quad_units = {str(row["target_unit_id"]): row for row in bq_snapshot["unit_rows"]}

    selected_folds = folds
    if phase == "smoke":
        selected_folds = [fold for fold in folds if fold.animal in SMOKE_TARGET_ANIMALS]
        if not selected_folds:
            raise core.RoundError("smoke subset selected no folds")

    fold_rows: list[dict[str, Any]] = []
    for fold in selected_folds:
        membership = core.target_membership(fold, episodes, anchor_counts)
        selection = core.select_lambda(fold, episodes, anchor_counts)
        row = fit_and_score_fold(fold, episodes, membership, selection, old_unit_losses[fold.target_unit_id])
        fold_rows.append(row)

    unit_rows: list[dict[str, Any]] = []
    for fold in folds:
        old = old_unit_losses[fold.target_unit_id]
        old_row = old_units[fold.target_unit_id]
        quad = quad_units[fold.target_unit_id]
        new_row = next((row for row in fold_rows if row["target_unit_id"] == fold.target_unit_id), None)
        old_losses = None
        old_deltas = None
        if old_row["status"] == "scored":
            old_losses = {
                "B0": old_row["losses"]["B0"],
                "B1": old_row["losses"]["B1"],
                "BH": old_row["losses"]["BH"],
                "BQ": quad["losses"]["BQ"],
            }
            old_deltas = {
                "H_noP": float(old_losses["BH"]) - float(old_losses["B1"]),
                "BH_minus_BQ": float(old_losses["BH"]) - float(old_losses["BQ"]),
                "BH_minus_B0": float(old_losses["BH"]) - float(old_losses["B0"]),
            }
        new_losses = None if new_row is None else new_row["unit_losses"]
        new_deltas = None
        if new_losses and all(new_losses.get(model) is not None for model in core.CARD1_MODELS):
            new_deltas = {
                "H_ridge": float(new_losses["BH"]) - float(new_losses["B1"]),
                "BH_minus_BQ": float(new_losses["BH"]) - float(new_losses["BQ"]),
                "BH_minus_B0": float(new_losses["BH"]) - float(new_losses["B0_cached"]),
            }
        unit_rows.append(
            {
                "target_unit_id": fold.target_unit_id,
                "animal": fold.animal,
                "AN": fold.AN,
                "neuron": fold.neuron,
                "expected_record_ids": list(fold.expected_record_ids),
                "old_status": fold.old_status,
                "executed": new_row is not None,
                "status": None if new_row is None else new_row["status"],
                "old_losses": old_losses,
                "old_deltas": old_deltas,
                "new_losses": None
                if new_losses is None
                else {"B0_cached": new_losses.get("B0_cached"), "B1": new_losses.get("B1"), "BH": new_losses.get("BH"), "BQ": new_losses.get("BQ")},
                "new_deltas": new_deltas,
                "new_delta_H": None if new_deltas is None else new_deltas["H_ridge"],
                "new_delta_Q": None if new_deltas is None else new_deltas["BH_minus_BQ"],
                "new_delta_B0": None if new_deltas is None else new_deltas["BH_minus_B0"],
                "old_delta_H": None if old_deltas is None else old_deltas["H_noP"],
                "old_delta_Q": None if old_deltas is None else old_deltas["BH_minus_BQ"],
                "old_delta_B0": None if old_deltas is None else old_deltas["BH_minus_B0"],
                "unit_contributions_BH": None if new_row is None else new_row["unit_contributions_BH"],
            }
        )

    executed_units = [row for row in unit_rows if row["executed"]]
    paired_units = [row for row in executed_units if row["new_delta_H"] is not None and row["old_delta_H"] is not None]
    metrics = {
        "new_delta_H": core.summarize_values(core.unit_animal_summary(executed_units, "new_delta_H")),
        "new_delta_Q": core.summarize_values(core.unit_animal_summary(executed_units, "new_delta_Q")),
        "new_delta_B0": core.summarize_values(core.unit_animal_summary(executed_units, "new_delta_B0")),
        "old_delta_H": core.summarize_values(core.unit_animal_summary(unit_rows, "old_delta_H")),
        "old_delta_Q": core.summarize_values(core.unit_animal_summary(unit_rows, "old_delta_Q")),
        "paired_new_delta_H": core.summarize_values(core.unit_animal_summary(paired_units, "new_delta_H")),
        "paired_old_delta_H": core.summarize_values(core.unit_animal_summary(paired_units, "old_delta_H")),
        "paired_new_delta_Q": core.summarize_values(core.unit_animal_summary(paired_units, "new_delta_Q")),
        "paired_old_delta_Q": core.summarize_values(core.unit_animal_summary(paired_units, "old_delta_Q")),
    }
    contributions_summary = {}
    for name in ("psi_C", "psi_H", "category"):
        unit_view = [
            {
                "animal": row["animal"],
                "AN": row["AN"],
                "contribution": None if row["unit_contributions_BH"] is None else row["unit_contributions_BH"][name],
            }
            for row in executed_units
        ]
        contributions_summary[name] = core.summarize_values(core.unit_animal_summary(unit_view, "contribution"))

    # Selection stability and shrinkage diagnostics. These describe the estimator
    # diagnostic; they do not create a new acceptance gate.
    lower, upper = core.LAMBDA_GRID[0], core.LAMBDA_GRID[-1]
    boundary_folds = [
        row["target_unit_id"]
        for row in fold_rows
        if row["cv"]["selected_lambda"] in (lower, upper)
    ]
    selected_gaps = []
    for row in fold_rows:
        values = sorted(set(float(value) for value in row["cv"]["mean_loss"].values() if value is not None))
        if len(values) >= 2:
            selected_gaps.append(values[1] - values[0])
    cv_curve_mean = {
        repr(lam): float(
            sum(float(row["cv"]["mean_loss"][repr(lam)]) for row in fold_rows) / len(fold_rows)
        )
        for lam in core.LAMBDA_GRID
        if all(row["cv"]["mean_loss"][repr(lam)] is not None for row in fold_rows)
    }
    flat_units = []
    for row in unit_rows:
        flat = {"animal": row["animal"], "AN": row["AN"]}
        for model in ("B0_cached", "B1", "BH", "BQ"):
            flat[f"new_{model}"] = None if row["new_losses"] is None else row["new_losses"].get(model)
        for model in ("B0", "B1", "BH", "BQ"):
            flat[f"old_{model}"] = None if row["old_losses"] is None else row["old_losses"].get(model)
        flat_units.append(flat)
    absolute_losses = {
        model: core.summarize_values(core.unit_animal_summary(flat_units, model))
        for model in ("new_B0_cached", "new_B1", "new_BH", "new_BQ", "old_B0", "old_B1", "old_BH", "old_BQ")
    }
    old_fits = {str(row["target_unit_id"]): row["fits"]["BH"] for row in snapshot["source_fold_rows"]}
    shrinkage: dict[str, dict[str, Any]] = {}
    for name in ("psi_C", "psi_H"):
        ratios = []
        agreement = 0
        total = 0
        for row in fold_rows:
            names = row["outer_fit"]["BH"]["column_names"]
            if name not in names:
                continue
            index = names.index(name)
            ridge_beta = float(row["outer_fit"]["BH"]["beta_raw"][index])
            old_row = old_fits.get(row["target_unit_id"])
            if old_row is None or name not in old_row["column_names"]:
                continue
            old_beta = float(old_row["beta"][old_row["column_names"].index(name)])
            total += 1
            if ridge_beta * old_beta > 0:
                agreement += 1
            if abs(old_beta) > 1e-12:
                ratios.append(ridge_beta / old_beta)
        shrinkage[name] = {
            "median_ratio_to_old_OLS": _median(ratios),
            "min_ratio": None if not ratios else float(min(ratios)),
            "max_ratio": None if not ratios else float(max(ratios)),
            "sign_agreement_folds": agreement,
            "folds_compared": total,
        }
    old_positive_new_negative = sum(
        1
        for row in paired_units
        if row["old_delta_H"] is not None and row["new_delta_H"] is not None and row["old_delta_H"] > 0 and row["new_delta_H"] < 0
    )
    old_negative_new_positive = sum(
        1
        for row in paired_units
        if row["old_delta_H"] is not None and row["new_delta_H"] is not None and row["old_delta_H"] < 0 and row["new_delta_H"] > 0
    )
    diagnostics = {
        "selection_stability": {
            "selected_at_lower_boundary": sum(1 for row in fold_rows if row["cv"]["selected_lambda"] == lower),
            "selected_at_upper_boundary": sum(1 for row in fold_rows if row["cv"]["selected_lambda"] == upper),
            "boundary_folds": len(boundary_folds),
            "boundary_fraction": float(len(boundary_folds) / len(fold_rows)),
            "median_second_best_cv_gap": _median(selected_gaps),
            "cv_curve_mean_across_folds": cv_curve_mean,
            "descriptive_flag": "boundary_heavy" if boundary_folds else "interior",
        },
        "absolute_losses_animal_level": absolute_losses,
        "bh_beta_shrinkage_vs_old_OLS": shrinkage,
        "paired_sign_changes_delta_H": {
            "old_positive_to_new_negative": old_positive_new_negative,
            "old_negative_to_new_positive": old_negative_new_positive,
        },
    }
    lambda_counts: dict[str, int] = {}
    for row in fold_rows:
        value = row["cv"]["selected_lambda"]
        key = "tuning_unsupported" if value is None else repr(value)
        lambda_counts[key] = lambda_counts.get(key, 0) + 1
    animal_rows = []
    for animal in sorted({row["animal"] for row in unit_rows}, key=lambda value: int(value)):
        rows = [row for row in unit_rows if row["animal"] == animal]
        executed = [row for row in rows if row["executed"]]
        paired = [row for row in executed if row["new_delta_H"] is not None and row["old_delta_H"] is not None]
        entry: dict[str, Any] = {
            "animal": animal,
            "expected_units": len(rows),
            "old_scored_units": sum(row["old_status"] == "scored" for row in rows),
            "executed_units": len(executed),
            "new_scored_units": sum(row["new_delta_H"] is not None for row in executed),
            "paired_units": len(paired),
        }
        for field in ("new_delta_H", "new_delta_Q", "new_delta_B0", "old_delta_H", "old_delta_Q", "old_delta_B0"):
            entry[field] = core.unit_animal_summary(rows, field).get(animal)
        entry["paired_new_delta_H"] = core.unit_animal_summary(paired, "new_delta_H").get(animal)
        entry["paired_old_delta_H"] = core.unit_animal_summary(paired, "old_delta_H").get(animal)
        animal_rows.append(entry)
    stratum_rows = core.stratum_summary(executed_units, "new_delta_H")
    status_counts: dict[str, int] = {}
    for row in unit_rows:
        key = str(row["status"] if row["executed"] else ("not_executed" if row["old_status"] == "scored" else "unsupported_target_unit"))
        status_counts[key] = status_counts.get(key, 0) + 1

    result = {
        "schema": "toyoshima_predictive_state_round_card1_results_v1",
        "phase": phase,
        "protocol_sha256": core.sha256_file(core.project_path(core.PROTOCOL_REL)),
        "pinned_inputs": pins,
        "cohort": protocol["cohort"],
        "preflight": {
            "status": checks["status"],
            "check_count": checks["check_count"],
            "checks": checks["checks"],
            "target_episode_slots": checks["target_episode_slots"],
            "old_primary": checks["old_primary"],
            "old_H_vs_Q": checks["old_H_vs_Q"],
        },
        "lambda_grid": list(core.LAMBDA_GRID),
        "episode_features": [
            {
                "episode_id": episode.episode_id,
                "animal": episode.animal,
                "AN": episode.AN,
                "neuron": episode.neuron,
                "record_id": episode.record_id,
                "anchor_index": episode.anchor_index,
                "target_unit_id": episode.target_unit_id,
                "status": episode.status,
                "sign_C": episode.sign_C,
                "psi_C": episode.psi_C,
                "psi_H": episode.psi_H,
                "psi_F": episode.psi_F,
            }
            for episode in episodes.values()
        ],
        "folds": fold_rows,
        "unit_rows": unit_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "summary": {
            "lambda_counts": lambda_counts,
            "metrics": metrics,
            "contributions_BH": contributions_summary,
            "diagnostics": diagnostics,
            "coverage": {
                "target_slots": 76,
                "old_scored_units": 62,
                "old_unsupported_units": 14,
                "executed_folds": len(fold_rows),
                "executed_units": len(executed_units),
                "new_scored_units": sum(row["new_delta_H"] is not None for row in executed_units),
                "paired_units": len(paired_units),
                "status_counts": status_counts,
            },
            "old_primary_immutable": {
                "mean": OLD_PRIMARY_MEAN,
                "median": OLD_PRIMARY_MEDIAN,
                "negative_animals": 8,
                "note": "stored old unpenalized OLS BH-B1 primary; never overwritten by this ridge diagnostic",
            },
        },
        "interpretation_limits": [
            "same cohort, same processed-signal psi_F target; exploratory estimator diagnostic, not independent replication",
            "no p-values, confidence intervals, equivalence tests or new acceptance gates",
            "old unpenalized OLS primary remains immutable; ridge is a parallel estimator output",
            "BH-minus-B0 is a collapse diagnostic only; shrinkage toward the sign baseline is not a non-trivial history-dynamics gain",
            "all 76 target slots and 14 unsupported statuses remain visible; no outcome-based lambda extension or feature search",
        ],
    }
    return result, {"checks": checks, "fold_rows": len(fold_rows), "runtime": runtime_info()}


def verify_signal_label_pins(plan: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rows: list[dict[str, Any]] = []
    labels_by_record: dict[str, list[str]] = {}
    for record in plan["records"]:
        record_id = str(record["sample_id"])
        for kind in ("signal", "labels"):
            spec = record[kind]
            path = core.project_path(str(spec["path"]))
            if not path.is_file():
                raise core.RoundError(f"card2 input missing: {path}")
            actual = core.sha256_file(path)
            if actual != str(spec["sha256"]):
                raise core.RoundError(f"card2 input hash mismatch: {kind} record {record_id}")
            rows.append({"record_id": record_id, "kind": kind, "path": str(spec["path"]), "sha256": actual, "matched": True})
        lines = core.project_path(str(record["labels"]["path"])).read_text(encoding="utf-8").splitlines()
        if len(lines) != int(record["labels"]["line_count"]):
            raise core.RoundError(f"label line count mismatch: record {record_id}")
        if any(line == "" for line in lines) or len(lines) != len(set(lines)):
            raise core.RoundError(f"labels must be nonempty and unique: record {record_id}")
        mapping: dict[str, dict[str, Any]] = {}
        for neuron in LITERAL_NEURONS:
            positions = [index + 1 for index, label in enumerate(lines) if label == neuron]
            if len(positions) > 1:
                raise core.RoundError(f"duplicate literal label {neuron} in record {record_id}")
            mapping[neuron] = {"status": "present", "line_1based": positions[0]} if positions else {"status": "missing_label", "line_1based": None}
        if mapping != record["labels"]["literal_primary_rows"]:
            raise core.RoundError(f"literal row binding differs from source plan: record {record_id}")
        labels_by_record[record_id] = lines
    if len(rows) != 40:
        raise core.RoundError(f"card2 requires 40 matched pins, found {len(rows)}")
    return rows, labels_by_record


def extract_c_shape_features(
    plan: Mapping[str, Any],
    block_rows: Sequence[Mapping[str, Any]],
    labels_by_record: Mapping[str, Sequence[str]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    c_blocks: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in block_rows:
        if row["block"] == "C" and row["status"] == "supported":
            c_blocks.setdefault((str(row["record_id"]), str(row["neuron"])), []).append(row)
    features: dict[str, dict[str, Any]] = {}
    for record in plan["records"]:
        record_id = str(record["sample_id"])
        signal_path = core.project_path(str(record["signal"]["path"]))
        signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        try:
            if str(signal.dtype) != "float32" or list(signal.shape) != list(record["signal"]["shape"]) or signal.shape[1] != int(record["frames"]):
                raise core.RoundError(f"signal header mismatch during card2 extraction: record {record_id}")
            for neuron in LITERAL_NEURONS:
                spec = record["labels"]["literal_primary_rows"][neuron]
                if spec["status"] != "present":
                    continue
                channel = int(spec["line_1based"]) - 1
                series = signal[channel]
                for block in c_blocks.get((record_id, neuron), []):
                    state = core.c_shape_state(series, block["cycle_frame_bounds"], block["s2_exact"])
                    episode_id = f"record={record_id}|anchor={int(block['anchor_index'])}|neuron={neuron}"
                    features[episode_id] = {
                        "episode_id": episode_id,
                        "block_id": str(block["block_id"]),
                        "record_id": record_id,
                        "animal": str(record["animal"]),
                        "AN": int(record["anesthesia"]),
                        "neuron": neuron,
                        "anchor_index": int(block["anchor_index"]),
                        "cycle_frame_bounds": block["cycle_frame_bounds"],
                        "s2_exact": block["s2_exact"],
                        "status": state["status"],
                        "z_cos": state["z_cos"],
                        "z_sin": state["z_sin"],
                        "rms2_float": state["rms2_float"],
                        "s2_float": state["s2_float"],
                        "rms_abs_diff": state["rms_abs_diff"],
                    }
        finally:
            del signal
    supported = sum(1 for row in block_rows if row["block"] == "C" and row["status"] == "supported")
    if len(features) != supported:
        raise core.RoundError(f"expected {supported} supported C feature rows, found {len(features)}")
    rows = sorted(features.values(), key=lambda row: (int(row["animal"]), row["neuron"], int(row["anchor_index"])))
    return features, rows


def card2_fit_and_score_fold(
    fold: Mapping[str, Any],
    episode_features: Mapping[str, Mapping[str, Any]],
    z_features: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    lam = fold["cv"]["selected_lambda"]
    if lam is None:
        raise core.RoundError(f"card1 fold lacks selected lambda: {fold['target_unit_id']}")
    source_rows = fold["source_rows"]
    payload: list[dict[str, Any]] = []
    missing_source: list[str] = []
    for row in source_rows:
        episode_id = str(row["episode_id"])
        episode = episode_features[episode_id]
        z = z_features.get(episode_id)
        if episode.get("status") != "supported" or z is None or z["status"] != "supported":
            missing_source.append(episode_id)
            continue
        payload.append(
            {
                "sign_C": int(episode["sign_C"]),
                "psi_C": float(episode["psi_C"]),
                "psi_H": float(episode["psi_H"]),
                "psi_F": float(episode["psi_F"]),
                "z_cos": float(z["z_cos"]),
                "z_sin": float(z["z_sin"]),
            }
        )
    weights = [Fraction(str(row["weight_exact"])) for row in source_rows]
    fits: dict[str, core.RidgeFit | None] = {}
    if missing_source:
        fits = {cell: None for cell in CARD2_NEW_CELLS}
    else:
        for cell in CARD2_NEW_CELLS:
            fits[cell] = core.fit_ridge(cell, payload, fold["categories"], weights, float(lam))

    reuse_checks: dict[str, Any] = {
        "lambda": float(fold["outer_fit"]["B1"]["lambda"]) == float(lam) == float(fold["outer_fit"]["BH"]["lambda"]),
        "categories": fold["outer_fit"]["B1"]["categories"] == fold["categories"] == fold["outer_fit"]["BH"]["categories"],
        "scale_psi_C_matches_B1": False,
        "scale_psi_H_matches_BH": False,
    }
    for cell, fit in fits.items():
        if fit is None or fit.status != "ok" or fit.beta_raw is None:
            continue
        b1 = fold["outer_fit"]["B1"]
        bh = fold["outer_fit"]["BH"]
        names = list(fit.column_names)
        if "psi_C" in names:
            index = names.index("psi_C")
            reuse_checks["scale_psi_C_matches_B1"] = abs(
                fit.scale[index] - b1["scale"][list(b1["column_names"]).index("psi_C")]
            ) <= 1e-12 * max(1.0, abs(fit.scale[index]))
        if "psi_H" in names:
            index = names.index("psi_H")
            reuse_checks["scale_psi_H_matches_BH"] = abs(
                fit.scale[index] - bh["scale"][list(bh["column_names"]).index("psi_H")]
            ) <= 1e-12 * max(1.0, abs(fit.scale[index]))

    fit_rows = {
        cell: {
            "status": "feature_unsupported" if fit is None else fit.status,
            "lambda": float(lam),
            "n_rows": 0 if fit is None else fit.n_rows,
            "categories": list(fold["categories"]),
            "column_names": [] if fit is None else list(fit.column_names),
            "column_norms": [] if fit is None else list(fit.column_norms),
            "scale": [] if fit is None else list(fit.scale),
            "beta_scaled": None if fit is None else None if fit.beta_scaled is None else list(fit.beta_scaled),
            "beta_raw": None if fit is None else None if fit.beta_raw is None else list(fit.beta_raw),
            "rank": None if fit is None else fit.rank,
            "zero_norm_columns": [] if fit is None else list(fit.zero_norm_columns),
        }
        for cell, fit in fits.items()
    }
    targets: list[dict[str, Any]] = []
    for target in fold["target_predictions"]:
        episode_id = str(target["episode_id"])
        episode = episode_features[episode_id]
        z = z_features.get(episode_id)
        values = {
            "psi_C": None if target["psi_C"] is None else float(target["psi_C"]),
            "psi_H": None if target["psi_H"] is None else float(target["psi_H"]),
            "z_cos": None if z is None else z["z_cos"],
            "z_sin": None if z is None else z["z_sin"],
        }
        predictions = {"B1": target["predictions"].get("B1"), "BH": target["predictions"].get("BH")}
        losses = {"B1": target["losses"].get("B1"), "BH": target["losses"].get("BH")}
        for cell in CARD2_NEW_CELLS:
            if fold["old_status"] != "scored" or z is None or z["status"] != "supported" or fits[cell] is None or fits[cell].status != "ok":
                predictions[cell] = None
                losses[cell] = None
                continue
            predicted = core.predict_row(fits[cell], int(target["sign_C"]), values)
            if predicted["status"] != "supported":
                predictions[cell] = None
                losses[cell] = None
                continue
            predictions[cell] = float(predicted["prediction"])
            losses[cell] = float((float(target["psi_F"]) - float(predicted["prediction"])) ** 2)
        targets.append(
            {
                "episode_id": episode_id,
                "record_id": target["record_id"],
                "anchor_index": target["anchor_index"],
                "weight_exact": target["weight_exact"],
                "sign_C": target["sign_C"],
                "psi_C": target["psi_C"],
                "psi_H": target["psi_H"],
                "psi_F": target["psi_F"],
                "z_cos": None if z is None else z["z_cos"],
                "z_sin": None if z is None else z["z_sin"],
                "predictions": predictions,
                "losses": losses,
            }
        )
    parts = [(str(target["episode_id"]), Fraction(str(target["weight_exact"]))) for target in targets]
    unit_losses: dict[str, float | None] = {cell: None for cell in CARD2_CELLS}
    if fold["old_status"] == "scored":
        unit_losses["B1"] = fold["unit_losses"].get("B1")
        unit_losses["BH"] = fold["unit_losses"].get("BH")
        for cell in CARD2_NEW_CELLS:
            aggregate = core.weighted_loss(parts, {str(target["episode_id"]): target["losses"][cell] for target in targets})
            unit_losses[cell] = aggregate["loss"] if aggregate["status"] == "complete" else None
    deltas = None
    if all(unit_losses[cell] is not None for cell in CARD2_CELLS):
        scalar = float(unit_losses["BH"]) - float(unit_losses["B1"])
        rich_h = float(unit_losses["C_plus_H"]) - float(unit_losses["C_plus"])
        deltas = {
            "scalar_H": scalar,
            "rich_noH_minus_B1": float(unit_losses["C_plus"]) - float(unit_losses["B1"]),
            "rich_H": rich_h,
            "interaction": rich_h - scalar,
        }
    if fold["old_status"] != "scored":
        status = "unsupported_target_unit"
    elif deltas is None:
        status = "undefined_rich_cell"
    else:
        status = "scored"
    return {
        "target_unit_id": fold["target_unit_id"],
        "animal": fold["animal"],
        "AN": fold["AN"],
        "neuron": fold["neuron"],
        "old_status": fold["old_status"],
        "selected_lambda": float(lam),
        "categories": list(fold["categories"]),
        "source_episode_count": len(source_rows),
        "source_rows": source_rows,
        "missing_source_features": missing_source,
        "fits": fit_rows,
        "reuse_checks": reuse_checks,
        "target_predictions": targets,
        "unit_losses": unit_losses,
        "deltas": deltas,
        "status": status,
        "pair_complete": deltas is not None,
    }


def run_card2(phase: str, overwrite: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = core.read_json(core.project_path(core.PROTOCOL_REL))
    pins = core.verify_protocol_pins(protocol)
    card1_path = core.HERE / "card1_results.json"
    card1_receipt_path = core.HERE / "card1_receipt.json"
    card1 = core.read_json(card1_path)
    card1_receipt = core.read_json(card1_receipt_path)
    card1_sha = core.sha256_file(card1_path)
    card1_receipt_sha = core.sha256_file(card1_receipt_path)
    if card1_receipt.get("output_sha256") != card1_sha:
        raise core.RoundError("card1 receipt does not bind the current card1 result")
    if card1.get("protocol_sha256") != core.sha256_file(core.project_path(core.PROTOCOL_REL)):
        raise core.RoundError("card1 result does not bind the current protocol")
    plan = core.read_json(core.project_path(core.PLAN_REL))
    ss_snapshot = core.read_json(core.project_path(core.SS_RESULTS_REL))
    pin_rows, labels_by_record = verify_signal_label_pins(plan)
    z_features, z_rows = extract_c_shape_features(plan, ss_snapshot["block_rows"], labels_by_record)
    episode_features = {str(row["episode_id"]): row for row in card1["episode_features"]}

    folds = card1["folds"]
    if phase == "smoke":
        folds = [fold for fold in folds if str(fold["animal"]) in SMOKE_TARGET_ANIMALS]
        if not folds:
            raise core.RoundError("card2 smoke selected no folds")
    fold_rows = [card2_fit_and_score_fold(fold, episode_features, z_features) for fold in folds]
    unit_rows: list[dict[str, Any]] = []
    for row in fold_rows:
        deltas = row["deltas"]
        unit_rows.append(
            {
                "target_unit_id": row["target_unit_id"],
                "animal": row["animal"],
                "AN": row["AN"],
                "neuron": row["neuron"],
                "old_status": row["old_status"],
                "status": row["status"],
                "pair_complete": row["pair_complete"],
                "losses": {cell: row["unit_losses"][cell] for cell in CARD2_CELLS},
                "scalar_H": None if deltas is None else deltas["scalar_H"],
                "rich_noH_minus_B1": None if deltas is None else deltas["rich_noH_minus_B1"],
                "rich_H": None if deltas is None else deltas["rich_H"],
                "interaction": None if deltas is None else deltas["interaction"],
            }
        )
    metrics = {
        name: core.summarize_values(core.unit_animal_summary(unit_rows, name))
        for name in ("scalar_H", "rich_noH_minus_B1", "rich_H", "interaction")
    }
    cell_defined = {cell: sum(row["losses"][cell] is not None for row in unit_rows) for cell in CARD2_CELLS}
    animal_rows: list[dict[str, Any]] = []
    for animal in sorted({str(row["animal"]) for row in unit_rows}, key=lambda value: int(value)):
        rows = [row for row in unit_rows if str(row["animal"]) == animal]
        entry: dict[str, Any] = {
            "animal": animal,
            "expected_units": len(rows),
            "old_scored_units": sum(row["old_status"] == "scored" for row in rows),
            "pair_complete_units": sum(row["pair_complete"] for row in rows),
        }
        for name in ("scalar_H", "rich_noH_minus_B1", "rich_H", "interaction"):
            entry[name] = core.unit_animal_summary(rows, name).get(animal)
        animal_rows.append(entry)
    strata_map: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for row in unit_rows:
        strata_map.setdefault((int(row["AN"]), str(row["neuron"])), []).append(row)
    stratum_rows: list[dict[str, Any]] = []
    for (anesthesia, neuron), rows in sorted(strata_map.items()):
        entry: dict[str, Any] = {
            "AN": anesthesia,
            "neuron": neuron,
            "expected_units": len(rows),
            "old_scored_units": sum(row["old_status"] == "scored" for row in rows),
            "pair_complete_units": sum(row["pair_complete"] for row in rows),
        }
        for name in ("scalar_H", "rich_noH_minus_B1", "rich_H", "interaction"):
            values = [float(row[name]) for row in rows if row[name] is not None]
            entry[name] = None if not values else float(sum(values) / len(values))
            entry[f"{name}_negative_units"] = sum(value < 0 for value in values)
        stratum_rows.append(entry)
    lambda_counts: dict[str, int] = {}
    for row in fold_rows:
        key = repr(row["selected_lambda"])
        lambda_counts[key] = lambda_counts.get(key, 0) + 1
    feature_status: dict[str, int] = {}
    for row in z_rows:
        feature_status[str(row["status"])] = feature_status.get(str(row["status"]), 0) + 1
    rms_diffs = [float(row["rms_abs_diff"]) for row in z_rows if row["rms_abs_diff"] is not None]
    source_ids = {str(source["episode_id"]) for row in fold_rows for source in row["source_rows"]}
    target_ids = {str(target["episode_id"]) for row in fold_rows for target in row["target_predictions"]}
    scored_target_ids = {
        str(target["episode_id"])
        for row in fold_rows
        if row["old_status"] == "scored"
        for target in row["target_predictions"]
    }
    missing_source_features = sorted(source_ids - set(z_features))
    missing_scored_target_features = sorted(scored_target_ids - set(z_features))
    missing_all_target_features = sorted(target_ids - set(z_features))
    fit_status: dict[str, int] = {}
    for row in fold_rows:
        for cell, fit in row["fits"].items():
            fit_status[f"{cell}:{fit['status']}"] = fit_status.get(f"{cell}:{fit['status']}", 0) + 1
    card2_feature_cache: dict[str, Any] = {
        "schema": "toyoshima_predictive_state_round_card2_feature_cache_v1",
        "card1_results_sha256": card1_sha,
        "pins": pin_rows,
        "counts": {
            "pins_matched": len(pin_rows),
            "supported_c_blocks": sum(1 for row in ss_snapshot["block_rows"] if row["block"] == "C" and row["status"] == "supported"),
            "feature_rows": len(z_rows),
            "status_counts": feature_status,
            "max_abs_cached_rms_difference": None if not rms_diffs else float(max(rms_diffs)),
        },
        "rows": z_rows,
    }
    feature_cache_sha = None
    if phase == "full":
        feature_cache_path = core.HERE / "card2_feature_cache.json"
        feature_cache_sha = write_create_only(feature_cache_path, card2_feature_cache, overwrite=overwrite)
    result = {
        "schema": "toyoshima_predictive_state_round_card2_results_v1",
        "phase": phase,
        "protocol_sha256": core.sha256_file(core.project_path(core.PROTOCOL_REL)),
        "pinned_inputs": pins,
        "card1_binding": {
            "card1_results": str(card1_path.relative_to(core.ROOT)),
            "card1_results_sha256": card1_sha,
            "card1_receipt_sha256": card1_receipt_sha,
            "card1_protocol_sha256": card1["protocol_sha256"],
        },
        "pins": {"count": len(pin_rows), "matched": sum(row["matched"] for row in pin_rows), "rows": pin_rows},
        "feature_cache": {
            "path": None if feature_cache_sha is None else "experiments/toyoshima_predictive_state_round/card2_feature_cache.json",
            "sha256": feature_cache_sha,
            "counts": card2_feature_cache["counts"],
        },
        "feature_coverage": {
            "source_episode_ids": len(source_ids),
            "target_episode_ids": len(target_ids),
            "scored_target_episode_ids": len(scored_target_ids),
            "missing_source_features": missing_source_features,
            "missing_scored_target_features": missing_scored_target_features,
            "missing_all_target_features_outside_scored_domain": missing_all_target_features,
            "score_episode_slots": sum(len(row["target_predictions"]) for row in fold_rows if row["old_status"] == "scored"),
        },
        "folds": fold_rows,
        "unit_rows": unit_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "summary": {
            "metrics": metrics,
            "lambda_counts": lambda_counts,
            "fit_status_counts": fit_status,
            "coverage": {
                "target_slots": len(unit_rows),
                "old_scored_units": sum(row["old_status"] == "scored" for row in unit_rows),
                "old_unsupported_units": sum(row["old_status"] == "unsupported_target_unit" for row in unit_rows),
                "executed_folds": len(fold_rows),
                "pair_complete_units": sum(row["pair_complete"] for row in unit_rows),
                "cell_defined_units": cell_defined,
                "status_counts": {status: sum(row["status"] == status for row in unit_rows) for status in sorted({row["status"] for row in unit_rows})},
            },
            "reuse": {
                "card1_cells": ["B1", "BH"],
                "card1_predictions_reused": sum(
                    1 for row in fold_rows for target in row["target_predictions"] for cell in ("B1", "BH") if target["predictions"][cell] is not None
                ),
                "new_fits": len(fold_rows) * len(CARD2_NEW_CELLS),
                "lambda_or_category_mismatches": sum(
                    1
                    for row in fold_rows
                    if not row["reuse_checks"]["lambda"] or not row["reuse_checks"]["categories"]
                ),
                "scale_mismatches": sum(
                    1
                    for row in fold_rows
                    for key in ("scale_psi_C_matches_B1", "scale_psi_H_matches_BH")
                    if not row["reuse_checks"][key]
                ),
                "card1_scalar_H_equals_reused": all(
                    row["scalar_H"] is None or abs(row["scalar_H"] - next(u for u in card1["unit_rows"] if u["target_unit_id"] == row["target_unit_id"])["new_delta_H"]) <= 1e-15
                    for row in unit_rows
                ),
            },
        },
        "interpretation_limits": [
            "same cohort, same processed-signal psi_F target, old 62-unit/207-episode scoring domain; exploratory, not independent replication",
            "B1/BH predictions, unit losses and lambda are copied from the immutable card1 artifact; only C_plus and C_plus_H are newly fitted",
            "no p-values, confidence intervals, equivalence tests, lambda retuning or feature/window search",
            "the two extra supported C blocks outside the old 62-unit domain are cached but never scored or used as source donors",
            "signed contributions are not effect magnitudes or incremental-loss attributions",
        ],
    }
    return result, {"pin_rows": pin_rows, "feature_rows": z_rows, "fit_status": fit_status}, card2_feature_cache


CARD3_H1_FIELDS = (
    "h1_T1",
    "h1_persistence",
    "h1_source_mean",
    "h1_T1_minus_persistence",
    "h1_T1_minus_source_mean",
)
CARD3_H2_FIELDS = (
    "h2_T2",
    "h2_rollout",
    "h2_persistence",
    "h2_source_mean",
    "h2_T2_minus_persistence",
    "h2_T2_minus_source_mean",
    "h2_rollout_minus_persistence",
    "h2_rollout_minus_source_mean",
    "h2_rollout_minus_T2",
)


def _state_bounds(record: Mapping[str, Any], j: int) -> list[list[int]]:
    start = 4 + 3 * int(j)
    return [
        [
            core.frozen_core.cycle_boundary(float(record["first_frame"]), float(record["half_period_frames"]), k),
            core.frozen_core.cycle_boundary(float(record["first_frame"]), float(record["half_period_frames"]), k + 1),
        ]
        for k in range(start, start + 3)
    ]


def build_card3_states(
    plan: Mapping[str, Any],
    block_rows: Sequence[Mapping[str, Any]],
    labels_by_record: Mapping[str, Sequence[str]],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    block_by_id = {str(row["block_id"]): row for row in block_rows}
    groups: dict[tuple[str, str, tuple[tuple[int, int], ...]], list[Mapping[str, Any]]] = {}
    for row in block_rows:
        key = (str(row["record_id"]), str(row["neuron"]), tuple((int(a), int(b)) for a, b in row["cycle_frame_bounds"]))
        groups.setdefault(key, []).append(row)
    states: dict[tuple[str, str], list[dict[str, Any]]] = {}
    state_rows: list[dict[str, Any]] = []
    duplicate_groups = 0
    duplicate_mismatches: list[dict[str, Any]] = []
    for record in plan["records"]:
        record_id = str(record["sample_id"])
        signal = np.load(core.project_path(str(record["signal"]["path"])), mmap_mode="r", allow_pickle=False)
        try:
            if str(signal.dtype) != "float32" or list(signal.shape) != list(record["signal"]["shape"]) or signal.shape[1] != int(record["frames"]):
                raise core.RoundError(f"signal header mismatch during card3 state extraction: record {record_id}")
            for neuron in LITERAL_NEURONS:
                spec = record["labels"]["literal_primary_rows"][neuron]
                if spec["status"] != "present":
                    continue
                series = signal[int(spec["line_1based"]) - 1]
                count = (int(record["N"]) - 7) // 3
                if count < 2:
                    raise core.RoundError(f"trace lacks three complete states: record {record_id} {neuron}")
                trace_states: list[dict[str, Any]] = []
                for j in range(count + 1):
                    if j == 0:
                        block_type, anchor = "H", 0
                    elif j == 1:
                        block_type, anchor = "C", 0
                    else:
                        block_type, anchor = "F", 3 * (j - 2)
                    block_id = f"record={record_id}|anchor={anchor}|neuron={neuron}|block={block_type}"
                    row = block_by_id.get(block_id)
                    if row is None:
                        raise core.RoundError(f"missing cached state block: {block_id}")
                    expected = _state_bounds(record, j)
                    observed = [[int(a), int(b)] for a, b in row["cycle_frame_bounds"]]
                    if observed != expected:
                        raise core.RoundError(f"state block bounds disagree with nominal geometry: {block_id}")
                    group = groups[(record_id, neuron, tuple((int(a), int(b)) for a, b in observed))]
                    if len(group) > 1:
                        duplicate_groups += 1
                        base = (row["status"], row.get("s2_exact"), row.get("psi"))
                        for other in group[1:]:
                            if (other["status"], other.get("s2_exact"), other.get("psi")) != base:
                                duplicate_mismatches.append({"block_id": block_id, "other_block_id": other["block_id"]})
                    status = str(row["status"])
                    psi = None
                    z_cos = z_sin = None
                    rms_abs_diff = None
                    reason = f"cached_block_{status}" if status != "supported" else None
                    if status == "supported":
                        psi = float(row["psi"])
                        shape = core.c_shape_state(series, observed, row["s2_exact"])
                        rms_abs_diff = shape["rms_abs_diff"]
                        if shape["status"] == "supported":
                            z_cos = float(shape["z_cos"])
                            z_sin = float(shape["z_sin"])
                        else:
                            reason = f"shape_{shape['status']}"
                    ready = psi is not None and z_cos is not None and z_sin is not None
                    state = {
                        "trace_id": f"record={record_id}|neuron={neuron}",
                        "record_id": record_id,
                        "animal": str(record["animal"]),
                        "AN": int(record["anesthesia"]),
                        "neuron": neuron,
                        "j": int(j),
                        "block_role": block_type,
                        "block_id": block_id,
                        "cycle_frame_bounds": observed,
                        "cached_s2_exact": row.get("s2_exact"),
                        "status": "ready" if ready else "unsupported",
                        "reason": None if ready else reason,
                        "psi": psi,
                        "z_cos": z_cos,
                        "z_sin": z_sin,
                        "raw": [psi, z_cos, z_sin] if ready else None,
                        "rms_abs_diff": rms_abs_diff,
                    }
                    trace_states.append(state)
                    state_rows.append(state)
                states[(record_id, neuron)] = trace_states
        finally:
            del signal
    if duplicate_mismatches:
        raise core.RoundError(f"duplicate cached state roles disagree: {duplicate_mismatches[:3]}")
    if len(state_rows) != 230:
        raise core.RoundError(f"expected 230 card3 states, found {len(state_rows)}")
    counts = {
        "present_traces": len(states),
        "states": len(state_rows),
        "ready_states": sum(row["status"] == "ready" for row in state_rows),
        "unsupported_states": sum(row["status"] != "ready" for row in state_rows),
        "state_count_distribution": {str(count): sum(1 for value in states.values() if len(value) == count) for count in sorted({len(value) for value in states.values()})},
        "duplicate_role_groups": duplicate_groups,
        "duplicate_role_mismatches": len(duplicate_mismatches),
        "max_rms_abs_diff": max((row["rms_abs_diff"] for row in state_rows if row["rms_abs_diff"] is not None), default=None),
    }
    return states, state_rows, counts


def build_card3_pairs(states: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> dict[tuple[str, str], dict[int, list[dict[str, Any]]]]:
    pairs: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = {}
    for trace, trace_states in states.items():
        pairs[trace] = {1: [], 2: []}
        for j in range(len(trace_states)):
            for horizon in (1, 2):
                if j + horizon >= len(trace_states):
                    continue
                source = trace_states[j]
                target = trace_states[j + horizon]
                if source["raw"] is None or target["raw"] is None:
                    continue
                pairs[trace][horizon].append(
                    {
                        "trace_id": f"record={source['record_id']}|neuron={source['neuron']}",
                        "record_id": source["record_id"],
                        "animal": source["animal"],
                        "AN": source["AN"],
                        "neuron": source["neuron"],
                        "horizon": horizon,
                        "j": int(j),
                        "input_index": int(j),
                        "target_index": int(j + horizon),
                        "input_raw": list(source["raw"]),
                        "target_raw": list(target["raw"]),
                    }
                )
    return pairs


def _normalize(raw: Sequence[float], mean: Sequence[float], scale: Sequence[float]) -> tuple[float, float, float]:
    return tuple((float(raw[i]) - float(mean[i])) / float(scale[i]) for i in range(3))


def _source_components(
    donor_records: Mapping[str, Sequence[str]],
    pairs_by_trace: Mapping[tuple[str, str], Mapping[int, Sequence[Mapping[str, Any]]]],
    states: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    neuron: str,
) -> dict[str, Any]:
    all_records: dict[tuple[str, str], tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]] = {}
    for donor, records in donor_records.items():
        for record_id in records:
            trace_pairs = pairs_by_trace[(str(record_id), neuron)]
            if trace_pairs[1] or trace_pairs[2]:
                all_records[(donor, str(record_id))] = (trace_pairs[1], trace_pairs[2])
    horizon_pairs: dict[int, list[tuple[Mapping[str, Any], float]]] = {1: [], 2: []}
    horizon_donors: dict[int, set[str]] = {1: set(), 2: set()}
    for horizon in (1, 2):
        for (donor, record_id), trace_pairs in all_records.items():
            if trace_pairs[horizon - 1]:
                horizon_donors[horizon].add(donor)
        donors = horizon_donors[horizon]
        if not donors:
            continue
        for donor in sorted(donors, key=lambda value: int(value)):
            records = [record_id for record_id in donor_records[donor] if (donor, str(record_id)) in all_records and all_records[(donor, str(record_id))][horizon - 1]]
            records.sort(key=lambda value: int(value))
            if not records:
                continue
            record_count = len(records)
            for record_id in records:
                plist = all_records[(donor, record_id)][horizon - 1]
                count = len(plist)
                weight = 1.0 / (len(donors) * record_count * count)
                horizon_pairs[horizon].extend((pair, weight) for pair in plist)
    for horizon in (1, 2):
        if horizon_pairs[horizon]:
            total = sum(weight for _, weight in horizon_pairs[horizon])
            if abs(total - 1.0) > 1e-12:
                raise core.RoundError(f"source transition weights do not sum to one: h={horizon} total={total}")
    donor_blocks: dict[str, dict[str, set[int]]] = {}
    for donor, records in donor_records.items():
        record_blocks: dict[str, set[int]] = {}
        for record_id in records:
            entry = all_records.get((donor, str(record_id)))
            if entry is None:
                continue
            blocks: set[int] = set()
            for horizon in (1, 2):
                for pair in entry[horizon - 1]:
                    blocks.add(int(pair["input_index"]))
                    blocks.add(int(pair["target_index"]))
            if blocks:
                record_blocks[str(record_id)] = blocks
        if record_blocks:
            donor_blocks[donor] = record_blocks
    norm_samples: list[list[float]] = []
    norm_weights: list[float] = []
    norm_ids: list[str] = []
    if donor_blocks:
        donor_count = len(donor_blocks)
        for donor, record_blocks in donor_blocks.items():
            record_count = len(record_blocks)
            for record_id, blocks in record_blocks.items():
                block_count = len(blocks)
                for j in sorted(blocks):
                    raw = states[(record_id, neuron)][j]["raw"]
                    if raw is None:
                        raise core.RoundError(f"normalization block lacks state: {record_id} j={j}")
                    norm_samples.append([float(v) for v in raw])
                    norm_weights.append(1.0 / (donor_count * record_count * block_count))
                    norm_ids.append(f"record={record_id}|neuron={neuron}|state={j}")
    if norm_weights and abs(sum(norm_weights) - 1.0) > 1e-12:
        raise core.RoundError(f"source normalization block weights do not sum to one: {sum(norm_weights)}")
    return {
        "horizon_pairs": horizon_pairs,
        "norm_samples": norm_samples,
        "norm_weights": norm_weights,
        "norm_block_ids": norm_ids,
        "horizon_donors": {str(h): sorted(values, key=lambda value: int(value)) for h, values in horizon_donors.items()},
    }


def _fit_horizon(
    pair_weights: Sequence[tuple[Mapping[str, Any], float]],
    norm: Mapping[str, Any],
    lam: float,
) -> dict[str, Any]:
    if not pair_weights:
        return {"status": "no_source_pairs", "lambda": float(lam), "n_rows": 0, "b": None, "A": None, "rank": None}
    x = [_normalize(pair["input_raw"], norm["mean"], norm["scale"]) for pair, _ in pair_weights]
    y = [_normalize(pair["target_raw"], norm["mean"], norm["scale"]) for pair, _ in pair_weights]
    weights = [weight for _, weight in pair_weights]
    return core.fit_affine_ridge(x, y, weights, lam)


def _component_mse(prediction: Sequence[float], target: Sequence[float]) -> float:
    return float(sum((float(prediction[i]) - float(target[i])) ** 2 for i in range(3)) / 3.0)


def _validation_pair_weights(
    records: Sequence[str],
    pairs_by_trace: Mapping[tuple[str, str], Mapping[int, Sequence[Mapping[str, Any]]]],
    neuron: str,
    horizon: int,
) -> list[tuple[Mapping[str, Any], float]]:
    contributing = [str(record_id) for record_id in records if pairs_by_trace[(str(record_id), neuron)][horizon]]
    if not contributing:
        return []
    record_count = len(contributing)
    output: list[tuple[Mapping[str, Any], float]] = []
    for record_id in sorted(contributing, key=lambda value: int(value)):
        plist = pairs_by_trace[(record_id, neuron)][horizon]
        weight = 1.0 / (record_count * len(plist))
        output.extend((pair, weight) for pair in plist)
    return output


def _cv_horizon(
    horizon: int,
    donor_records: Mapping[str, Sequence[str]],
    pairs_by_trace: Mapping[tuple[str, str], Mapping[int, Sequence[Mapping[str, Any]]]],
    states: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    neuron: str,
) -> dict[str, Any]:
    active = sorted(
        [
            donor
            for donor, records in donor_records.items()
            if any(pairs_by_trace[(str(record_id), neuron)][horizon] for record_id in records)
        ],
        key=lambda value: int(value),
    )
    if len(active) < 2:
        return {"status": "tuning_unsupported", "reason": "fewer_than_two_validation_animals", "active_animals": active, "animal_losses": {}, "mean_loss": {}, "selected_lambda": None}
    animal_losses: dict[str, dict[str, float | None]] = {donor: {} for donor in active}
    failures: list[dict[str, Any]] = []
    for validation in active:
        training = {donor: list(records) for donor, records in donor_records.items() if donor != validation}
        components = _source_components(training, pairs_by_trace, states, neuron)
        moments = core.weighted_state_moments(components["norm_samples"], components["norm_weights"])
        validation_pairs = _validation_pair_weights(donor_records[validation], pairs_by_trace, neuron, horizon)
        for lam in core.LAMBDA_GRID:
            key = repr(lam)
            if moments["status"] != "ok" or not components["horizon_pairs"][horizon]:
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": lam, "reason": moments["status"] if moments["status"] != "ok" else "no_training_pairs"})
                continue
            fit = _fit_horizon(components["horizon_pairs"][horizon], moments, lam)
            if fit["status"] != "ok" or not validation_pairs:
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": lam, "reason": fit["status"] if fit["status"] != "ok" else "no_validation_pairs"})
                continue
            total = 0.0
            defined = True
            for pair, weight in validation_pairs:
                prediction = core.affine_predict(fit, _normalize(pair["input_raw"], moments["mean"], moments["scale"]))
                if prediction is None:
                    defined = False
                    break
                total += float(weight) * _component_mse(prediction, _normalize(pair["target_raw"], moments["mean"], moments["scale"]))
            animal_losses[validation][key] = float(total) if defined else None
            if not defined:
                failures.append({"animal": validation, "lambda": lam, "reason": "nonfinite_prediction"})
    mean_loss: dict[str, float | None] = {}
    for lam in core.LAMBDA_GRID:
        key = repr(lam)
        values = [animal_losses[donor][key] for donor in active]
        mean_loss[key] = None if any(value is None for value in values) else float(sum(values) / len(values))
    selected, best = core.choose_lambda(mean_loss)
    if selected is None:
        return {"status": "tuning_unsupported", "reason": "common_inner_comparison_impossible", "active_animals": active, "animal_losses": animal_losses, "mean_loss": mean_loss, "selected_lambda": None, "failures": failures[:20]}
    return {"status": "selected", "active_animals": active, "animal_losses": animal_losses, "mean_loss": mean_loss, "selected_lambda": float(selected), "selected_cv_loss": float(best), "failures": failures[:20]}


def _source_target_mean(pair_weights: Sequence[tuple[Mapping[str, Any], float]], norm: Mapping[str, Any]) -> tuple[float, float, float] | None:
    if not pair_weights:
        return None
    total = 0.0
    values = [0.0, 0.0, 0.0]
    for pair, weight in pair_weights:
        target = _normalize(pair["target_raw"], norm["mean"], norm["scale"])
        total += float(weight)
        for i in range(3):
            values[i] += float(weight) * float(target[i])
    if total <= 0:
        return None
    return tuple(value / total for value in values)


def _aggregate_pair_field(pair_rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    by_record: dict[str, list[float]] = {}
    for row in pair_rows:
        value = row["losses"].get(field)
        if value is None:
            continue
        by_record.setdefault(str(row["record_id"]), []).append(float(value))
    if not by_record:
        return {"status": "undefined", "loss": None, "records": 0, "pairs": 0}
    record_means = [sum(values) / len(values) for values in by_record.values()]
    return {
        "status": "complete",
        "loss": float(sum(record_means) / len(record_means)),
        "records": len(record_means),
        "pairs": sum(len(values) for values in by_record.values()),
    }


def card3_fit_and_score_unit(
    unit: Mapping[str, Any],
    states: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    pairs_by_trace: Mapping[tuple[str, str], Mapping[int, Sequence[Mapping[str, Any]]]],
    present_traces: set[tuple[str, str]],
    cohort_records: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    animal = str(unit["animal"])
    anesthesia = int(unit["AN"])
    neuron = str(unit["neuron"])
    expected_records = [str(value) for value in unit["expected_record_ids"]]
    target_records = [record_id for record_id in expected_records if (record_id, neuron) in present_traces]
    target_pairs = {1: [], 2: []}
    for record_id in target_records:
        for horizon in (1, 2):
            target_pairs[horizon].extend(pairs_by_trace[(record_id, neuron)][horizon])
    donor_records: dict[str, list[str]] = {}
    for key, records in cohort_records.items():
        donor, an = key.split("|")
        if int(an) != anesthesia or donor == animal:
            continue
        available = [str(record_id) for record_id in records if (str(record_id), neuron) in present_traces]
        if available:
            donor_records[donor] = available
    base = {
        "target_unit_id": unit["target_unit_id"],
        "animal": animal,
        "AN": anesthesia,
        "neuron": neuron,
        "expected_record_ids": expected_records,
        "present_record_ids": target_records,
        "source_donors": sorted(donor_records, key=lambda value: int(value)),
        "target_pair_counts": {"h1": len(target_pairs[1]), "h2": len(target_pairs[2])},
    }
    if not target_records:
        return base | {"status": "unsupported_no_present_record", "h1_status": "unsupported_no_present_record", "h2_status": "unsupported_no_present_record", "source": None, "target_pairs": [], "fields": {}, "h1_unit": {}, "h2_unit": {}}
    if not donor_records:
        return base | {"status": "unsupported_no_source_donor", "h1_status": "unsupported_no_source_donor", "h2_status": "unsupported_no_source_donor", "source": None, "target_pairs": [], "fields": {}, "h1_unit": {}, "h2_unit": {}}
    components = _source_components(donor_records, pairs_by_trace, states, neuron)
    moments = core.weighted_state_moments(components["norm_samples"], components["norm_weights"])
    if moments["status"] != "ok":
        return base | {"status": "unsupported_zero_scale", "h1_status": "unsupported_zero_scale", "h2_status": "unsupported_zero_scale", "source": {"moments": moments, "h_pair_counts": {str(h): len(components["horizon_pairs"][h]) for h in (1, 2)}}, "target_pairs": [], "fields": {}, "h1_unit": {}, "h2_unit": {}}
    cv1 = _cv_horizon(1, donor_records, pairs_by_trace, states, neuron)
    cv2 = _cv_horizon(2, donor_records, pairs_by_trace, states, neuron)
    fit1 = _fit_horizon(components["horizon_pairs"][1], moments, cv1["selected_lambda"]) if cv1["status"] == "selected" else {"status": "tuning_unsupported", "lambda": None, "n_rows": len(components["horizon_pairs"][1]), "b": None, "A": None, "rank": None}
    fit2 = _fit_horizon(components["horizon_pairs"][2], moments, cv2["selected_lambda"]) if cv2["status"] == "selected" else {"status": "tuning_unsupported", "lambda": None, "n_rows": len(components["horizon_pairs"][2]), "b": None, "A": None, "rank": None}
    mean1 = _source_target_mean(components["horizon_pairs"][1], moments)
    mean2 = _source_target_mean(components["horizon_pairs"][2], moments)
    source = {
        "moments": moments,
        "donor_records": {donor: sorted(records, key=lambda value: int(value)) for donor, records in donor_records.items()},
        "horizon_pair_counts": {str(h): len(components["horizon_pairs"][h]) for h in (1, 2)},
        "horizon_donors": components["horizon_donors"],
        "norm_block_count": len(components["norm_block_ids"]),
        "norm_block_ids": components["norm_block_ids"],
        "norm_weights": components["norm_weights"],
        "source_pairs": {
            str(h): [{"pair": pair, "weight": float(weight)} for pair, weight in components["horizon_pairs"][h]]
            for h in (1, 2)
        },
        "cv": {"h1": cv1, "h2": cv2},
        "fits": {"h1_T1": fit1, "h2_T2": fit2},
        "source_target_mean": {"h1": mean1, "h2": mean2},
    }
    pair_rows: list[dict[str, Any]] = []
    for horizon in (1, 2):
        for pair in target_pairs[horizon]:
            input_z = _normalize(pair["input_raw"], moments["mean"], moments["scale"])
            target_z = _normalize(pair["target_raw"], moments["mean"], moments["scale"])
            losses: dict[str, float | None] = {}
            predictions: dict[str, Any] = {}
            if horizon == 1:
                prediction_t1 = core.affine_predict(fit1, input_z)
                predictions["T1"] = prediction_t1
                losses["T1"] = None if prediction_t1 is None else _component_mse(prediction_t1, target_z)
                losses["persistence"] = _component_mse(input_z, target_z)
                predictions["source_mean"] = mean1
                losses["source_mean"] = None if mean1 is None else _component_mse(mean1, target_z)
                if losses["T1"] is not None and losses["persistence"] is not None:
                    losses["T1_minus_persistence"] = losses["T1"] - losses["persistence"]
                if losses["T1"] is not None and losses["source_mean"] is not None:
                    losses["T1_minus_source_mean"] = losses["T1"] - losses["source_mean"]
            else:
                prediction_t2 = core.affine_predict(fit2, input_z)
                prediction_rollout = core.affine_rollout(fit1, input_z)
                predictions["T2"] = prediction_t2
                predictions["T1_squared"] = prediction_rollout
                losses["T2"] = None if prediction_t2 is None else _component_mse(prediction_t2, target_z)
                losses["rollout"] = None if prediction_rollout is None else _component_mse(prediction_rollout, target_z)
                losses["persistence"] = _component_mse(input_z, target_z)
                predictions["source_mean"] = mean2
                losses["source_mean"] = None if mean2 is None else _component_mse(mean2, target_z)
                for name, reference in (("T2", "persistence"), ("T2", "source_mean"), ("rollout", "persistence"), ("rollout", "source_mean"), ("rollout", "T2")):
                    if losses.get(name) is not None and losses.get(reference) is not None:
                        losses[f"{name}_minus_{reference}"] = losses[name] - losses[reference]
            pair_rows.append(
                {
                    "record_id": pair["record_id"],
                    "horizon": horizon,
                    "j": pair["j"],
                    "input_state": f"record={pair['record_id']}|neuron={neuron}|state={pair['input_index']}",
                    "target_state": f"record={pair['record_id']}|neuron={neuron}|state={pair['target_index']}",
                    "input_z": list(input_z),
                    "target_z": list(target_z),
                    "predictions": predictions,
                    "losses": losses,
                }
            )
    h1_rows = [row for row in pair_rows if row["horizon"] == 1]
    h2_rows = [row for row in pair_rows if row["horizon"] == 2]
    h1_fields = {
        "T1": _aggregate_pair_field(h1_rows, "T1"),
        "persistence": _aggregate_pair_field(h1_rows, "persistence"),
        "source_mean": _aggregate_pair_field(h1_rows, "source_mean"),
        "T1_minus_persistence": _aggregate_pair_field(h1_rows, "T1_minus_persistence"),
        "T1_minus_source_mean": _aggregate_pair_field(h1_rows, "T1_minus_source_mean"),
    }
    h2_fields = {
        "T2": _aggregate_pair_field(h2_rows, "T2"),
        "rollout": _aggregate_pair_field(h2_rows, "rollout"),
        "persistence": _aggregate_pair_field(h2_rows, "persistence"),
        "source_mean": _aggregate_pair_field(h2_rows, "source_mean"),
        "T2_minus_persistence": _aggregate_pair_field(h2_rows, "T2_minus_persistence"),
        "T2_minus_source_mean": _aggregate_pair_field(h2_rows, "T2_minus_source_mean"),
        "rollout_minus_persistence": _aggregate_pair_field(h2_rows, "rollout_minus_persistence"),
        "rollout_minus_source_mean": _aggregate_pair_field(h2_rows, "rollout_minus_source_mean"),
        "rollout_minus_T2": _aggregate_pair_field(h2_rows, "rollout_minus_T2"),
    }
    h1_unit = {f"h1_{name}": value["loss"] for name, value in h1_fields.items()}
    h2_unit = {f"h2_{name}": value["loss"] for name, value in h2_fields.items()}
    h1_status = "scored" if any(value is not None for value in h1_unit.values()) else "unsupported_no_h1_pairs"
    h2_status = "scored" if any(value is not None for value in h2_unit.values()) else "unsupported_no_h2_pairs"
    status = "scored" if h1_status == "scored" or h2_status == "scored" else "unsupported_no_eligible_pairs"
    return base | {
        "status": status,
        "h1_status": h1_status,
        "h2_status": h2_status,
        "source": source,
        "target_pairs": pair_rows,
        "fields": {"h1": h1_fields, "h2": h2_fields},
        "h1_unit": h1_unit,
        "h2_unit": h2_unit,
    }


def run_card3(phase: str, overwrite: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = core.read_json(core.project_path(core.PROTOCOL_REL))
    pins = core.verify_protocol_pins(protocol)
    card1_path = core.HERE / "card1_results.json"
    card1 = core.read_json(card1_path)
    card1_sha = core.sha256_file(card1_path)
    card1_receipt_sha = core.sha256_file(core.HERE / "card1_receipt.json")
    if card1.get("protocol_sha256") != core.sha256_file(core.project_path(core.PROTOCOL_REL)):
        raise core.RoundError("card1 result does not bind the current protocol")
    plan = core.read_json(core.project_path(core.PLAN_REL))
    ss_snapshot = core.read_json(core.project_path(core.SS_RESULTS_REL))
    pin_rows, labels_by_record = verify_signal_label_pins(plan)
    states, state_rows, state_counts = build_card3_states(plan, ss_snapshot["block_rows"], labels_by_record)
    pairs_by_trace = build_card3_pairs(states)
    present_traces = set(states)
    cohort_records = {str(key): [str(value) for value in records] for key, records in plan["cohort"]["expected_record_repeats_by_animal_an"].items()}
    units = card1["unit_rows"]
    if phase == "smoke":
        units = [unit for unit in units if str(unit["animal"]) in SMOKE_TARGET_ANIMALS]
        if not units:
            raise core.RoundError("card3 smoke selected no units")
    fold_rows = [card3_fit_and_score_unit(unit, states, pairs_by_trace, present_traces, cohort_records) for unit in units]
    unit_rows: list[dict[str, Any]] = []
    for row in fold_rows:
        unit_rows.append(
            {
                "target_unit_id": row["target_unit_id"],
                "animal": row["animal"],
                "AN": row["AN"],
                "neuron": row["neuron"],
                "status": row["status"],
                "h1_status": row["h1_status"],
                "h2_status": row["h2_status"],
                "present_record_ids": row["present_record_ids"],
                "source_donors": row["source_donors"],
                **row["h1_unit"],
                **row["h2_unit"],
            }
        )
    metrics = {field: core.summarize_values(core.unit_animal_summary(unit_rows, field)) for field in CARD3_H1_FIELDS + CARD3_H2_FIELDS}
    animal_rows: list[dict[str, Any]] = []
    for animal in sorted({str(row["animal"]) for row in unit_rows}, key=lambda value: int(value)):
        rows = [row for row in unit_rows if str(row["animal"]) == animal]
        entry: dict[str, Any] = {
            "animal": animal,
            "unit_slots": len(rows),
            "h1_scored_units": sum(row["h1_status"] == "scored" for row in rows),
            "h2_scored_units": sum(row["h2_status"] == "scored" for row in rows),
        }
        for field in CARD3_H1_FIELDS + CARD3_H2_FIELDS:
            entry[field] = core.unit_animal_summary(rows, field).get(animal)
        animal_rows.append(entry)
    strata_map: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for row in unit_rows:
        strata_map.setdefault((int(row["AN"]), str(row["neuron"])), []).append(row)
    stratum_rows: list[dict[str, Any]] = []
    for (anesthesia, neuron), rows in sorted(strata_map.items()):
        entry = {"AN": anesthesia, "neuron": neuron, "unit_slots": len(rows)}
        for field in CARD3_H1_FIELDS + CARD3_H2_FIELDS:
            values = [float(row[field]) for row in rows if row.get(field) is not None]
            entry[field] = None if not values else float(sum(values) / len(values))
            entry[f"{field}_units"] = len(values)
        stratum_rows.append(entry)
    lambda_counts = {"h1": {}, "h2": {}}
    fit_status: dict[str, int] = {}
    source_pair_total = {"h1": 0, "h2": 0}
    target_pair_total = {"h1": 0, "h2": 0}
    for row in fold_rows:
        target_pair_total["h1"] += row["target_pair_counts"]["h1"]
        target_pair_total["h2"] += row["target_pair_counts"]["h2"]
        if row["source"] is not None:
            for h in (1, 2):
                key = repr(row["source"]["cv"][f"h{h}"]["selected_lambda"])
                lambda_counts[f"h{h}"][key] = lambda_counts[f"h{h}"].get(key, 0) + 1
                source_pair_total[f"h{h}"] += row["source"]["horizon_pair_counts"][str(h)]
            for name, fit in row["source"]["fits"].items():
                fit_status[f"{name}:{fit['status']}"] = fit_status.get(f"{name}:{fit['status']}", 0) + 1
    unit_status_counts: dict[str, int] = {}
    for row in unit_rows:
        unit_status_counts[str(row["status"])] = unit_status_counts.get(str(row["status"]), 0) + 1
    transition_deviations: list[float] = []
    normalization_deviations: list[float] = []
    for row in fold_rows:
        if row["source"] is None:
            continue
        for h in (1, 2):
            weights = [item["weight"] for item in row["source"]["source_pairs"][str(h)]]
            if weights:
                transition_deviations.append(abs(sum(weights) - 1.0))
        if row["source"]["norm_weights"]:
            normalization_deviations.append(abs(sum(row["source"]["norm_weights"]) - 1.0))
    state_cache = {
        "schema": "toyoshima_predictive_state_round_card3_state_cache_v1",
        "pins": pin_rows,
        "counts": state_counts,
        "states": state_rows,
    }
    cache_sha = None
    if phase == "full":
        cache_path = core.HERE / "card3_state_cache.json"
        cache_sha = write_create_only(cache_path, state_cache, overwrite=overwrite)
    result = {
        "schema": "toyoshima_predictive_state_round_card3_results_v1",
        "phase": phase,
        "protocol_sha256": core.sha256_file(core.project_path(core.PROTOCOL_REL)),
        "pinned_inputs": pins,
        "card1_binding": {"card1_results_sha256": card1_sha, "card1_receipt_sha256": card1_receipt_sha},
        "pins": {"count": len(pin_rows), "matched": sum(row["matched"] for row in pin_rows), "rows": pin_rows},
        "state_cache": {"path": None if cache_sha is None else "experiments/toyoshima_predictive_state_round/card3_state_cache.json", "sha256": cache_sha, "counts": state_counts},
        "coverage": {
            "record_slots": 80,
            "present_traces": len(present_traces),
            "missing_label_traces": 15,
            "unit_slots": len(unit_rows),
            "units_with_present_record": sum(bool(row["present_record_ids"]) for row in unit_rows),
            "animals": len({str(row["animal"]) for row in unit_rows}),
            "target_pair_total": target_pair_total,
            "source_pair_total": source_pair_total,
            "unit_status_counts": unit_status_counts,
            "h1_scored_units": sum(row["h1_status"] == "scored" for row in unit_rows),
            "h2_scored_units": sum(row["h2_status"] == "scored" for row in unit_rows),
            "h1_T1_units": sum(row.get("h1_T1") is not None for row in unit_rows),
            "h1_persistence_units": sum(row.get("h1_persistence") is not None for row in unit_rows),
            "h1_source_mean_units": sum(row.get("h1_source_mean") is not None for row in unit_rows),
            "h2_T2_units": sum(row.get("h2_T2") is not None for row in unit_rows),
            "h2_rollout_units": sum(row.get("h2_rollout") is not None for row in unit_rows),
            "h2_persistence_units": sum(row.get("h2_persistence") is not None for row in unit_rows),
            "h2_source_mean_units": sum(row.get("h2_source_mean") is not None for row in unit_rows),
            "h2_rollout_minus_T2_units": sum(row.get("h2_rollout_minus_T2") is not None for row in unit_rows),
        },
        "folds": fold_rows,
        "unit_rows": unit_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "summary": {
            "metrics": metrics,
            "lambda_counts": lambda_counts,
            "fit_status_counts": fit_status,
            "source_weight_checks": {
                "max_abs_transition_weight_sum_deviation": max(transition_deviations, default=None),
                "max_abs_normalization_weight_sum_deviation": max(normalization_deviations, default=None),
            },
            "coverage": {
                "record_slots": 80,
                "present_traces": len(present_traces),
                "missing_label_traces": 15,
                "unit_slots": len(unit_rows),
                "units_with_present_record": sum(bool(row["present_record_ids"]) for row in unit_rows),
                "animals": len({str(row["animal"]) for row in unit_rows}),
                "target_pair_counts": target_pair_total,
                "source_pair_counts": source_pair_total,
            },
        },
        "interpretation_limits": [
            "same processed-observation cohort; new non-overlap local-invariant state task; not comparable to old psi_F MSE and not an independent replication",
            "h1 and h2 are judged separately against their own persistence and source-target-mean baselines",
            "affine mean-map non-composition refutes only this fixed affine family's multi-step prediction, not general Markovity",
            "no target calibration, time-block split, new input timing, measured u, online forecast or causal control-law claim",
            "all 80 record slots / 76 unit slots / 17 animal slots are retained with explicit coverage; no all-animal PASS gate",
        ],
    }
    return result, {"pin_rows": pin_rows, "state_rows": state_rows, "state_counts": state_counts}, state_cache


def runtime_info() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE")},
    }


def write_create_only(path: Path, value: Mapping[str, Any], overwrite: bool = False) -> str:
    if path.exists() and not overwrite:
        raise core.RoundError(f"refusing to overwrite existing output: {path} (use --overwrite deliberately)")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_safe(value), ensure_ascii=False, indent=1, sort_keys=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.write("\n")
    return core.sha256_file(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Toyoshima predictive-state round CLI")
    parser.add_argument("card", choices=("card1", "card2", "card3"))
    parser.add_argument("--phase", choices=("smoke", "full"), default="full")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    if args.card == "card2":
        try:
            result, meta, _ = run_card2(args.phase, overwrite=args.overwrite)
            output_name = "card2_smoke_results.json" if args.phase == "smoke" else "card2_results.json"
            output_path = core.HERE / output_name
            result_sha = write_create_only(output_path, result, overwrite=args.overwrite)
            finished = datetime.now(timezone.utc).isoformat()
            receipt = {
                "schema": "toyoshima_predictive_state_round_card2_receipt_v1",
                "card": "card2",
                "phase": args.phase,
                "argv": list(sys.argv if argv is None else argv),
                "status": "success",
                "exit_status": 0,
                "started_utc": started,
                "finished_utc": finished,
                "output": str(output_path.relative_to(core.ROOT)),
                "output_sha256": result_sha,
                "protocol_sha256": result["protocol_sha256"],
                "pinned_inputs": result["pinned_inputs"],
                "card1_binding": result["card1_binding"],
                "runtime": runtime_info(),
                "pins_matched": result["pins"]["matched"],
                "feature_cache": result["feature_cache"],
                "feature_coverage": result["feature_coverage"],
                "executed_folds": result["summary"]["coverage"]["executed_folds"],
                "coverage": result["summary"]["coverage"],
                "lambda_counts": result["summary"]["lambda_counts"],
                "fit_status_counts": result["summary"]["fit_status_counts"],
                "metrics": result["summary"]["metrics"],
                "reuse": result["summary"]["reuse"],
                "note": "smoke phase exercises the real feature+fit path on a subset and is not a scientific result" if args.phase == "smoke" else "full card2 execution",
            }
            receipt_name = "card2_smoke_receipt.json" if args.phase == "smoke" else "card2_receipt.json"
            write_create_only(core.HERE / receipt_name, receipt, overwrite=args.overwrite)
            print(json.dumps({"status": "success", "output": str(output_path), "sha256": result_sha, "coverage": result["summary"]["coverage"], "feature_coverage": result["feature_coverage"], "metrics": result["summary"]["metrics"]}, ensure_ascii=False, indent=1))
            return 0
        except Exception as error:  # preserve the real failure in the terminal
            traceback.print_exc()
            print(f"card2 {args.phase} FAILED: {error}", file=sys.stderr)
            return 1
    if args.card == "card3":
        try:
            result, meta, _ = run_card3(args.phase, overwrite=args.overwrite)
            output_name = "card3_smoke_results.json" if args.phase == "smoke" else "card3_results.json"
            output_path = core.HERE / output_name
            result_sha = write_create_only(output_path, result, overwrite=args.overwrite)
            finished = datetime.now(timezone.utc).isoformat()
            receipt = {
                "schema": "toyoshima_predictive_state_round_card3_receipt_v1",
                "card": "card3",
                "phase": args.phase,
                "argv": list(sys.argv if argv is None else argv),
                "status": "success",
                "exit_status": 0,
                "started_utc": started,
                "finished_utc": finished,
                "output": str(output_path.relative_to(core.ROOT)),
                "output_sha256": result_sha,
                "protocol_sha256": result["protocol_sha256"],
                "pinned_inputs": result["pinned_inputs"],
                "card1_binding": result["card1_binding"],
                "runtime": runtime_info(),
                "pins_matched": result["pins"]["matched"],
                "state_cache": result["state_cache"],
                "coverage": result["coverage"],
                "lambda_counts": result["summary"]["lambda_counts"],
                "fit_status_counts": result["summary"]["fit_status_counts"],
                "metrics": result["summary"]["metrics"],
                "note": "smoke phase exercises real state extraction, normalization, inner CV and two-step prediction on a subset; not a scientific result" if args.phase == "smoke" else "full card3 execution",
            }
            receipt_name = "card3_smoke_receipt.json" if args.phase == "smoke" else "card3_receipt.json"
            write_create_only(core.HERE / receipt_name, receipt, overwrite=args.overwrite)
            print(json.dumps({"status": "success", "output": str(output_path), "sha256": result_sha, "coverage": result["coverage"], "lambda_counts": result["summary"]["lambda_counts"], "metrics": result["summary"]["metrics"]}, ensure_ascii=False, indent=1))
            return 0
        except Exception as error:  # preserve the real failure in the terminal
            traceback.print_exc()
            print(f"card3 {args.phase} FAILED: {error}", file=sys.stderr)
            return 1
    try:
        result, meta = run_card1(args.phase)
        output_name = "card1_smoke_results.json" if args.phase == "smoke" else "card1_results.json"
        output_path = core.HERE / output_name
        result_sha = write_create_only(output_path, result, overwrite=args.overwrite)
        finished = datetime.now(timezone.utc).isoformat()
        receipt = {
            "schema": "toyoshima_predictive_state_round_card1_receipt_v1",
            "card": "card1",
            "phase": args.phase,
            "argv": list(sys.argv if argv is None else argv),
            "status": "success",
            "exit_status": 0,
            "started_utc": started,
            "finished_utc": finished,
            "output": str(output_path.relative_to(core.ROOT)),
            "output_sha256": result_sha,
            "protocol_sha256": result["protocol_sha256"],
            "pinned_inputs": result["pinned_inputs"],
            "runtime": meta["runtime"],
            "preflight_check_count": meta["checks"]["check_count"],
            "executed_folds": meta["fold_rows"],
            "coverage": result["summary"]["coverage"],
            "lambda_counts": result["summary"]["lambda_counts"],
            "metrics": result["summary"]["metrics"],
            "note": "smoke phase is a wiring/serialization proof on a subset and is not a scientific result" if args.phase == "smoke" else "full card1 execution",
        }
        receipt_name = "card1_smoke_receipt.json" if args.phase == "smoke" else "card1_receipt.json"
        write_create_only(core.HERE / receipt_name, receipt, overwrite=args.overwrite)
        print(json.dumps({"status": "success", "output": str(output_path), "sha256": result_sha, "coverage": result["summary"]["coverage"], "lambda_counts": result["summary"]["lambda_counts"], "metrics": result["summary"]["metrics"]}, ensure_ascii=False, indent=1))
        return 0
    except Exception as error:  # preserve the real failure in the terminal
        traceback.print_exc()
        print(f"card1 {args.phase} FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

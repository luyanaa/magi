"""Independent replay check for card1_results.json.

Rebuilds every ridge fit from the stored source rows and feature values with a
QR solve of the augmented weighted design, then rechecks lambda selection,
target predictions/losses, unit losses and the animal hierarchy.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "experiments/toyoshima_predictive_state_round/card1_results.json"
OUTPUT = ROOT / "experiments/toyoshima_predictive_state_round/audit/card1_replay_check.json"

CONTINUOUS = {
    "B1": ("psi_C",),
    "BH": ("psi_C", "psi_H"),
    "BQ": ("psi_C", "psi_C_sq"),
}


def value(feature: dict, name: str) -> float:
    return float(feature["psi_C"]) ** 2 if name == "psi_C_sq" else float(feature[name])


def main() -> int:
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    episodes = {row["episode_id"]: row for row in data["episode_features"]}
    grid = data["lambda_grid"]
    max_beta = max_prediction = max_loss = 0.0
    selection_mismatches = []
    fit_lambda_mismatches = []
    boundary = 0
    solves = 0
    for fold in data["folds"]:
        lam = fold["cv"]["selected_lambda"]
        if any(abs(float(fit["lambda"]) - float(lam)) > 0 for fit in fold["outer_fit"].values()):
            fit_lambda_mismatches.append(fold["target_unit_id"])
        means = fold["cv"]["mean_loss"]
        best = min(means.values())
        selected = max(float(key) for key in means if means[key] == best)
        if abs(selected - lam) > 0:
            selection_mismatches.append([fold["target_unit_id"], lam, selected])
        if lam in (grid[0], grid[-1]):
            boundary += 1
        source_ids = [row["episode_id"] for row in fold["source_rows"]]
        categories = fold["categories"]
        x = np.array([[1.0 if episodes[eid]["sign_C"] == category else 0.0 for category in categories] for eid in source_ids])
        y = np.array([float(episodes[eid]["psi_F"]) for eid in source_ids])
        w = np.array([float(Fraction(row["weight_exact"])) for row in fold["source_rows"]])
        for model, continuous in CONTINUOUS.items():
            z = np.array([[value(episodes[eid], name) for name in continuous] for eid in source_ids])
            design_raw = np.hstack([x, z])
            n_category = len(categories)
            norms = np.sqrt(np.sum(w[:, None] * design_raw * design_raw, axis=0))
            scale = np.ones(design_raw.shape[1])
            for index in range(n_category, design_raw.shape[1]):
                if norms[index] > 0:
                    scale[index] = norms[index]
            scaled = design_raw / scale
            keep = [index for index in range(design_raw.shape[1]) if not (index >= n_category and norms[index] == 0)]
            penalized = np.array([index >= n_category for index in keep])
            augmented = np.vstack(
                [
                    scaled[:, keep] * np.sqrt(w)[:, None],
                    np.sqrt(float(lam)) * np.eye(len(keep))[penalized],
                ]
            )
            response = np.concatenate([y * np.sqrt(w), np.zeros(int(penalized.sum()))])
            q, r = np.linalg.qr(augmented, mode="reduced")
            solution = np.linalg.solve(r, q.T @ response)
            beta = np.zeros(design_raw.shape[1])
            beta[keep] = solution
            stored = np.array(fold["outer_fit"][model]["beta_scaled"])
            max_beta = max(max_beta, float(np.max(np.abs(beta - stored))))
            for target in fold["target_predictions"]:
                if target["predictions"][model] is None:
                    continue
                row = np.array(
                    [1.0 if target["sign_C"] == category else 0.0 for category in categories]
                    + [value(target, name) for name in continuous]
                )
                prediction = float((row / scale) @ beta)
                max_prediction = max(max_prediction, abs(prediction - target["predictions"][model]))
                max_loss = max(max_loss, abs((target["psi_F"] - prediction) ** 2 - target["losses"][model]))
            solves += 1
    max_unit = 0.0
    for unit in data["unit_rows"]:
        if not unit["executed"] or unit["status"] != "scored":
            continue
        fold = next(row for row in data["folds"] if row["target_unit_id"] == unit["target_unit_id"])
        for model in CONTINUOUS:
            total = sum(float(Fraction(target["weight_exact"])) * target["losses"][model] for target in fold["target_predictions"])
            max_unit = max(max_unit, abs(total - unit["new_losses"][model]))
    weight_mismatch = [
        fold["target_unit_id"]
        for fold in data["folds"]
        if sum(Fraction(target["weight_exact"]) for target in fold["target_predictions"]) != 1
    ]
    summary = {
        "schema": "toyoshima_predictive_state_round_card1_replay_check_v1",
        "folds": len(data["folds"]),
        "model_solves": solves,
        "max_abs_beta_scaled_difference": max_beta,
        "max_abs_prediction_difference": max_prediction,
        "max_abs_episode_loss_difference": max_loss,
        "max_abs_unit_loss_difference": max_unit,
        "lambda_selection_mismatches": selection_mismatches,
        "fit_lambda_mismatches": fit_lambda_mismatches,
        "boundary_folds": boundary,
        "target_weight_sum_mismatches": weight_mismatch,
        "tolerance": 1e-9,
    }
    summary["status"] = (
        "passed"
        if not selection_mismatches
        and not fit_lambda_mismatches
        and not weight_mismatch
        and max(max_beta, max_prediction, max_loss, max_unit) <= 1e-9
        else "failed"
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

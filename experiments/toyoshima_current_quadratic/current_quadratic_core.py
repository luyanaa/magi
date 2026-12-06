"""Fixed current-quadratic (BQ) production pipeline on the frozen history snapshot.

Only public model-agnostic helpers from the pinned history_core and the generic
state_core WLS primitives are reused. BQ rows, loss, aggregation, contrasts, and
stratum summaries are small local code; no old runner/model wrapper is cloned.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_history_ablation.history_core import (
    build_episode_features,
    expected_target_episode_ids,
    read_json,
    resolve_path,
    runtime_info,
    sha256_file,
    verify_fold_membership,
    verify_frozen_inputs,
    verify_target_weights,
    write_json_create_only,
)
from experiments.toyoshima_state_sufficiency.state_core import (
    exact_constant_flag,
    fit_weighted_ols,
    predict_and_leverage,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_REL = "experiments/toyoshima_current_quadratic/input_plan.json"
SCHEMA = "toyoshima_current_quadratic_results_v1"
MODELS = ("B0", "B1", "BH", "BQ")
INHERITED_MODELS = ("B0", "B1", "BH")
PRIMARY = ("Q_noH", "H_vs_Q")
SECONDARY = ("Q_minus_B0", "BH_minus_B0", "H_noP")
CONTRASTS = PRIMARY + SECONDARY
SMOKE_ANIMALS = ("1", "15", "17", "23")
CODE_FILES = (
    "experiments/toyoshima_current_quadratic/current_quadratic_core.py",
    "experiments/toyoshima_current_quadratic/runner.py",
    "experiments/toyoshima_current_quadratic/result_schema.json",
    "experiments/toyoshima_current_quadratic/synthetic_fixture.py",
    "experiments/toyoshima_current_quadratic/test_current_quadratic_snapshot_e2e.py",
)


class PipelineError(RuntimeError):
    pass


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _fraction(value: Any) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def bq_columns(categories: Sequence[int]) -> tuple[str, ...]:
    return tuple(f"onehot_s_C={int(c):+d}" for c in categories) + ("psi_C", "psi_C_squared")


def bq_row(feature: Mapping[str, Any], categories: Sequence[int]) -> tuple[float, ...] | None:
    if feature.get("status") != "supported":
        return None
    sign = int(feature["sign_C"])
    if sign not in categories:
        return None
    psi_c = float(feature["psi_C"])
    values = tuple(1.0 if sign == int(c) else 0.0 for c in categories) + (
        psi_c,
        psi_c * psi_c,
    )
    return values if all(math.isfinite(v) for v in values) else None


def _fit_diag(fit: Any, k: int) -> dict[str, Any]:
    return {
        "K": int(k),
        "column_names": list(fit.column_names),
        "n_rows": int(fit.n_rows),
        "p_columns": int(fit.n_columns),
        "rank": fit.rank,
        "nominal_df": fit.nominal_df,
        "tau": fit.tau,
        "sigma_max": fit.sigma_max,
        "source_column_norms": list(fit.column_norms),
        "singular_values": list(fit.singular_values),
        "beta": list(fit.beta) if fit.beta is not None else None,
        "beta_basis": "original_unscaled_declared_columns",
        "status": fit.status,
    }


def fit_bq_fold(fold: Mapping[str, Any], features: Mapping[str, Mapping[str, Any]], categories: Sequence[int]) -> Any:
    rows: list[tuple[float, ...]] = []
    labels: list[float] = []
    weights: list[Fraction] = []
    for entry in fold["source_episode_weights"]:
        episode_id = str(entry["episode_id"])
        feature = features[episode_id]
        row = bq_row(feature, categories)
        if row is None:
            raise PipelineError(f"source BQ row failed: {episode_id}")
        rows.append(row)
        labels.append(float(feature["psi_F"]))
        weights.append(_fraction(entry["weight_exact"]))
    fit = fit_weighted_ols(rows, labels, weights, bq_columns(categories))
    return fit


def _range(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": float(min(values)), "max": float(max(values))}


def _ranges(features: Sequence[Mapping[str, Any]], supported_only: bool) -> dict[str, Any] | None:
    if supported_only and any(f.get("status") != "supported" for f in features):
        return None
    usable = [f for f in features if f.get("status") == "supported"]
    if not usable:
        return None
    c_values = [float(f["psi_C"]) for f in usable]
    return {
        "psi_C": _range(c_values),
        "psi_C_squared": _range([c * c for c in c_values]),
        "psi_F": _range([float(f["psi_F"]) for f in usable]),
    }


def _extrapolation(source: Mapping[str, Any] | None, target: Mapping[str, Any] | None) -> dict[str, bool] | None:
    if not source or not target:
        return None
    keys = ("psi_C", "psi_C_squared", "psi_F")
    if any(source.get(key) is None or target.get(key) is None for key in keys):
        return None
    return {
        key: bool(target[key]["min"] < source[key]["min"] or target[key]["max"] > source[key]["max"])
        for key in keys
    }


def _canonical_prediction(fit: Any, row: Sequence[float]) -> float | None:
    prediction = float(np.dot(np.asarray(row, dtype=np.float64), np.asarray(fit.beta, dtype=np.float64)))
    return prediction if math.isfinite(prediction) else None


def _inherited_episode_models(feature: Mapping[str, Any]) -> dict[str, dict[str, Any]] | None:
    source = feature.get("snapshot_models")
    if not isinstance(source, Mapping):
        return None
    copied: dict[str, dict[str, Any]] = {}
    for model in INHERITED_MODELS:
        item = source.get(model)
        if not isinstance(item, Mapping) or item.get("status") != "scored":
            return None
        if not _finite(item.get("prediction")) or not _finite(item.get("loss")):
            return None
        copied[model] = {
            "status": "scored",
            "prediction": float(item["prediction"]),
            "loss": float(item["loss"]),
            "weighted_leverage": item.get("weighted_leverage"),
            "leverage_status": "inherited",
        }
    return copied


def _null_models(status: str) -> dict[str, dict[str, Any]]:
    return {
        model: {
            "status": status,
            "prediction": None,
            "loss": None,
            "weighted_leverage": None,
            "leverage_status": status,
        }
        for model in MODELS
    }


def score_unit(
    unit: Mapping[str, Any],
    fold: Mapping[str, Any],
    features: Mapping[str, Mapping[str, Any]],
    plan: Mapping[str, Any],
    categories: Sequence[int],
    bq_fit: Any,
    requested: bool,
    discrepancies: list[dict[str, Any]],
) -> dict[str, Any]:
    target_ids = expected_target_episode_ids(unit, plan)
    if not requested:
        return {"status": "not_requested_smoke", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    if unit.get("status") != "scored":
        return {"status": "unsupported_target_unit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    target_features = [features[eid] for eid in target_ids]
    if any(f.get("status") != "supported" for f in target_features):
        return {"status": "unsupported_target_unit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    if any(int(f["sign_C"]) not in categories for f in target_features):
        return {"status": "undefined_source_sign_category", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    fits = fold.get("fits", {})
    if any(fits.get(model, {}).get("status") != "full_rank" for model in INHERITED_MODELS):
        return {"status": "undefined_source_fit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    if bq_fit.status != "full_rank":
        return {"status": "undefined_source_fit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    weights = verify_target_weights(unit, features, plan)
    inherited_episode = [_inherited_episode_models(f) for f in target_features]
    if any(item is None for item in inherited_episode):
        return {"status": "unsupported_target_unit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    episode_models: dict[str, dict[str, Any]] = {}
    bq_losses: dict[str, float] = {}
    for episode_id, feature, copied in zip(target_ids, target_features, inherited_episode):
        row = bq_row(feature, categories)
        if row is None:
            return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        prediction = _canonical_prediction(bq_fit, row)
        if prediction is None:
            return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        helper_prediction, leverage, leverage_status = predict_and_leverage(bq_fit, row)
        if (
            helper_prediction is not None
            and math.isfinite(helper_prediction)
            and abs(helper_prediction - prediction) > 1e-10 * max(1.0, abs(prediction))
        ):
            discrepancies.append(
                {
                    "episode_id": episode_id,
                    "target_unit_id": str(unit["target_unit_id"]),
                    "canonical_prediction": prediction,
                    "helper_prediction": helper_prediction,
                }
            )
        loss = float((float(feature["psi_F"]) - prediction) ** 2)
        if not math.isfinite(loss):
            return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        bq_losses[episode_id] = loss
        model_entries = {model: dict(copied[model]) for model in INHERITED_MODELS}
        model_entries["BQ"] = {
            "status": "scored",
            "prediction": prediction,
            "loss": loss,
            "weighted_leverage": float(leverage) if leverage is not None and math.isfinite(leverage) else None,
            "leverage_status": leverage_status,
        }
        episode_models[episode_id] = model_entries
    inherited_losses = unit.get("losses")
    losses: dict[str, float] = {}
    for model in INHERITED_MODELS:
        value = inherited_losses.get(model) if isinstance(inherited_losses, Mapping) else None
        if not _finite(value):
            return {"status": "undefined_source_fit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        losses[model] = float(value)
    losses["BQ"] = float(sum(float(weights[eid]) * bq_losses[eid] for eid in target_ids))
    if not math.isfinite(losses["BQ"]):
        return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    contrasts = {
        "Q_noH": losses["BQ"] - losses["B1"],
        "H_vs_Q": losses["BH"] - losses["BQ"],
        "Q_minus_B0": losses["BQ"] - losses["B0"],
        "BH_minus_B0": losses["BH"] - losses["B0"],
        "H_noP": losses["BH"] - losses["B1"],
    }
    record_losses: dict[str, dict[str, float]] = {}
    for record_id in [str(v) for v in unit["expected_record_ids"]]:
        anchors = [eid for eid in target_ids if features[eid]["record_id"] == record_id]
        record_losses[record_id] = {"BQ": float(sum(bq_losses[eid] for eid in anchors) / len(anchors))}
    return {"status": "scored", "losses": losses, "contrasts": contrasts, "record_losses": record_losses, "episode_models": episode_models, "target_ids": target_ids}


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def _summarize_stratum(
    stratum: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
    features: Mapping[str, Mapping[str, Any]],
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    expected = int(stratum["expected_units"])
    requested = sum(1 for row in units if row.get("requested"))
    complete = [row for row in units if row.get("status") == "scored"]
    summary: dict[str, Any] = {
        "stratum_id": str(stratum["stratum_id"]),
        "AN": int(stratum["AN"]),
        "neuron": str(stratum["neuron"]),
        "expected_units": expected,
        "requested_units": requested,
        "unrequested_units": expected - requested,
        "complete_estimable_units": len(complete),
        "undefined_units": requested - len(complete),
        "coverage": {"n": len(complete), "expected": expected},
    }
    if not complete:
        summary.update(
            {
                "status": "empty_common_domain",
                "primary_mean_contrast": None,
                "secondary_median_contrast": None,
                "secondary_range_contrast": None,
                "contrast_sign_counts": None,
                "mean_loss": None,
                "secondary_mean_contrast": None,
                "psi_C_range": None,
                "psi_C_squared_range": None,
                "psi_F_range": None,
                "psi_F_target_weighted_population_variance": None,
                "exact_constant_psi_F": None,
            }
        )
        return summary
    primary_values = {key: [float(row["contrasts"][key]) for row in complete] for key in PRIMARY}
    secondary_values = {key: [float(row["contrasts"][key]) for row in complete] for key in SECONDARY}
    summary.update(
        {
            "status": "complete_domain",
            "primary_mean_contrast": {k: sum(v) / len(v) for k, v in primary_values.items()},
            "secondary_median_contrast": {k: _median(v) for k, v in primary_values.items()},
            "secondary_range_contrast": {k: {"min": min(v), "max": max(v)} for k, v in primary_values.items()},
            "contrast_sign_counts": {
                k: {
                    "negative": sum(x < 0 for x in v),
                    "zero": sum(x == 0 for x in v),
                    "positive": sum(x > 0 for x in v),
                }
                for k, v in primary_values.items()
            },
            "mean_loss": {model: float(sum(row["losses"][model] for row in complete) / len(complete)) for model in MODELS},
            "secondary_mean_contrast": {k: sum(v) / len(v) for k, v in secondary_values.items()},
        }
    )
    episodes: list[tuple[Mapping[str, Any], Fraction]] = []
    for unit in complete:
        weights = verify_target_weights(unit, features, plan)
        for episode_id in expected_target_episode_ids(unit, plan):
            episodes.append((features[episode_id], weights[episode_id]))
    n_units = len(complete)
    psi_c = [float(f["psi_C"]) for f, _ in episodes]
    psi_c_sq = [c * c for c in psi_c]
    psi_f = np.asarray([float(f["psi_F"]) for f, _ in episodes], dtype=np.float64)
    weights_float = np.asarray([float(w) / n_units for _, w in episodes], dtype=np.float64)
    total = float(np.sum(weights_float, dtype=np.float64))
    mean = float(np.sum(weights_float * psi_f, dtype=np.float64) / total)
    variance = float(np.sum(weights_float * (psi_f - mean) ** 2, dtype=np.float64) / total)
    summary.update(
        {
            "psi_C_range": _range(psi_c),
            "psi_C_squared_range": _range(psi_c_sq),
            "psi_F_range": _range([float(v) for v in psi_f]),
            "psi_F_target_weighted_population_variance": variance,
            "exact_constant_psi_F": exact_constant_flag([f["psi_F_exact_constant_pair"] for f, _ in episodes]),
        }
    )
    return summary


def run_pipeline(manifest_path: str | Path, phase: str, out_dir: str | Path | None = None, root: str | Path | None = None) -> dict[str, Any]:
    if phase not in ("smoke", "full"):
        raise PipelineError(f"unknown phase: {phase}")
    base = Path(root) if root is not None else ROOT
    target_dir = Path(out_dir) if out_dir is not None else Path(base) / "experiments/toyoshima_current_quadratic"
    results_path = target_dir / ("smoke_results.json" if phase == "smoke" else "results.json")
    receipt_path = target_dir / ("smoke_receipt.json" if phase == "smoke" else "run_receipt.json")
    if results_path.exists() or receipt_path.exists():
        raise PipelineError(f"refusing to overwrite existing output in {target_dir}")
    manifest_file = Path(manifest_path)
    manifest = read_json(manifest_file)
    checked_inputs = verify_frozen_inputs(manifest, base)
    entries = {str(entry["role"]): entry for entry in manifest["frozen_inputs"]}
    snapshot_path = resolve_path(str(entries["authoritative_frozen_result_snapshot"]["path"]), base)
    plan_path = resolve_path(str(entries["canonical_metadata_source_plan"]["path"]), base)
    snapshot = read_json(snapshot_path)
    plan = read_json(plan_path)

    for key in ("block_rows", "episode_rows", "source_fold_rows", "record_rows", "unit_rows", "stratum_rows"):
        rows = snapshot.get(key)
        if not isinstance(rows, list) or not rows:
            raise PipelineError(f"snapshot has no {key}")
    for key, identity in (
        ("block_rows", "block_id"),
        ("episode_rows", "episode_id"),
        ("source_fold_rows", "target_unit_id"),
        ("record_rows", "record_neuron_id"),
        ("unit_rows", "target_unit_id"),
        ("stratum_rows", "stratum_id"),
    ):
        values = [str(row[identity]) for row in snapshot[key]]
        if len(set(values)) != len(values):
            raise PipelineError(f"duplicate {identity} in {key}")

    features = build_episode_features(snapshot)
    folds = {str(row["target_unit_id"]): row for row in snapshot["source_fold_rows"]}
    units = snapshot["unit_rows"]
    records = snapshot["record_rows"]
    strata = snapshot["stratum_rows"]
    if set(folds) != {str(row["target_unit_id"]) for row in units}:
        raise PipelineError("fold and unit identity sets differ")

    requested_ids = {str(u["target_unit_id"]) for u in units if phase == "full" or str(u["animal"]) in SMOKE_ANIMALS}
    fold_output: list[dict[str, Any]] = []
    fit_by_unit: dict[str, Any] = {}
    categories_by_unit: dict[str, tuple[int, ...]] = {}
    discrepancies: list[dict[str, Any]] = []
    for unit in units:
        unit_id = str(unit["target_unit_id"])
        fold = folds[unit_id]
        categories = tuple(sorted(int(item["s_C"]) for item in fold.get("category_support", ())))
        if not categories or any(c not in (-1, 0, 1) for c in categories):
            raise PipelineError(f"invalid category support: {unit_id}")
        signs = verify_fold_membership(fold, plan, features)
        if tuple(signs) != categories:
            raise PipelineError(f"category support does not match source signs: {unit_id}")
        categories_by_unit[unit_id] = categories
        if unit_id not in requested_ids:
            bq_diag = {"K": len(categories), "status": "not_requested_smoke", "column_names": list(bq_columns(categories))}
            fit_by_unit[unit_id] = None
        else:
            fit = fit_bq_fold(fold, features, categories)
            fit_by_unit[unit_id] = fit
            bq_diag = _fit_diag(fit, len(categories))
        out_fold = {key: value for key, value in fold.items() if key != "fits"}
        inherited_fits = {model: fold["fits"][model] for model in INHERITED_MODELS if model in fold.get("fits", {})}
        if len(inherited_fits) != len(INHERITED_MODELS):
            raise PipelineError(f"missing inherited fits: {unit_id}")
        out_fold["fits"] = {**inherited_fits, "BQ": bq_diag}
        source_features = [features[str(e["episode_id"])] for e in fold["source_episode_weights"]]
        out_fold["source_ranges"] = _ranges(source_features, supported_only=False)
        target_features = [features[eid] for eid in expected_target_episode_ids(unit, plan)]
        out_fold["target_ranges"] = _ranges(target_features, supported_only=True)
        out_fold["target_extrapolation"] = _extrapolation(out_fold["source_ranges"], out_fold["target_ranges"])
        if unit_id not in requested_ids:
            out_fold["requested"] = False
            out_fold["status"] = "not_requested_smoke"
        else:
            inherited_ok = all(fold["fits"][model].get("status") == "full_rank" for model in INHERITED_MODELS)
            bq_ok = fit_by_unit[unit_id] is not None and fit_by_unit[unit_id].status == "full_rank"
            out_fold["status"] = "fits_estimable" if inherited_ok and bq_ok else "source_fit_undefined"
        fold_output.append(out_fold)

    unit_output: list[dict[str, Any]] = []
    record_output: list[dict[str, Any]] = []
    episode_models: dict[str, dict[str, Any]] = {}
    status_by_unit: dict[str, str] = {}
    for unit in units:
        unit_id = str(unit["target_unit_id"])
        fold = folds[unit_id]
        categories = categories_by_unit[unit_id]
        requested = unit_id in requested_ids
        result = score_unit(unit, fold, features, plan, categories, fit_by_unit[unit_id], requested, discrepancies)
        status_by_unit[unit_id] = result["status"]
        episode_models.update(result["episode_models"])
        snapshot_losses = {model: unit["losses"][model] for model in INHERITED_MODELS} if isinstance(unit.get("losses"), Mapping) and all(model in unit["losses"] for model in INHERITED_MODELS) else None
        unit_output.append(
            {
                "target_unit_id": unit_id,
                "animal": str(unit["animal"]),
                "AN": int(unit["AN"]),
                "neuron": str(unit["neuron"]),
                "expected_record_ids": [str(v) for v in unit["expected_record_ids"]],
                "requested": requested,
                "snapshot_losses": snapshot_losses,
                "losses": result["losses"],
                "contrasts": result["contrasts"],
                "scored_episode_count": len(result["target_ids"]) if result["status"] == "scored" else 0,
                "status": result["status"],
            }
        )
        for record in [r for r in records if str(r["target_unit_id"]) == unit_id]:
            inherited_record = record.get("losses") if isinstance(record.get("losses"), Mapping) else None
            record_snapshot = {model: inherited_record[model] for model in INHERITED_MODELS} if inherited_record and all(model in inherited_record for model in INHERITED_MODELS) else None
            record_losses = None
            if result["status"] == "scored":
                record_losses = {model: float(inherited_record[model]) for model in INHERITED_MODELS}
                record_losses["BQ"] = result["record_losses"][str(record["record_id"])]["BQ"]
            record_output.append(
                {
                    "record_neuron_id": str(record["record_neuron_id"]),
                    "target_unit_id": unit_id,
                    "record_id": str(record["record_id"]),
                    "animal": str(record["animal"]),
                    "AN": int(record["AN"]),
                    "neuron": str(record["neuron"]),
                    "expected_anchor_ids": [str(v) for v in record["expected_anchor_ids"]],
                    "snapshot_losses": record_snapshot,
                    "losses": record_losses,
                    "status": result["status"],
                }
            )

    episode_output: list[dict[str, Any]] = []
    for episode in snapshot["episode_rows"]:
        episode_id = str(episode["episode_id"])
        unit_id = str(episode["target_unit_id"])
        status = status_by_unit[unit_id]
        coarse_status = "scored" if status == "scored" else ("not_requested_smoke" if status == "not_requested_smoke" else "unsupported_target_unit")
        inherited = episode.get("models")
        snapshot_models = {model: inherited[model] for model in INHERITED_MODELS} if isinstance(inherited, Mapping) and all(model in inherited for model in INHERITED_MODELS) else None
        episode_output.append(
            {
                "episode_id": episode_id,
                "target_unit_id": unit_id,
                "animal": str(episode["animal"]),
                "AN": int(episode["AN"]),
                "neuron": str(episode["neuron"]),
                "record_id": str(episode["record_id"]),
                "anchor_index": int(episode["anchor_index"]),
                "block_refs": dict(episode["block_refs"]),
                "target_weight_exact": episode.get("target_weight_exact"),
                "target_status": coarse_status,
                "models": episode_models.get(episode_id, _null_models(coarse_status)),
                "snapshot_models": snapshot_models,
            }
        )

    stratum_output = [
        _summarize_stratum(
            stratum,
            [row for row in unit_output if int(row["AN"]) == int(stratum["AN"]) and str(row["neuron"]) == str(stratum["neuron"])],
            features,
            plan,
        )
        for stratum in strata
    ]
    results = {
        "schema": SCHEMA,
        "phase": phase,
        "provenance": {"manifest": str(manifest_file), "verified_inputs": checked_inputs},
        "snapshot_binding": {
            "results": str(entries["authoritative_frozen_result_snapshot"]["path"]),
            "results_sha256": str(entries["authoritative_frozen_result_snapshot"]["sha256"]),
            "source_plan": str(entries["canonical_metadata_source_plan"]["path"]),
            "source_plan_sha256": str(entries["canonical_metadata_source_plan"]["sha256"]),
            "inherited_models": list(INHERITED_MODELS),
            "new_model": "BQ",
        },
        "block_rows": snapshot["block_rows"],
        "episode_rows": episode_output,
        "source_fold_rows": fold_output,
        "record_rows": record_output,
        "unit_rows": unit_output,
        "stratum_rows": stratum_output,
        "numeric_discrepancies": discrepancies,
    }
    write_json_create_only(results_path, results)
    code_hashes = {rel: sha256_file(resolve_path(rel, base)) for rel in CODE_FILES if resolve_path(rel, base).is_file()}
    receipt = {
        "schema": "toyoshima_current_quadratic_run_receipt_v1",
        "phase": phase,
        "status": "CREATE_ONLY_WRITTEN",
        "input_hashes": checked_inputs,
        "manifest_sha256": sha256_file(manifest_file),
        "code_pins_sha256": sha256_file(Path(__file__).with_name("code_pins.json")) if Path(__file__).with_name("code_pins.json").is_file() else None,
        "code_hashes": code_hashes,
        "runtime": runtime_info(),
        "row_counts": {key: len(results[key]) for key in ("block_rows", "episode_rows", "source_fold_rows", "record_rows", "unit_rows", "stratum_rows")},
        "create_only": True,
        "signal_values_read": False,
        "old_study_files_modified": False,
        "output_sha256": sha256_file(results_path),
    }
    write_json_create_only(receipt_path, receipt)
    return {"results": str(results_path), "receipt": str(receipt_path), "row_counts": receipt["row_counts"]}

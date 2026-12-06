"""Pure helpers for the exploratory past-trajectory prediction experiment."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

from collections import Counter
from typing import Any

import numpy as np
import math

def split_calibration_frames(calibration_frames: list[int], first_frame: float,
                             half_period_frames: float,
                             calibration_cycle_start: int) -> tuple[list[int], list[int]]:
    """Split copied two-cycle C bounds at the exact first/last cycle boundary."""
    if (len(calibration_frames) != 2 or calibration_frames[0] >= calibration_frames[1]
            or not np.isfinite(first_frame) or not np.isfinite(half_period_frames)
            or half_period_frames <= 0.0 or calibration_cycle_start < 0):
        raise ValueError("invalid calibration cycle geometry")
    mid = math.floor(first_frame + (calibration_cycle_start + 1) * 2 * half_period_frames)
    if not calibration_frames[0] < mid < calibration_frames[1]:
        raise ValueError("cycle boundary does not split the copied calibration interval")
    return ([int(calibration_frames[0]), int(mid)],
            [int(mid), int(calibration_frames[1])])



CHANNELS = ("ASEL", "ASER", "BAGL", "BAGR")
LAG_CYCLES = (1, 5)
MIN_VALID_FRAMES = 100
MODELS = ("history_affine", "level_affine", "recent_only_affine",
          "donor_target_mean", "persistence")
CONTRASTS = ("level_minus_history", "recent_only_minus_history",
             "donor_target_mean_minus_history", "persistence_minus_history")
FIT_MODELS = MODELS[:-1]


def feature_row(record_id: str, animal: str, anesthesia: int, channel: str,
                lag_cycles: int, frames: dict[str, list[int]],
                series: np.ndarray) -> dict[str, Any]:
    """Extract finite m/r/z/y from disjoint calibration cycles and target bounds."""
    feature_row_id = f"{record_id}|{channel}|lag_cycles={lag_cycles}"
    calibration_frames = frames["calibration_frames"]
    first_frames = frames["first_cycle_frames"]
    last_frames = frames["last_cycle_frames"]
    target_frames = frames["target_frames"]
    counts: dict[str, int] = {}
    means: dict[str, float | None] = {}
    for name, (start, stop) in {
        "first_cycle": first_frames,
        "last_cycle": last_frames,
        "calibration": calibration_frames,
        "target": target_frames,
    }.items():
        values = np.asarray(series[start:stop])
        finite = np.isfinite(values)
        count = int(np.count_nonzero(finite))
        counts[name] = count
        means[name] = (float(values[finite].mean(dtype=np.float64)) if count else None)
    status = "ok"
    if counts["first_cycle"] < MIN_VALID_FRAMES:
        status = "insufficient_first_cycle_finite_frames"
    elif counts["last_cycle"] < MIN_VALID_FRAMES:
        status = "insufficient_last_cycle_finite_frames"
    elif counts["target"] < MIN_VALID_FRAMES:
        status = "insufficient_target_finite_frames"
    else:
        r = float(means["last_cycle"])
        m = float(means["calibration"])
        y = float(means["target"])
        z = r - m
        if not all(np.isfinite(value) for value in (m, r, z, y)):
            status = "nonfinite_feature"
    if status != "ok":
        m = r = z = y = None
    return {
        "feature_row_id": feature_row_id,
        "record_id": str(record_id),
        "animal": str(animal),
        "anesthesia": int(anesthesia),
        "channel": channel,
        "lag_cycles": int(lag_cycles),
        "calibration_frames": list(calibration_frames),
        "first_cycle_frames": list(first_frames),
        "last_cycle_frames": list(last_frames),
        "target_frames": list(target_frames),
        "first_cycle_n_valid": counts["first_cycle"],
        "last_cycle_n_valid": counts["last_cycle"],
        "calibration_n_valid": counts["calibration"],
        "target_n_valid": counts["target"],
        "m": m,
        "r": r,
        "z": z,
        "y": y,
        "status": status,
    }


def missing_feature_row(record_id: str, animal: str, anesthesia: int,
                        channel: str, lag_cycles: int,
                        frames: dict[str, list[int]]) -> dict[str, Any]:
    """Represent an absent literal label without fabricating a feature value."""
    return {
        "feature_row_id": f"{record_id}|{channel}|lag_cycles={lag_cycles}",
        "record_id": str(record_id), "animal": str(animal),
        "anesthesia": int(anesthesia), "channel": channel,
        "lag_cycles": int(lag_cycles),
        "calibration_frames": list(frames["calibration_frames"]),
        "first_cycle_frames": list(frames["first_cycle_frames"]),
        "last_cycle_frames": list(frames["last_cycle_frames"]),
        "target_frames": list(frames["target_frames"]),
        "first_cycle_n_valid": 0, "last_cycle_n_valid": 0,
        "calibration_n_valid": 0, "target_n_valid": 0,
        "m": None, "r": None, "z": None, "y": None,
        "status": "missing_channel_label",
    }


def feature_failure_reasons(row: dict[str, Any]) -> list[str]:
    if row["status"] == "missing_channel_label":
        return ["missing_channel_label"]
    reasons = []
    if row["first_cycle_n_valid"] < MIN_VALID_FRAMES:
        reasons.append("insufficient_first_cycle_finite_frames")
    if row["last_cycle_n_valid"] < MIN_VALID_FRAMES:
        reasons.append("insufficient_last_cycle_finite_frames")
    if row["target_n_valid"] < MIN_VALID_FRAMES:
        reasons.append("insufficient_target_finite_frames")
    if row["status"] == "nonfinite_feature" or (
            row["status"] == "ok" and not all(
                row[name] is not None and np.isfinite(row[name]) for name in ("m", "r", "z", "y"))):
        reasons.append("nonfinite_feature")
    if row["status"] != "ok" and not reasons:
        reasons.append(str(row["status"]))
    return reasons


def strict_source_pool(feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
                       expected_by_unit: dict[tuple[str, int], list[str]],
                       target_animal: str, anesthesia: int, channel: str,
                       lag_cycles: int) -> dict[str, Any]:
    """Exclude a donor animal unless every matching-AN repeat is fully supported."""
    candidate_animals = sorted(
        (animal for animal, an in expected_by_unit
         if an == anesthesia and animal != str(target_animal)), key=int
    )
    eligible_animals: list[str] = []
    excluded_animals: list[dict[str, Any]] = []
    eligible_rows: list[dict[str, Any]] = []
    for donor_animal in candidate_animals:
        record_ids = sorted(expected_by_unit[(donor_animal, anesthesia)], key=int)
        donor_features = [feature_by_key[(record_id, channel, lag_cycles)]
                          for record_id in record_ids]
        failures = []
        for row in donor_features:
            reasons = feature_failure_reasons(row)
            if reasons:
                failures.append({"record_id": row["record_id"], "reasons": reasons})
        if failures:
            excluded_animals.append({"animal": donor_animal,
                                     "record_ids": record_ids,
                                     "failures": failures})
        else:
            eligible_animals.append(donor_animal)
            eligible_rows.extend(dict(row) for row in donor_features)
    donor_count = len(eligible_animals)
    if donor_count:
        repeat_counts = Counter(row["animal"] for row in eligible_rows)
        eligible_rows.sort(key=lambda row: (int(row["animal"]), int(row["record_id"])))
        for row in eligible_rows:
            row["weight"] = 1.0 / (donor_count * repeat_counts[row["animal"]])
    source_records = [{
        "record_id": row["record_id"],
        "feature_row_id": row["feature_row_id"],
        "weight": float(row["weight"]),
    } for row in eligible_rows]
    return {
        "eligible_source_animals": eligible_animals,
        "source_records": source_records,
        "eligible_rows": eligible_rows,
        "excluded_source_animals": excluded_animals,
        "n_source_animals": donor_count,
        "n_source_records": len(eligible_rows),
    }


def _design_matrix(rows: list[dict[str, Any]], model: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if model == "history_affine":
        names = ["m", "z", "intercept"]
        columns = [np.asarray([row["m"] for row in rows], dtype=np.float64),
                   np.asarray([row["z"] for row in rows], dtype=np.float64),
                   np.ones(len(rows), dtype=np.float64)]
    elif model == "level_affine":
        names = ["m", "intercept"]
        columns = [np.asarray([row["m"] for row in rows], dtype=np.float64),
                   np.ones(len(rows), dtype=np.float64)]
    elif model == "recent_only_affine":
        names = ["r", "intercept"]
        columns = [np.asarray([row["r"] for row in rows], dtype=np.float64),
                   np.ones(len(rows), dtype=np.float64)]
    elif model == "donor_target_mean":
        names = ["intercept"]
        columns = [np.ones(len(rows), dtype=np.float64)]
    else:
        raise ValueError(f"unknown fitted model {model}")
    return np.column_stack(columns), np.asarray([row["y"] for row in rows], dtype=np.float64), names


def fit_weighted_model(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """Fit one fixed weighted OLS model using normalized animal-repeat weights and SVD."""
    if model not in FIT_MODELS:
        raise ValueError(f"model is not fitted by donor records: {model}")
    design, response, coefficient_names = _design_matrix(rows, model)
    n_columns = int(design.shape[1])
    empty_coefficients = {name: None for name in coefficient_names}
    base = {
        "status": "no_eligible_source_animals" if not rows else "nonfinite_design_or_response",
        "n_columns": n_columns, "rank": 0, "rcond": None,
        "singular_values": [], "weighted_design_trace": None,
        "coefficients": empty_coefficients,
    }
    if not rows:
        return base
    weights = np.asarray([row["weight"] for row in rows], dtype=np.float64)
    if (not np.isfinite(design).all() or not np.isfinite(response).all()
            or not np.isfinite(weights).all() or np.any(weights <= 0.0)):
        return base
    if not np.isclose(float(weights.sum(dtype=np.float64)), 1.0, atol=1e-14, rtol=1e-14):
        return {**base, "status": "nonfinite_design_or_response"}
    rcond = float(np.finfo(np.float64).eps * max(len(rows), n_columns))
    root_weights = np.sqrt(weights)
    weighted_design = design * root_weights[:, None]
    weighted_response = response * root_weights
    if not np.isfinite(weighted_design).all() or not np.isfinite(weighted_response).all():
        return {**base, "rcond": rcond, "status": "nonfinite_design_or_response"}
    try:
        coefficients, _, rank, singular_values = np.linalg.lstsq(
            weighted_design, weighted_response, rcond=rcond
        )
    except np.linalg.LinAlgError:
        return {**base, "rcond": rcond, "status": "numerical_failure"}
    rank = int(rank)
    singular_values = np.asarray(singular_values, dtype=np.float64)
    if not np.isfinite(singular_values).all():
        return {**base, "rank": rank, "rcond": rcond, "status": "nonfinite_diagnostics"}
    singular_list = [float(value) for value in singular_values]
    trace = float(np.dot(singular_values, singular_values))
    if not np.isfinite(trace):
        return {**base, "rank": rank, "rcond": rcond,
                "singular_values": singular_list, "status": "nonfinite_diagnostics"}
    diagnostics = {**base, "rank": rank, "rcond": rcond,
                   "singular_values": singular_list, "weighted_design_trace": trace}
    if rank != n_columns:
        return {**diagnostics, "status": "rank_deficient"}
    if not np.isfinite(coefficients).all():
        return {**diagnostics, "status": "nonfinite_coefficients"}
    coefficient_map = {name: float(value)
                       for name, value in zip(coefficient_names, coefficients)}
    if not all(np.isfinite(value) for value in coefficient_map.values()):
        return {**diagnostics, "status": "nonfinite_coefficients"}
    return {**diagnostics, "status": "fitted", "coefficients": coefficient_map}


def fixed_persistence_fit() -> dict[str, Any]:
    """Describe the fixed persistence rule without fitting source data."""
    return {"status": "fixed_rule", "n_columns": 0, "rank": 0, "rcond": None,
            "singular_values": [], "weighted_design_trace": 0.0,
            "coefficients": {"intercept": 0.0, "m": 1.0, "z": 0.0}}


def fit_models(source_pool: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = source_pool["eligible_rows"]
    models = {model: fit_weighted_model(rows, model) for model in FIT_MODELS}
    models["persistence"] = fixed_persistence_fit()
    return models


def _null_model_values() -> dict[str, None]:
    return {model: None for model in MODELS}


def _null_contrasts() -> dict[str, None]:
    return {contrast: None for contrast in CONTRASTS}


def score_channel(feature: dict[str, Any], models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score only when the target feature and all five model rules are supported."""
    if feature["status"] != "ok":
        return {"status": "no_feature_support", "common_support": False,
                "predictions": _null_model_values(), "squared_errors": _null_model_values(),
                "contrasts": _null_contrasts()}
    if any(models[name]["status"] not in ("fitted", "fixed_rule") for name in MODELS):
        return {"status": "source_fit_failure", "common_support": False,
                "predictions": _null_model_values(), "squared_errors": _null_model_values(),
                "contrasts": _null_contrasts()}
    m, r, z, y = (float(feature[key]) for key in ("m", "r", "z", "y"))
    coefficient = {name: models[name]["coefficients"] for name in FIT_MODELS}
    predictions = {
        "history_affine": coefficient["history_affine"]["m"] * m
                          + coefficient["history_affine"]["z"] * z
                          + coefficient["history_affine"]["intercept"],
        "level_affine": coefficient["level_affine"]["m"] * m
                        + coefficient["level_affine"]["intercept"],
        "recent_only_affine": coefficient["recent_only_affine"]["r"] * r
                              + coefficient["recent_only_affine"]["intercept"],
        "donor_target_mean": coefficient["donor_target_mean"]["intercept"],
        "persistence": m,
    }
    if not all(np.isfinite(value) for value in predictions.values()):
        return {"status": "nonfinite_prediction", "common_support": False,
                "predictions": _null_model_values(), "squared_errors": _null_model_values(),
                "contrasts": _null_contrasts()}
    errors = {name: float((y - prediction) ** 2)
              for name, prediction in predictions.items()}
    if not all(np.isfinite(value) for value in errors.values()):
        return {"status": "numerical_failure", "common_support": False,
                "predictions": _null_model_values(), "squared_errors": _null_model_values(),
                "contrasts": _null_contrasts()}
    contrasts = {
        "level_minus_history": errors["level_affine"] - errors["history_affine"],
        "recent_only_minus_history": errors["recent_only_affine"] - errors["history_affine"],
        "donor_target_mean_minus_history": errors["donor_target_mean"] - errors["history_affine"],
        "persistence_minus_history": errors["persistence"] - errors["history_affine"],
    }
    if not all(np.isfinite(value) for value in contrasts.values()):
        return {"status": "numerical_failure", "common_support": False,
                "predictions": _null_model_values(), "squared_errors": _null_model_values(),
                "contrasts": _null_contrasts()}
    return {"status": "scored", "common_support": True,
            "predictions": {name: float(value) for name, value in predictions.items()},
            "squared_errors": errors,
            "contrasts": {name: float(value) for name, value in contrasts.items()}}


def aggregate_record(channel_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average channel errors within one record on shared five-model support."""
    supported = [row for row in channel_rows if row["common_support"]]
    common_channels = sorted((row["channel"] for row in supported),
                             key=CHANNELS.index)
    channel_score_ids = [row["score_id"] for row in channel_rows]
    if not supported:
        return {"status": "no_common_channel_support", "channel_score_ids": channel_score_ids,
                "common_channels": [], "n_common_channels": 0,
                "losses": _null_model_values(), "contrasts": _null_contrasts()}
    losses = {model: float(np.mean([row["squared_errors"][model] for row in supported],
                                   dtype=np.float64)) for model in MODELS}
    contrasts = {
        "level_minus_history": losses["level_affine"] - losses["history_affine"],
        "recent_only_minus_history": losses["recent_only_affine"] - losses["history_affine"],
        "donor_target_mean_minus_history": losses["donor_target_mean"] - losses["history_affine"],
        "persistence_minus_history": losses["persistence"] - losses["history_affine"],
    }
    if not all(np.isfinite(value) for value in (*losses.values(), *contrasts.values())):
        return {"status": "numerical_failure", "channel_score_ids": channel_score_ids,
                "common_channels": common_channels, "n_common_channels": len(common_channels),
                "losses": _null_model_values(), "contrasts": _null_contrasts()}
    return {"status": "scored", "channel_score_ids": channel_score_ids,
            "common_channels": common_channels, "n_common_channels": len(common_channels),
            "losses": losses, "contrasts": contrasts}


def aggregate_animal(animal: str, anesthesia: int, lag_cycles: int,
                     expected_record_ids: list[str], requested_record_ids: list[str],
                     record_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Retain fixed repeat denominator; any unsupported expected repeat makes values null."""
    requested = sorted(set(expected_record_ids).intersection(requested_record_ids), key=int)
    scored = [record_id for record_id in expected_record_ids
              if requested and record_id in record_rows
              and record_rows[record_id]["status"] == "scored"]
    unsupported = ([record_id for record_id in expected_record_ids
                    if record_id not in record_rows or record_rows[record_id]["status"] != "scored"]
                   if requested else [])
    base = {
        "animal": str(animal), "anesthesia": int(anesthesia),
        "lag_cycles": int(lag_cycles),
        "expected_record_ids": list(expected_record_ids),
        "requested_record_ids": requested,
        "scored_record_ids": scored,
        "unsupported_record_ids": unsupported,
        "n_expected_records": len(expected_record_ids),
    }
    if not requested:
        return {**base, "status": "not_requested_smoke",
                "losses": _null_model_values(), "contrasts": _null_contrasts()}
    if unsupported:
        return {**base, "status": "unsupported_expected_repeat",
                "losses": _null_model_values(), "contrasts": _null_contrasts()}
    losses = {model: float(np.mean([record_rows[record_id]["losses"][model]
                                   for record_id in expected_record_ids], dtype=np.float64))
              for model in MODELS}
    contrasts = {
        "level_minus_history": losses["level_affine"] - losses["history_affine"],
        "recent_only_minus_history": losses["recent_only_affine"] - losses["history_affine"],
        "donor_target_mean_minus_history": losses["donor_target_mean"] - losses["history_affine"],
        "persistence_minus_history": losses["persistence"] - losses["history_affine"],
    }
    if not all(np.isfinite(value) for value in (*losses.values(), *contrasts.values())):
        return {**base, "status": "numerical_failure",
                "losses": _null_model_values(), "contrasts": _null_contrasts()}
    return {**base, "status": "scored", "losses": losses, "contrasts": contrasts}


def summarize_stratum(animal_rows: list[dict[str, Any]], anesthesia: int,
                      lag_cycles: int, fixed_animal_ids: list[str]) -> dict[str, Any]:
    """Report all defined signed animal values plus fixed-denominator missingness."""
    by_animal = {row["animal"]: row for row in animal_rows
                 if row["anesthesia"] == anesthesia and row["lag_cycles"] == lag_cycles}
    ordered_ids = sorted(fixed_animal_ids, key=int)
    undefined = [animal for animal in ordered_ids if by_animal[animal]["status"] != "scored"]
    status_counts = dict(sorted(Counter(by_animal[animal]["status"] for animal in undefined).items()))
    contrast_summaries = {}
    defined_rows = [by_animal[animal] for animal in ordered_ids
                    if by_animal[animal]["status"] == "scored"]
    for contrast in CONTRASTS:
        values = [(row["animal"], float(row["contrasts"][contrast])) for row in defined_rows]
        numeric = np.asarray([value for _, value in values], dtype=np.float64)
        contrast_summaries[contrast] = {
            "animal_values": [{"animal": animal, "value": value} for animal, value in values],
            "defined_n": len(values),
            "median": float(np.median(numeric)) if len(numeric) else None,
            "range": [float(np.min(numeric)), float(np.max(numeric))] if len(numeric) else None,
            "positive_count": int(np.count_nonzero(numeric > 0.0)),
            "negative_count": int(np.count_nonzero(numeric < 0.0)),
            "zero_count": int(np.count_nonzero(numeric == 0.0)),
        }
    return {
        "anesthesia": int(anesthesia), "lag_cycles": int(lag_cycles),
        "fixed_animal_denominator": len(ordered_ids),
        "defined_animal_count": len(defined_rows),
        "undefined_animal_ids": undefined,
        "undefined_status_counts": status_counts,
        "contrast_summaries": contrast_summaries,
    }

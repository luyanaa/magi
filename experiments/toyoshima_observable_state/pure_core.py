"""Deterministic scalar analysis for the existing-signal transfer study."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

from collections import Counter
from typing import Any

import numpy as np

CHANNELS = ("ASEL", "ASER", "BAGL", "BAGR")
LAGS = (1, 5)
MIN_VALID_FRAMES = 100


def window_mean(series: np.ndarray, start: int, stop: int) -> dict[str, Any]:
    """Mean finite values in one exact half-open frame interval."""
    if series.ndim != 1 or start < 0 or stop <= start or stop > series.shape[0]:
        return {"status": "invalid_window", "n_valid": 0, "mean": None}
    values = np.asarray(series[start:stop])
    finite = np.isfinite(values)
    n_valid = int(np.count_nonzero(finite))
    if n_valid < MIN_VALID_FRAMES:
        return {"status": "insufficient_finite_frames", "n_valid": n_valid, "mean": None}
    mean = float(values[finite].mean(dtype=np.float64))
    if not np.isfinite(mean):
        return {"status": "numerical_failure", "n_valid": n_valid, "mean": None}
    return {"status": "ok", "n_valid": n_valid, "mean": mean}


def fit_weighted_affine(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit y=a*x+b with normalized total source-record weight 1/D per donor animal."""
    if not pairs:
        return {"status": "unsupported_source", "n_records": 0, "n_animals": 0,
                "slope": None, "intercept": None, "donor_mean": None,
                "rank": 0, "rcond": None, "singular_values": [], "weighted_x_variance": None,
                "weights": []}
    ordered = sorted(pairs, key=lambda p: (int(p["animal"]), int(p["record_id"])))
    animal_counts = Counter(str(p["animal"]) for p in ordered)
    animals = sorted(animal_counts, key=int)
    d = len(animals)
    weights = np.asarray(
        [1.0 / (d * animal_counts[str(p["animal"])]) for p in ordered],
        dtype=np.float64,
    )
    x = np.asarray([p["x"] for p in ordered], dtype=np.float64)
    y = np.asarray([p["y"] for p in ordered], dtype=np.float64)
    weight_rows = [{"record_id": str(p["record_id"]), "animal": str(p["animal"]),
                    "weight": float(w)} for p, w in zip(ordered, weights)]
    result = {"n_records": len(ordered), "n_animals": d, "weights": weight_rows}
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weights).all()):
        return {**result, "status": "nonfinite_source_pair", "slope": None,
                "intercept": None, "donor_mean": None, "rank": 0, "rcond": None,
                "singular_values": [], "weighted_x_variance": None}
    donor_mean = float(np.dot(weights, y))
    x_mean = float(np.dot(weights, x))
    x_variance = float(np.dot(weights, (x - x_mean) ** 2))
    rcond = float(np.finfo(np.float64).eps * max(len(ordered), 2))
    design = np.column_stack((x, np.ones(len(x), dtype=np.float64)))
    root_w = np.sqrt(weights)
    try:
        coefficients, _, rank, singular = np.linalg.lstsq(
            design * root_w[:, None], y * root_w, rcond=rcond
        )
    except np.linalg.LinAlgError:
        return {**result, "status": "numerical_failure", "slope": None,
                "intercept": None, "donor_mean": donor_mean, "rank": 0,
                "rcond": rcond, "singular_values": [], "weighted_x_variance": x_variance}
    singular_values = [float(value) for value in singular]
    if rank != 2:
        return {**result, "status": "source_rank_or_x_variance_failure", "slope": None,
                "intercept": None, "donor_mean": donor_mean, "rank": int(rank),
                "rcond": rcond, "singular_values": singular_values,
                "weighted_x_variance": x_variance}
    slope, intercept = map(float, coefficients)
    if not (np.isfinite(slope) and np.isfinite(intercept) and np.isfinite(donor_mean)
            and np.isfinite(x_variance) and np.isfinite(singular).all()):
        return {**result, "status": "numerical_failure", "slope": None,
                "intercept": None, "donor_mean": None, "rank": int(rank),
                "rcond": rcond, "singular_values": singular_values,
                "weighted_x_variance": x_variance}
    return {**result, "status": "fitted", "slope": slope, "intercept": intercept,
            "donor_mean": donor_mean, "rank": int(rank), "rcond": rcond,
            "singular_values": singular_values, "weighted_x_variance": x_variance}


def strict_source_pool(rows: list[dict[str, Any]], target_animal: str,
                       anesthesia: int) -> dict[str, Any]:
    """Retain a donor only when every matching-AN primary record is supported."""
    by_animal: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if int(row["anesthesia"]) != anesthesia or str(row["animal"]) == str(target_animal):
            continue
        by_animal.setdefault(str(row["animal"]), []).append(row)
    pairs: list[dict[str, Any]] = []
    included: list[str] = []
    excluded: list[dict[str, Any]] = []
    for animal in sorted(by_animal, key=int):
        repeats = sorted(by_animal[animal], key=lambda row: int(row["record_id"]))
        failures = [{ "record_id": str(row["record_id"]),
                      "reason": str(row.get("status", "unsupported"))}
                    for row in repeats
                    if row.get("status") != "ok"
                    or row.get("x") is None or row.get("y") is None
                    or not (np.isfinite(row["x"]) and np.isfinite(row["y"]))]
        if failures:
            excluded.append({"animal": animal,
                             "record_ids": [str(row["record_id"]) for row in repeats],
                             "failures": failures})
            continue
        included.append(animal)
        pairs.extend({"record_id": str(row["record_id"]), "animal": animal,
                      "x": float(row["x"]), "y": float(row["y"])} for row in repeats)
    return {"pairs": pairs, "included_animals": included, "excluded_animals": excluded}


def score_channel(x: float | None, y: float | None,
                  fit: dict[str, Any]) -> dict[str, Any]:
    """Score the three predictors only on their common finite target support."""
    if x is None or y is None or not (np.isfinite(x) and np.isfinite(y)):
        return {"status": "unsupported_target", "common_support": False,
                "predictions": {}, "losses": {}, "contrasts": {}}
    donor_mean = fit.get("donor_mean")
    predictions: dict[str, float | None] = {
        "persistence": float(x),
        "affine_window_mean": None,
        "donor_weighted_mean": float(donor_mean) if donor_mean is not None else None,
    }
    if fit.get("status") == "fitted":
        predictions["affine_window_mean"] = float(fit["slope"] * x + fit["intercept"])
    if not all(value is not None and np.isfinite(value) for value in predictions.values()):
        return {"status": "no_common_model_support", "common_support": False,
                "predictions": predictions, "losses": {}, "contrasts": {}}
    losses = {name: float((float(y) - prediction) ** 2)
              for name, prediction in predictions.items()}
    if not all(np.isfinite(value) for value in losses.values()):
        return {"status": "numerical_failure", "common_support": False,
                "predictions": predictions, "losses": {}, "contrasts": {}}
    contrasts = {
        "D_persistence": losses["persistence"] - losses["affine_window_mean"],
        "D_donor_mean": losses["donor_weighted_mean"] - losses["affine_window_mean"],
    }
    return {"status": "scored", "common_support": True, "predictions": predictions,
            "losses": losses, "contrasts": contrasts}


def aggregate_record(channel_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average common-support channel losses once within a record."""
    supported = [row for row in channel_rows if row.get("common_support") is True]
    if not supported:
        return {"status": "undefined_no_common_channel", "channels": [], "n_channels": 0,
                "losses": {}, "contrasts": {}}
    names = sorted(row["channel"] for row in supported)
    losses = {model: float(np.mean([row["losses"][model] for row in supported], dtype=np.float64))
              for model in ("affine_window_mean", "persistence", "donor_weighted_mean")}
    contrasts = {"D_persistence": losses["persistence"] - losses["affine_window_mean"],
                 "D_donor_mean": losses["donor_weighted_mean"] - losses["affine_window_mean"]}
    if not all(np.isfinite(value) for value in (*losses.values(), *contrasts.values())):
        return {"status": "numerical_failure", "channels": names, "n_channels": len(names),
                "losses": {}, "contrasts": {}}
    return {"status": "scored", "channels": names, "n_channels": len(names),
            "losses": losses, "contrasts": contrasts}


def aggregate_animal(expected_record_ids: list[str], record_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Average every expected repeat equally, failing closed on an unsupported repeat."""
    expected = sorted((str(value) for value in expected_record_ids), key=int)
    missing = [sid for sid in expected if sid not in record_rows]
    unsupported = [sid for sid in expected if sid in record_rows
                   and record_rows[sid].get("status") != "scored"]
    if missing or unsupported:
        return {"status": "undefined_incomplete_repeats", "expected_record_ids": expected,
                "missing_record_ids": missing, "unsupported_record_ids": unsupported,
                "losses": {}, "contrasts": {}}
    losses = {model: float(np.mean([record_rows[sid]["losses"][model] for sid in expected],
                                   dtype=np.float64))
              for model in ("affine_window_mean", "persistence", "donor_weighted_mean")}
    contrasts = {"D_persistence": losses["persistence"] - losses["affine_window_mean"],
                 "D_donor_mean": losses["donor_weighted_mean"] - losses["affine_window_mean"]}
    if not all(np.isfinite(value) for value in (*losses.values(), *contrasts.values())):
        return {"status": "numerical_failure", "expected_record_ids": expected,
                "missing_record_ids": [], "unsupported_record_ids": [],
                "losses": {}, "contrasts": {}}
    return {"status": "scored", "expected_record_ids": expected,
            "missing_record_ids": [], "unsupported_record_ids": [],
            "losses": losses, "contrasts": contrasts}


def summarize_stratum(animal_rows: list[dict[str, Any]], eligible_animal_ids: list[str],
                      anesthesia: int, lag: int) -> dict[str, Any]:
    """Descriptive defined-animal summaries; no inferential test or acceptance gate."""
    by_animal = {str(row["animal"]): row for row in animal_rows
                 if int(row["anesthesia"]) == anesthesia and int(row["lag"]) == lag}
    eligible = sorted((str(value) for value in eligible_animal_ids), key=int)
    defined = [by_animal[animal] for animal in eligible
               if animal in by_animal and by_animal[animal].get("status") == "scored"]
    undefined = Counter(
        by_animal[animal].get("status", "missing_animal_row") if animal in by_animal
        else "missing_animal_row" for animal in eligible
        if animal not in by_animal or by_animal[animal].get("status") != "scored"
    )
    contrast_summary = {}
    for name in ("D_persistence", "D_donor_mean"):
        values = [float(row["contrasts"][name]) for row in defined]
        contrast_summary[name] = {
            "animal_values": {str(row["animal"]): float(row["contrasts"][name]) for row in defined},
            "defined_n": len(values),
            "median": float(np.median(values)) if values else None,
            "range": [min(values), max(values)] if values else None,
            "positive": sum(value > 0 for value in values),
            "negative": sum(value < 0 for value in values),
            "zero": sum(value == 0 for value in values),
        }
    return {"anesthesia": anesthesia, "lag": lag, "eligible_animal_ids": eligible,
            "eligible_n": len(eligible), "defined_n": len(defined),
            "undefined_status_counts": dict(sorted(undefined.items())),
            "contrasts": contrast_summary}

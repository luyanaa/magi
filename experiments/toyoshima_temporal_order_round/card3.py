"""Card 3: current-only vs unordered two-past mean vs ordered mean/difference."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_temporal_order_round import card1

Card3Error = card1.Card1Error
LAMBDA_GRID = card1.LAMBDA_GRID
MOMENT_TOLERANCE = card1.MOMENT_TOLERANCE
WEIGHT_TOLERANCE = card1.WEIGHT_TOLERANCE
SQRT2 = math.sqrt(2.0)
EXPECTED_TRIPLE_ROWS = 100
MODELS = ("C", "M", "O")


def _vec(state: Mapping[str, Any]) -> tuple[float, float, float]:
    return tuple(float(value) for value in state["raw"])


def _standardize(raw: Sequence[float], moments: Mapping[str, Any]) -> tuple[float, float, float]:
    return old_run._normalize(raw, moments["mean"], moments["scale"])


def features(row: Mapping[str, Any], moments: Mapping[str, Any], model: str) -> tuple[float, ...]:
    """Declared coordinates: standardize each raw past state, then form M/D."""
    previous = np.asarray(_standardize(row["previous_raw"], moments), dtype=np.float64)
    current = np.asarray(_standardize(row["current_raw"], moments), dtype=np.float64)
    if model == "C":
        return tuple(float(value) for value in current)
    mean = (current + previous) / SQRT2
    if model == "M":
        return tuple(float(value) for value in mean)
    if model == "O":
        difference = (current - previous) / SQRT2
        return tuple(float(value) for value in mean) + tuple(float(value) for value in difference)
    raise Card3Error(f"unknown model: {model}")


def triple_catalog(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Metadata-only triple rows from raw indices/availability; no moments."""
    donor_count = len(donors)
    if donor_count == 0:
        return {"status": "no_source_donor", "D": 0, "R": {}, "records": [], "rows": [], "triple_row_count": 0}
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    record_counts: dict[str, int] = {}
    for donor in sorted(donors, key=lambda value: int(value)):
        donor_records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_counts[donor] = len(donor_records)
        record_weight = 1.0 / (donor_count * len(donor_records))
        for record in donor_records:
            states = traces[(str(record), neuron)]
            length = len(states)
            if length < 3:
                raise Card3Error(f"record has fewer than three states: {record}")
            triple_count = length - 2
            triple_weight = record_weight / triple_count
            for j in range(1, length - 1):
                rows.append(
                    {
                        "donor": donor,
                        "record_id": str(record),
                        "j": j,
                        "previous_raw": _vec(states[j - 1]),
                        "current_raw": _vec(states[j]),
                        "target_raw": _vec(states[j + 1]),
                        "weight": triple_weight,
                    }
                )
            records.append(
                {
                    "donor": donor,
                    "record_id": str(record),
                    "L": length,
                    "triple_count": triple_count,
                    "record_weight": record_weight,
                    "triple_weight": triple_weight,
                }
            )
    total_weight = sum(row["weight"] for row in rows)
    if abs(total_weight - 1.0) > WEIGHT_TOLERANCE:
        raise Card3Error(f"triple weights do not sum to one: {total_weight}")
    return {
        "status": "ok",
        "D": donor_count,
        "R": record_counts,
        "records": records,
        "rows": rows,
        "triple_row_count": len(rows),
        "triple_weight_sum": float(total_weight),
        "metadata_only": True,
    }


def triple_source(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Source rows plus source-only distinct-block moments; never target moments."""
    catalog = triple_catalog(donors, neuron, traces)
    if catalog["status"] != "ok":
        return catalog
    basis = card1.build_source_basis(donors, neuron, traces, min_states=3)
    if basis["status"] != "ok":
        return {**catalog, "status": basis["status"], "moments": basis["moments"]}
    if basis["D"] != catalog["D"] or basis["R"] != catalog["R"]:
        raise Card3Error("source moment and triple catalog D/R disagree")
    return {
        **catalog,
        "moments": basis["moments"],
        "samples": basis["samples"],
        "sample_weights": basis["sample_weights"],
        "block_weight_sum": basis["block_weight_sum"],
        "metadata_only": False,
    }


def fit_generic_ridge(
    x_rows: Sequence[Sequence[float]],
    y_rows: Sequence[Sequence[float]],
    weights: Sequence[float],
    lam: float,
) -> dict[str, Any]:
    """Y=b+A X for 3 or 6 inputs; lambda*||A||_F^2, b unpenalized, no extra L2."""
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (3, 6) or y.shape != (x.shape[0], 3) or w.shape != (x.shape[0],):
        return {"status": "invalid_affine_input", "lambda": float(lam), "n_rows": int(x.shape[0]) if x.ndim else 0, "b": None, "A": None, "rank": None}
    if x.shape[0] == 0 or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w <= 0):
        return {"status": "nonfinite_or_empty_affine_input", "lambda": float(lam), "n_rows": int(x.shape[0]), "b": None, "A": None, "rank": None}
    dimension = x.shape[1]
    design = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
    sqrt_w = np.sqrt(w)
    penalty = np.zeros((dimension, dimension + 1), dtype=np.float64)
    penalty[:, 1:] = np.eye(dimension, dtype=np.float64)
    augmented_design = np.vstack([design * sqrt_w[:, None], math.sqrt(float(lam)) * penalty])
    augmented_response = np.vstack([y * sqrt_w[:, None], np.zeros((dimension, 3), dtype=np.float64)])
    try:
        solution, _, _, _ = np.linalg.lstsq(augmented_design, augmented_response, rcond=None)
        rank = int(np.linalg.matrix_rank(augmented_design))
    except np.linalg.LinAlgError:
        return {"status": "svd_failure", "lambda": float(lam), "n_rows": int(x.shape[0]), "b": None, "A": None, "rank": None}
    if rank != dimension + 1 or not np.isfinite(solution).all():
        return {"status": "rank_deficient", "lambda": float(lam), "n_rows": int(x.shape[0]), "b": None, "A": None, "rank": rank}
    return {
        "status": "ok",
        "lambda": float(lam),
        "n_rows": int(x.shape[0]),
        "b": tuple(float(value) for value in solution[0]),
        "A": tuple(tuple(float(value) for value in row) for row in solution[1:].T),
        "B": tuple(tuple(float(value) for value in row) for row in solution),
        "rank": rank,
        "input_dimension": dimension,
    }


def predict_generic(fit: Mapping[str, Any], z: Sequence[float]) -> tuple[float, float, float] | None:
    if fit.get("status") != "ok" or fit.get("b") is None or fit.get("A") is None:
        return None
    value = np.asarray(fit["b"], dtype=np.float64) + np.asarray(fit["A"], dtype=np.float64) @ np.asarray(z, dtype=np.float64)
    if not np.isfinite(value).all():
        return None
    return tuple(float(component) for component in value)


def fit_model(rows: Sequence[Mapping[str, Any]], moments: Mapping[str, Any], model: str, lam: float) -> dict[str, Any]:
    if moments.get("status") != "ok":
        return {"status": "moments_invalid", "lambda": float(lam), "n_rows": 0, "b": None, "A": None, "rank": None}
    x_rows = [features(row, moments, model) for row in rows]
    y_rows = [_standardize(row["target_raw"], moments) for row in rows]
    weights = [float(row["weight"]) for row in rows]
    return fit_generic_ridge(x_rows, y_rows, weights, lam)


def inner_cv_model(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    model: str,
) -> dict[str, Any]:
    active = sorted(donors, key=lambda value: int(value))
    if len(active) < 2:
        return {
            "status": "tuning_unsupported",
            "reason": "fewer_than_two_validation_animals",
            "active_animals": active,
            "animal_losses": {},
            "mean_loss": {repr(lam): None for lam in LAMBDA_GRID},
            "selected_lambda": None,
            "selected_cv_loss": None,
            "failures": [],
        }
    animal_losses: dict[str, dict[str, float | None]] = {donor: {} for donor in active}
    failures: list[dict[str, Any]] = []
    for validation in active:
        training = {donor: records for donor, records in donors.items() if donor != validation}
        source = triple_source(training, neuron, traces)
        moments = source.get("moments", {"status": source["status"], "mean": None, "scale": None})
        validation_catalog = triple_catalog({validation: donors[validation]}, neuron, traces)
        validation_rows = validation_catalog["rows"] if validation_catalog["status"] == "ok" else []
        for lam in LAMBDA_GRID:
            key = repr(float(lam))
            if moments.get("status") != "ok" or source["status"] != "ok" or not source["rows"] or not validation_rows:
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": f"moments_{moments.get('status')}" if moments.get("status") != "ok" else "no_rows"})
                continue
            fit = fit_model(source["rows"], moments, model, lam)
            if fit.get("status") != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": fit.get("status")})
                continue
            total = 0.0
            defined = True
            for row in validation_rows:
                prediction = predict_generic(fit, features(row, moments, model))
                if prediction is None:
                    defined = False
                    break
                target = _standardize(row["target_raw"], moments)
                total += float(row["weight"]) * old_run._component_mse(prediction, target)
            animal_losses[validation][key] = float(total) if defined else None
            if not defined:
                failures.append({"animal": validation, "lambda": float(lam), "reason": "nonfinite_prediction"})
    mean_loss: dict[str, float | None] = {}
    for lam in LAMBDA_GRID:
        key = repr(float(lam))
        values = [animal_losses[animal][key] for animal in active]
        mean_loss[key] = None if any(value is None for value in values) else float(sum(values) / len(values))
    selected, best = core.choose_lambda(mean_loss)
    if selected is None:
        return {
            "status": "tuning_unsupported",
            "reason": "common_inner_comparison_impossible",
            "active_animals": active,
            "animal_losses": animal_losses,
            "mean_loss": mean_loss,
            "selected_lambda": None,
            "selected_cv_loss": None,
            "failures": failures[:20],
        }
    return {
        "status": "selected",
        "active_animals": active,
        "animal_losses": animal_losses,
        "mean_loss": mean_loss,
        "selected_lambda": float(selected),
        "selected_cv_loss": float(best),
        "failures": failures[:20],
    }


def source_target_mean(source: Mapping[str, Any], moments: Mapping[str, Any]) -> tuple[float, float, float] | None:
    rows = source["rows"]
    if not rows:
        return None
    total = 0.0
    mean = np.zeros(3, dtype=np.float64)
    for row in rows:
        weight = float(row["weight"])
        total += weight
        mean += weight * np.asarray(_standardize(row["target_raw"], moments), dtype=np.float64)
    if total <= 0:
        return None
    return tuple(float(value) for value in mean / total)


def score_unit(unit: Mapping[str, Any], context: card1.Context, donors: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    old_fold = context.old_folds[str(unit["target_unit_id"])]
    source = triple_source(donors, str(unit["neuron"]), context.traces)
    if source["status"] != "ok":
        raise Card3Error(f"source triple build failed for {unit['target_unit_id']}")
    moments = source["moments"]
    old_moments = (old_fold.get("source") or {}).get("moments")
    if not old_moments or old_moments.get("status") != "ok":
        raise Card3Error(f"accepted card3 moments unavailable for {unit['target_unit_id']}")
    moments_diff = card1._moments_difference(moments, old_moments)
    if moments_diff > MOMENT_TOLERANCE:
        raise Card3Error(f"outer moments disagree with accepted card3 for {unit['target_unit_id']}: {moments_diff}")
    cv = {model: inner_cv_model(donors, str(unit["neuron"]), context.traces, model) for model in MODELS}
    for model in MODELS:
        if cv[model]["status"] != "selected":
            raise Card3Error(f"{model} tuning unsupported for {unit['target_unit_id']}: {cv[model]['reason']}")
    fits = {model: fit_model(source["rows"], moments, model, float(cv[model]["selected_lambda"])) for model in MODELS}
    for model in MODELS:
        if fits[model].get("status") != "ok":
            raise Card3Error(f"{model} outer fit failed for {unit['target_unit_id']}: {fits[model].get('status')}")
    target_catalog = triple_catalog({str(unit["animal"]): tuple(unit.get("present_record_ids") or [])}, str(unit["neuron"]), context.traces)
    target_rows = target_catalog["rows"] if target_catalog["status"] == "ok" else []
    if not target_rows:
        raise Card3Error(f"target triple catalog empty for {unit['target_unit_id']}")
    source_mean = source_target_mean(source, moments)
    if source_mean is None:
        raise Card3Error(f"source target mean undefined for {unit['target_unit_id']}")
    pair_rows: list[dict[str, Any]] = []
    per_record: dict[str, dict[str, list[float]]] = {}
    for row in target_rows:
        input_z = {model: features(row, moments, model) for model in MODELS}
        target_z = _standardize(row["target_raw"], moments)
        predictions = {model: predict_generic(fits[model], input_z[model]) for model in MODELS}
        if any(predictions[model] is None for model in MODELS):
            raise Card3Error(f"nonfinite triple prediction for {unit['target_unit_id']}")
        persistence = input_z["C"]
        losses = {model: old_run._component_mse(predictions[model], target_z) for model in MODELS}
        losses["persistence"] = old_run._component_mse(persistence, target_z)
        losses["source_mean"] = old_run._component_mse(source_mean, target_z)
        losses["delta_OC"] = losses["O"] - losses["C"]
        losses["delta_OM"] = losses["O"] - losses["M"]
        record_id = str(row["record_id"])
        for name, value in losses.items():
            per_record.setdefault(record_id, {}).setdefault(name, []).append(float(value))
        pair_rows.append(
            {
                "record_id": record_id,
                "j": int(row["j"]),
                "previous_state": f"record={record_id}|neuron={unit['neuron']}|state={int(row['j']) - 1}",
                "current_state": f"record={record_id}|neuron={unit['neuron']}|state={int(row['j'])}",
                "next_state": f"record={record_id}|neuron={unit['neuron']}|state={int(row['j']) + 1}",
                "input_z": {model: list(input_z[model]) for model in MODELS},
                "target_z": list(target_z),
                "predictions": {**{model: list(predictions[model]) for model in MODELS}, "persistence": list(persistence), "source_mean": list(source_mean)},
                "losses": {name: float(value) for name, value in losses.items()},
            }
        )
    unit_values: dict[str, Any] = {}
    for name in ("C", "M", "O", "persistence", "source_mean", "delta_OC", "delta_OM"):
        record_means = [sum(per_record[record][name]) / len(per_record[record][name]) for record in per_record]
        unit_values[name] = float(sum(record_means) / len(record_means)) if record_means else None
    old_h2 = (old_fold.get("h2_unit") or {}).get("h2_source_mean")
    if old_h2 is None:
        raise Card3Error(f"accepted card3 h2 source mean unavailable for {unit['target_unit_id']}")
    source_mean_match_diff = abs(float(unit_values["source_mean"]) - float(old_h2))
    if source_mean_match_diff > MOMENT_TOLERANCE:
        raise Card3Error(f"triple source mean disagrees with accepted h2 source mean for {unit['target_unit_id']}: {source_mean_match_diff}")
    return {
        "status": "scored",
        "reason": None,
        "source": {
            "D_s": source["D"],
            "R_a": source["R"],
            "records": source["records"],
            "triple_row_count": source["triple_row_count"],
            "triple_weight_sum": source["triple_weight_sum"],
            "block_weight_sum": source["block_weight_sum"],
            "moments": moments,
            "moments_max_abs_diff_vs_accepted_card3": moments_diff,
            "cv": cv,
            "outer_fit": {model: {"lambda": fits[model]["lambda"], "A": fits[model]["A"], "b": fits[model]["b"], "B": fits[model].get("B"), "rank": fits[model]["rank"], "n_rows": fits[model]["n_rows"], "status": fits[model]["status"], "input_dimension": fits[model]["input_dimension"]} for model in MODELS},
            "source_target_mean_z": list(source_mean),
        },
        "target_triples": pair_rows,
        "unit_values": unit_values,
        "intercept_abs_max": {model: max(abs(float(value)) for value in fits[model]["b"]) for model in MODELS},
        "source_mean_vs_accepted_h2_max_abs_diff": float(source_mean_match_diff),
    }


def run_card3(phase: str, context: card1.Context | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if phase not in ("smoke", "full"):
        raise Card3Error(f"unknown phase: {phase}")
    ctx = context or card1.load_context()
    unit_rows = sorted(ctx.card3["unit_rows"], key=lambda row: (int(row["animal"]), int(row["AN"]), str(row["neuron"])))
    selected = unit_rows if phase == "full" else [unit for unit in unit_rows if str(unit["animal"]) in card1.SMOKE_ANIMALS]
    folds: list[dict[str, Any]] = []
    moments_diffs: list[float] = []
    intercepts: dict[str, list[float]] = {model: [] for model in MODELS}
    source_mean_diffs: list[float] = []
    for unit in selected:
        old_fold = ctx.old_folds[str(unit["target_unit_id"])]
        base = {
            "target_unit_id": str(unit["target_unit_id"]),
            "animal": str(unit["animal"]),
            "AN": int(unit["AN"]),
            "neuron": str(unit["neuron"]),
            "expected_record_ids": [str(value) for value in old_fold["expected_record_ids"]],
            "present_record_ids": [str(value) for value in unit.get("present_record_ids") or []],
        }
        if str(unit["status"]) != "scored":
            folds.append(base | {"status": str(unit["status"]), "reason": "no_present_record", "source": None, "target_triples": [], "unit_values": {}})
            continue
        donors = card1.donor_records(ctx, unit)
        if not donors:
            folds.append(base | {"status": "unsupported_no_source_donor", "reason": "same_stratum_available_record_donors_empty", "source": None, "target_triples": [], "unit_values": {}})
            continue
        try:
            scored = score_unit(unit, ctx, donors)
        except Card3Error as error:
            folds.append(base | {"status": "unsupported_card3", "reason": str(error), "source": None, "target_triples": [], "unit_values": {}})
            continue
        moments_diffs.append(float(scored["source"]["moments_max_abs_diff_vs_accepted_card3"]))
        source_mean_diffs.append(float(scored["source_mean_vs_accepted_h2_max_abs_diff"]))
        for model in MODELS:
            intercepts[model].append(float(scored["intercept_abs_max"][model]))
        folds.append(base | scored)
    fields = ("C", "M", "O", "persistence", "source_mean", "delta_OC", "delta_OM")
    unit_field_rows, animal_rows, stratum_rows, summary, record_slots = card1.summarize_folds(folds, ctx, phase, "O", fields=fields)
    coverage = summary["coverage"]
    coverage.pop("target_h1_pairs", None)
    coverage.pop("source_pair_rows", None)
    coverage["target_triple_rows"] = sum(len(fold.get("target_triples") or []) for fold in folds)
    coverage["source_triple_rows"] = sum(int((fold.get("source") or {}).get("triple_row_count") or 0) for fold in folds)
    summary["lambda_counts"] = {
        model: {
            repr(float(lam)): sum(
                1
                for fold in folds
                if (((fold.get("source") or {}).get("cv") or {}).get(model) or {}).get("selected_lambda") == lam
            )
            for lam in LAMBDA_GRID
        }
        for model in MODELS
    }
    metrics = summary["metrics"]
    delta_oc = metrics["delta_OC"]["mean"]
    delta_om = metrics["delta_OM"]["mean"]
    if delta_oc is None or delta_om is None:
        branch = "undefined_contrast"
    elif delta_oc < 0 and delta_om < 0:
        branch = "both_deltas_negative_ordered_history_increment"
    elif delta_om < 0 and delta_oc >= 0:
        branch = "O_better_M_not_C"
    elif delta_oc < 0 and delta_om >= 0:
        branch = "O_better_C_not_M"
    else:
        branch = "no_descriptive_ordered_history_increment"
    summary["checks"] = {
        "max_abs_outer_moments_diff_vs_accepted_card3": max(moments_diffs) if moments_diffs else None,
        "max_abs_intercept_C": max(intercepts["C"]) if intercepts["C"] else None,
        "max_abs_intercept_M": max(intercepts["M"]) if intercepts["M"] else None,
        "max_abs_intercept_O": max(intercepts["O"]) if intercepts["O"] else None,
        "max_abs_source_mean_vs_accepted_h2": max(source_mean_diffs) if source_mean_diffs else None,
        "expected_triple_rows_across_65_traces": EXPECTED_TRIPLE_ROWS,
        "computed_triple_rows_across_65_traces": sum(max(0, len(states) - 2) for states in ctx.traces.values()),
        "expected_target_triple_rows_full_cohort": EXPECTED_TRIPLE_ROWS,
        "coordinate_contract": "standardize each raw past state with training moments, then M/D",
        "protocol_sha256": card1.PROTOCOL_SHA256,
        "design_sha256": card1.DESIGN_SHA256,
    }
    summary["interpretation_branch"] = branch
    summary["paired_coverage"] = {
        "delta_OC_units": sum(1 for row in unit_field_rows if row.get("delta_OC") is not None),
        "delta_OM_units": sum(1 for row in unit_field_rows if row.get("delta_OM") is not None),
        "C_M_O_units": sum(1 for row in unit_field_rows if all(row.get(model) is not None for model in MODELS)),
    }
    result = {
        "schema": "toyoshima_temporal_order_round_card3_results_v1",
        "phase": phase,
        "protocol_sha256": card1.PROTOCOL_SHA256,
        "design_sha256": card1.DESIGN_SHA256,
        "model": "triple-mask C=z_curr; M=(z_curr+z_prev)/sqrt2; O=[M,(z_curr-z_prev)/sqrt2]; each own-lambda and refit; output z_next",
        "coordinate_contract": "each raw past state is standardized with the applicable source/inner-training moments before M/D construction; target rows never compute their own moments",
        "folds": folds,
        "unit_rows": unit_field_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "record_slots": record_slots,
        "summary": summary,
        "interpretation_limits": [
            "C/M/O are refit and CV-selected on exactly the 100 triple rows; old 165-row T1 and old h2 T2 are not substitutes for C.",
            "Persistence is z_curr and source mean is the source-only weighted triple-target mean on the same 100 targets; neither is reused from old h2.",
            "100 triple rows are exported rows, not independent N; records are nested in animals.",
            "Only both animal-equal group-mean contrasts negative supports an ordered-history predictive increment under this operationalization; it is not causal/mechanistic PASS.",
            "No p-values, confidence intervals, bootstrap, equivalence test, or permutation significance test.",
        ],
    }
    return result, {"moments_diffs": moments_diffs, "intercepts": intercepts, "source_mean_diffs": source_mean_diffs}

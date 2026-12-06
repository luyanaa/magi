"""Card 1: early-only fixed affine operator to relative-final target transfer.

The early model T_E uses only source S0->S1 rows for its moments, inner CV,
lambda and coefficients. T_L uses only source final transitions in the same
early-only coordinates. No target animal state enters any source computation.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

from experiments.toyoshima_predictive_state_round import core
from experiments.toyoshima_operator_transport_round import transport_core as tc

FIELDS = (
    "TE_early",
    "P_early",
    "ME_early",
    "TE_final",
    "TL_final",
    "P_final",
    "ME_final",
    "ML_final",
    "delta_late",
    "gamma_vs_persistence",
    "TE_final_minus_P_final",
    "TE_final_minus_ME_final",
    "TE_final_minus_ML_final",
    "TE_final_minus_TE_early",
)
CONTRAST_FIELDS = FIELDS[8:]
MODEL_DESCRIPTION = (
    "Early-only affine T_E (S0->S1 source fit, early-only moments/lambda) scored on target early and "
    "relative-final transitions; same-coordinate final-only T_L; persistence P and source constants M_E/M_L."
)


def _base(unit: Mapping[str, Any], context: tc.Context) -> dict[str, Any]:
    animal = str(unit["animal"])
    anesthesia = int(unit["AN"])
    neuron = str(unit["neuron"])
    expected = list(context.cohort_records[(animal, anesthesia)])
    present = list(tc.target_records(context, unit))
    return {
        "target_unit_id": str(unit["target_unit_id"]),
        "animal": animal,
        "AN": anesthesia,
        "neuron": neuron,
        "accepted_status": str(unit["status"]),
        "expected_record_ids": expected,
        "present_record_ids": present,
        "missing_record_ids": [record for record in expected if record not in present],
    }


def _unsupported(base: Mapping[str, Any], status: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        **base,
        "status": status,
        "reason": reason,
        "source": None,
        "target_rows": [],
        "unit_values": {},
        **extra,
    }


def _target_rows(
    base: Mapping[str, Any],
    context: tc.Context,
    moments: Mapping[str, Any],
    fit_early: Mapping[str, Any],
    fit_final: Mapping[str, Any],
    mean_early: Sequence[float],
    mean_final: Sequence[float],
) -> list[dict[str, Any]]:
    records = tuple(str(value) for value in base["present_record_ids"])
    if not records:
        raise tc.TransportError("no target records")
    row_weight = 1.0 / len(records)
    rows: list[dict[str, Any]] = []
    for record_id in records:
        early = tc.trace_row(record_id, str(base["neuron"]), context.traces, "early")
        final = tc.trace_row(record_id, str(base["neuron"]), context.traces, "final")
        early_input_z = tc.normalize(early["input_raw"], moments)
        early_target_z = tc.normalize(early["target_raw"], moments)
        final_input_z = tc.normalize(final["input_raw"], moments)
        final_target_z = tc.normalize(final["target_raw"], moments)
        for values in (early_input_z, early_target_z, final_input_z, final_target_z):
            if not all(math.isfinite(float(value)) for value in values):
                raise tc.TransportError(f"nonfinite target state for {base['target_unit_id']} record {record_id}")
        te_early = core.affine_predict(fit_early, early_input_z)
        te_final = core.affine_predict(fit_early, final_input_z)
        tl_final = core.affine_predict(fit_final, final_input_z)
        if te_early is None or te_final is None or tl_final is None:
            raise tc.TransportError(f"nonfinite affine prediction for {base['target_unit_id']} record {record_id}")
        early_predictions = {
            "TE_early": te_early,
            "P_early": early_input_z,
            "ME_early": tuple(mean_early),
        }
        final_predictions = {
            "TE_final": te_final,
            "TL_final": tl_final,
            "P_final": final_input_z,
            "ME_final": tuple(mean_early),
            "ML_final": tuple(mean_final),
        }
        early_losses = {name: float(tc.mse3(prediction, early_target_z)) for name, prediction in early_predictions.items()}
        final_losses = {name: float(tc.mse3(prediction, final_target_z)) for name, prediction in final_predictions.items()}
        final_losses["delta_late"] = final_losses["TE_final"] - final_losses["TL_final"]
        final_losses["gamma_vs_persistence"] = (
            final_losses["TE_final"] - final_losses["P_final"]
        ) - (early_losses["TE_early"] - early_losses["P_early"])
        final_losses["TE_final_minus_P_final"] = final_losses["TE_final"] - final_losses["P_final"]
        final_losses["TE_final_minus_ME_final"] = final_losses["TE_final"] - final_losses["ME_final"]
        final_losses["TE_final_minus_ML_final"] = final_losses["TE_final"] - final_losses["ML_final"]
        final_losses["TE_final_minus_TE_early"] = final_losses["TE_final"] - early_losses["TE_early"]
        if not all(math.isfinite(float(value)) for value in list(early_losses.values()) + list(final_losses.values())):
            raise tc.TransportError(f"nonfinite target loss for {base['target_unit_id']} record {record_id}")
        rows.append(
            {
                **early,
                "target_unit_id": base["target_unit_id"],
                "phase": "early",
                "weight": float(row_weight),
                "input_z": list(early_input_z),
                "target_z": list(early_target_z),
                "predictions": {name: list(value) for name, value in early_predictions.items()},
                "losses": early_losses,
            }
        )
        rows.append(
            {
                **final,
                "target_unit_id": base["target_unit_id"],
                "phase": "final",
                "weight": float(row_weight),
                "input_z": list(final_input_z),
                "target_z": list(final_target_z),
                "predictions": {name: list(value) for name, value in final_predictions.items()},
                "losses": final_losses,
            }
        )
    return rows


def _unit_values(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    by_phase: dict[str, list[Mapping[str, Any]]] = {"early": [], "final": []}
    for row in rows:
        by_phase[str(row["phase"])].append(row)
    for field in ("TE_early", "P_early", "ME_early"):
        phase_rows = by_phase["early"]
        values[field] = float(sum(float(row["losses"][field]) for row in phase_rows) / len(phase_rows)) if phase_rows else None
    final_rows = by_phase["final"]
    for field in ("TE_final", "TL_final", "P_final", "ME_final", "ML_final") + CONTRAST_FIELDS:
        values[field] = float(sum(float(row["losses"][field]) for row in final_rows) / len(final_rows)) if final_rows else None
    return values


def run_unit(unit: Mapping[str, Any], context: tc.Context) -> dict[str, Any]:
    base = _base(unit, context)
    if not base["present_record_ids"]:
        return _unsupported(base, "unsupported_no_present_record", "no_present_target_trace")
    donors = tc.donor_records(context, unit)
    if not donors:
        return _unsupported(base, "unsupported_no_source_donor", "same_stratum_donor_pool_empty", donors={})
    moments = tc.source_early_moments(donors, str(base["neuron"]), context.traces)
    if moments.get("status") != "ok":
        return _unsupported(base, "unsupported_moments", f"early_moments_{moments.get('status')}", donors=donors, moments=moments)
    cv_early = tc.inner_cv(donors, str(base["neuron"]), context.traces, "early")
    if cv_early.get("status") != "selected":
        return _unsupported(base, "unsupported_tuning_early", str(cv_early.get("reason")), donors=donors, moments=moments, cv_early=cv_early)
    cv_final = tc.inner_cv(donors, str(base["neuron"]), context.traces, "final")
    if cv_final.get("status") != "selected":
        return _unsupported(base, "unsupported_tuning_final", str(cv_final.get("reason")), donors=donors, moments=moments, cv_early=cv_early, cv_final=cv_final)
    early_rows = tc.source_rows(donors, str(base["neuron"]), context.traces, "early")
    final_rows = tc.source_rows(donors, str(base["neuron"]), context.traces, "final")
    fit_early = tc.fit_rows(early_rows, moments, float(cv_early["selected_lambda"]))
    fit_final = tc.fit_rows(final_rows, moments, float(cv_final["selected_lambda"]))
    if fit_early.get("status") != "ok":
        return _unsupported(base, "unsupported_outer_fit_early", str(fit_early.get("status")), donors=donors, moments=moments, cv_early=cv_early, cv_final=cv_final, source_early_rows=early_rows, source_final_rows=final_rows, outer_fit_early=fit_early)
    if fit_final.get("status") != "ok":
        return _unsupported(base, "unsupported_outer_fit_final", str(fit_final.get("status")), donors=donors, moments=moments, cv_early=cv_early, cv_final=cv_final, source_early_rows=early_rows, source_final_rows=final_rows, outer_fit_early=fit_early, outer_fit_final=fit_final)
    mean_early = tc.source_constant_mean(donors, str(base["neuron"]), context.traces, "early", moments)
    mean_final = tc.source_constant_mean(donors, str(base["neuron"]), context.traces, "final", moments)
    if mean_early.get("status") != "ok" or mean_final.get("status") != "ok":
        return _unsupported(base, "unsupported_baseline", "source_constant_mean_unavailable", donors=donors, moments=moments, cv_early=cv_early, cv_final=cv_final, source_early_rows=early_rows, source_final_rows=final_rows, outer_fit_early=fit_early, outer_fit_final=fit_final, mean_early=mean_early, mean_final=mean_final)
    try:
        target_rows = _target_rows(base, context, moments, fit_early, fit_final, mean_early["mean"], mean_final["mean"])
    except tc.TransportError as error:
        return _unsupported(base, "unsupported_target_scoring", str(error), donors=donors, moments=moments, cv_early=cv_early, cv_final=cv_final, source_early_rows=early_rows, source_final_rows=final_rows, outer_fit_early=fit_early, outer_fit_final=fit_final)
    values = _unit_values(target_rows)
    return {
        **base,
        "status": "scored",
        "reason": None,
        "source": {
            "D_s": moments["D_s"],
            "R_a": moments["R_a"],
            "records": moments["records"],
            "moments": moments,
            "early_rows": early_rows,
            "final_rows": final_rows,
            "early_row_count": len(early_rows),
            "final_row_count": len(final_rows),
            "early_weight_sum": float(sum(row["weight"] for row in early_rows)),
            "final_weight_sum": float(sum(row["weight"] for row in final_rows)),
            "cv_early": cv_early,
            "cv_final": cv_final,
            "outer_fit_early": fit_early,
            "outer_fit_final": fit_final,
            "constant_means": {"ME": mean_early, "ML": mean_final},
        },
        "target_rows": target_rows,
        "unit_values": values,
        "intercept_abs_max": {
            "TE": max(abs(float(value)) for value in fit_early["b"]),
            "TL": max(abs(float(value)) for value in fit_final["b"]),
        },
    }


def _unit_flat(fold: Mapping[str, Any]) -> dict[str, Any]:
    values = fold.get("unit_values") or {}
    row = {
        "target_unit_id": fold["target_unit_id"],
        "animal": fold["animal"],
        "AN": fold["AN"],
        "neuron": fold["neuron"],
        "status": fold["status"],
        "reason": fold.get("reason"),
        "accepted_status": fold.get("accepted_status"),
        "expected_record_count": len(fold.get("expected_record_ids") or []),
        "present_record_count": len(fold.get("present_record_ids") or []),
    }
    for field in FIELDS:
        row[field] = values.get(field)
    return row


def _animal_rows(context: tc.Context, unit_rows: Sequence[Mapping[str, Any]], phase_animals: Sequence[str]) -> list[dict[str, Any]]:
    animals = sorted({str(unit["animal"]) for unit in context.unit_rows}, key=int)
    phase = set(str(value) for value in phase_animals)
    values_by_field = {field: core.unit_animal_summary(unit_rows, field) for field in FIELDS}
    rows = []
    for animal in animals:
        animal_units = [row for row in unit_rows if str(row["animal"]) == animal]
        row = {
            "animal": animal,
            "phase_selected": animal in phase,
            "unit_slots": len(animal_units),
            "scored_units": sum(1 for item in animal_units if item["status"] == "scored"),
            "unsupported_units": sum(1 for item in animal_units if item["status"] != "scored"),
            "values": {field: values_by_field[field].get(animal) for field in FIELDS},
        }
        rows.append(row)
    return rows


def _stratum_rows(context: tc.Context, unit_rows: Sequence[Mapping[str, Any]], phase_animals: Sequence[str]) -> list[dict[str, Any]]:
    phase = set(str(value) for value in phase_animals)
    rows = []
    strata = sorted({(int(unit["AN"]), str(unit["neuron"])) for unit in context.unit_rows})
    for anesthesia, neuron in strata:
        frozen_units = [unit for unit in context.unit_rows if int(unit["AN"]) == anesthesia and str(unit["neuron"]) == neuron]
        executed = [row for row in unit_rows if int(row["AN"]) == anesthesia and str(row["neuron"]) == neuron]
        values = {}
        for field in FIELDS:
            defined = [float(row[field]) for row in executed if row.get(field) is not None]
            values[field] = float(sum(defined) / len(defined)) if defined else None
        rows.append(
            {
                "AN": anesthesia,
                "neuron": neuron,
                "frozen_units": len(frozen_units),
                "executed_units": len(executed),
                "scored_units": sum(1 for row in executed if row["status"] == "scored"),
                "unsupported_units": sum(1 for row in executed if row["status"] != "scored"),
                "phase_selected": any(str(unit["animal"]) in phase for unit in frozen_units),
                "values": values,
            }
        )
    return rows


def _coverage(folds: Sequence[Mapping[str, Any]], unit_rows: Sequence[Mapping[str, Any]], record_slots: Sequence[Mapping[str, Any]], phase_animals: Sequence[str], phase: str) -> dict[str, Any]:
    status_counts = Counter(str(fold["status"]) for fold in folds)
    phase_slots = [slot for slot in record_slots if slot["phase_selected"]]
    target_early = sum(1 for fold in folds for row in fold.get("target_rows") or [] if row["phase"] == "early")
    target_final = sum(1 for fold in folds for row in fold.get("target_rows") or [] if row["phase"] == "final")
    return {
        "phase": phase,
        "executed_unit_slots": len(folds),
        "frozen_unit_slots": len(unit_rows) if phase == "full" else 76,
        "status_counts": dict(sorted(status_counts.items())),
        "scored_units": status_counts.get("scored", 0),
        "unsupported_units": sum(count for status, count in status_counts.items() if status != "scored"),
        "target_animals": len(set(str(value) for value in phase_animals)),
        "all_animals": len({str(unit["animal"]) for unit in unit_rows}),
        "target_rows": {"early": target_early, "final": target_final},
        "record_slots": {
            "frozen": len(record_slots),
            "phase_selected": len(phase_slots),
            "phase_present": sum(1 for slot in phase_slots if slot["status"] == "present"),
            "phase_missing_label": sum(1 for slot in phase_slots if slot["status"] == "missing_label"),
            "frozen_present": sum(1 for slot in record_slots if slot["status"] == "present"),
            "frozen_missing_label": sum(1 for slot in record_slots if slot["status"] == "missing_label"),
        },
        "anesthesia_neuron_strata": len({(int(fold["AN"]), str(fold["neuron"])) for fold in folds}),
    }


def summarize(
    folds: Sequence[Mapping[str, Any]],
    context: tc.Context,
    phase: str,
    phase_animals: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    unit_rows = [_unit_flat(fold) for fold in folds]
    animal_rows = _animal_rows(context, unit_rows, phase_animals)
    stratum_rows = _stratum_rows(context, unit_rows, phase_animals)
    record_slots = tc.build_record_slots(context, phase_animals)
    coverage = _coverage(folds, unit_rows, record_slots, phase_animals, phase)
    animal_values = {field: {row["animal"]: row["values"][field] for row in animal_rows if row["values"][field] is not None} for field in FIELDS}
    metrics = {field: core.summarize_values(values) for field, values in animal_values.items()}
    lambda_counts = {
        "TE": dict(sorted(Counter(str(fold["source"]["cv_early"]["selected_lambda"]) for fold in folds if fold["status"] == "scored").items())),
        "TL": dict(sorted(Counter(str(fold["source"]["cv_final"]["selected_lambda"]) for fold in folds if fold["status"] == "scored").items())),
    }
    accepted_status_mismatches = [fold["target_unit_id"] for fold in folds if str(fold["accepted_status"]) != str(fold["status"]) and fold["status"] != "scored"] if phase == "full" else []
    source_weight_deviation = max(
        [abs(float(fold["source"]["early_weight_sum"]) - 1.0) for fold in folds if fold["status"] == "scored"]
        + [abs(float(fold["source"]["final_weight_sum"]) - 1.0) for fold in folds if fold["status"] == "scored"]
        + [0.0]
    )
    checks = {
        "executed_units": len(folds),
        "scored_units": coverage["scored_units"],
        "unsupported_units": coverage["unsupported_units"],
        "target_early_rows": coverage["target_rows"]["early"],
        "target_final_rows": coverage["target_rows"]["final"],
        "max_abs_source_weight_sum_deviation": float(source_weight_deviation),
        "early_moments_ok_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["moments"]["status"] == "ok"),
        "cv_early_selected_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["cv_early"]["status"] == "selected"),
        "cv_final_selected_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["cv_final"]["status"] == "selected"),
        "accepted_status_mismatches": accepted_status_mismatches,
        "protocol_sha256": tc.PROTOCOL_SHA256,
        "design_sha256": tc.DESIGN_SHA256,
    }
    summary = {
        "coverage": coverage,
        "status_counts": coverage["status_counts"],
        "lambda_counts": lambda_counts,
        "metrics": metrics,
        "checks": checks,
        "paired_coverage": {
            field: {
                "animals": len(animal_values[field]),
                "units": sum(1 for row in unit_rows if row.get(field) is not None),
            }
            for field in FIELDS
        },
    }
    return unit_rows, animal_rows, stratum_rows, record_slots, summary


def run_card1(phase: str, context: tc.Context | None = None) -> dict[str, Any]:
    if phase not in ("smoke", "full"):
        raise tc.TransportError(f"unknown phase: {phase}")
    ctx = context or tc.load_context()
    if phase == "smoke":
        selected = [unit for unit in ctx.unit_rows if str(unit["animal"]) in tc.SMOKE_ANIMALS]
        phase_animals = sorted({str(unit["animal"]) for unit in selected}, key=int)
    else:
        selected = list(ctx.unit_rows)
        phase_animals = sorted({str(unit["animal"]) for unit in ctx.unit_rows}, key=int)
    folds = [run_unit(unit, ctx) for unit in selected]
    unit_rows, animal_rows, stratum_rows, record_slots, summary = summarize(folds, ctx, phase, phase_animals)
    return {
        "schema": "toyoshima_operator_transport_round_card1_results_v1",
        "phase": phase,
        "protocol_sha256": tc.PROTOCOL_SHA256,
        "design_sha256": tc.DESIGN_SHA256,
        "preflight_sha256": tc.PREFLIGHT_SHA256,
        "model": MODEL_DESCRIPTION,
        "fields": list(FIELDS),
        "folds": folds,
        "unit_rows": unit_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "record_slots": record_slots,
        "summary": summary,
        "interpretation_limits": [
            "final means relative to each trace end, not a common absolute-clock late epoch.",
            "36 L=3 traces share S1 between early and final rows; 29 traces are disjoint but are not a subgroup analysis.",
            "T_E and T_L are two predeclared source-time training policies; their difference does not identify operator nonstationarity.",
            "M_E is an old-time constant mean; M_L is the time-matched final constant mean. T_E beating M_E but not M_L does not show late-state information beyond M_L.",
            "No p-values, confidence intervals, bootstrap, equivalence/significance tests, or result-driven cutoffs.",
            "Rows, states, records and transitions are repeated observations, not independent N; animals are the outer summary unit.",
        ],
    }

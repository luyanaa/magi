"""Card 2: reverse-time source learning, forward held-animal scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_temporal_order_round import card1

Card2Error = card1.Card1Error
LAMBDA_GRID = card1.LAMBDA_GRID
MOMENT_TOLERANCE = card1.MOMENT_TOLERANCE
WEIGHT_TOLERANCE = card1.WEIGHT_TOLERANCE
EXPECTED_REVERSE_SOURCE_ROWS = 165
EXPECTED_TARGET_H1_ROWS = 165


def build_reverse_population(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Reverse h1 source rows X=Z_(j+1), Y=Z_j over the same distinct-block domain."""
    base = card1.build_source_basis(donors, neuron, traces, min_states=2)
    if base["status"] != "ok":
        return base
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for record in base["records"]:
        states = traces[(str(record["record_id"]), neuron)]
        length = len(states)
        transition_weight = float(record["record_weight"]) / (length - 1)
        for j in range(length - 1):
            rows.append(
                {
                    "donor": record["donor"],
                    "record_id": str(record["record_id"]),
                    "j": j,
                    "input_raw": tuple(float(v) for v in states[j + 1]["raw"]),
                    "target_raw": tuple(float(v) for v in states[j]["raw"]),
                    "weight": transition_weight,
                }
            )
        records.append(
            {
                "donor": record["donor"],
                "record_id": str(record["record_id"]),
                "L": length,
                "transition_count": length - 1,
                "record_weight": float(record["record_weight"]),
                "transition_weight": transition_weight,
                "distinct_block_weight": float(record["distinct_block_weight"]),
            }
        )
    total_weight = sum(row["weight"] for row in rows)
    if abs(total_weight - 1.0) > WEIGHT_TOLERANCE:
        raise Card2Error(f"reverse source weights do not sum to one: {total_weight}")
    return {
        **base,
        "rows": rows,
        "records": records,
        "pair_row_count": len(rows),
        "pair_weight_sum": float(total_weight),
    }


def fit_reverse(population: Mapping[str, Any], moments: Mapping[str, Any], lam: float) -> dict[str, Any]:
    if moments.get("status") != "ok":
        return {"status": "moments_invalid", "lambda": float(lam), "n_rows": 0, "b": None, "A": None, "rank": None}
    x_rows = [old_run._normalize(row["input_raw"], moments["mean"], moments["scale"]) for row in population["rows"]]
    y_rows = [old_run._normalize(row["target_raw"], moments["mean"], moments["scale"]) for row in population["rows"]]
    weights = [float(row["weight"]) for row in population["rows"]]
    return core.fit_affine_ridge(x_rows, y_rows, weights, lam)


def inner_cv_reverse(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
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
        population = build_reverse_population(training, neuron, traces)
        moments = population.get("moments", {"status": population["status"], "mean": None, "scale": None})
        validation_rows = card1.forward_pairs(donors[validation], neuron, traces)
        for lam in LAMBDA_GRID:
            key = repr(float(lam))
            if moments.get("status") != "ok" or population["status"] != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": f"moments_{moments.get('status')}"})
                continue
            fit = fit_reverse(population, moments, lam)
            if fit.get("status") != "ok" or not validation_rows:
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": fit.get("status") if fit.get("status") != "ok" else "no_validation_rows"})
                continue
            total = 0.0
            defined = True
            for row in validation_rows:
                prediction = core.affine_predict(fit, old_run._normalize(row["input_raw"], moments["mean"], moments["scale"]))
                if prediction is None:
                    defined = False
                    break
                target = old_run._normalize(row["target_raw"], moments["mean"], moments["scale"])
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


def run_card2(phase: str, context: card1.Context | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if phase not in ("smoke", "full"):
        raise Card2Error(f"unknown phase: {phase}")
    ctx = context or card1.load_context()
    unit_rows = sorted(ctx.card3["unit_rows"], key=lambda row: (int(row["animal"]), int(row["AN"]), str(row["neuron"])))
    selected = [unit for unit in unit_rows if phase == "full" or str(unit["animal"]) in card1.SMOKE_ANIMALS]
    folds: list[dict[str, Any]] = []
    moments_diffs: list[float] = []
    intercept_abs: list[float] = []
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
            folds.append(base | {"status": str(unit["status"]), "reason": "no_present_record", "source": None, "target_pairs": [], "unit_values": {}})
            continue
        donors = card1.donor_records(ctx, unit)
        if not donors:
            folds.append(base | {"status": "unsupported_no_source_donor", "reason": "same_stratum_available_record_donors_empty", "source": None, "target_pairs": [], "unit_values": {}})
            continue
        population = build_reverse_population(donors, str(unit["neuron"]), ctx.traces)
        if population["status"] != "ok":
            folds.append(base | {"status": "unsupported_moments", "reason": population["status"], "source": {"D_s": population["D"], "R_a": population["R"]}, "target_pairs": [], "unit_values": {}})
            continue
        moments = population["moments"]
        old_moments = (old_fold.get("source") or {}).get("moments")
        if not old_moments or old_moments.get("status") != "ok":
            raise Card2Error(f"accepted card3 moments unavailable for {unit['target_unit_id']}")
        difference = card1._moments_difference(moments, old_moments)
        if difference > MOMENT_TOLERANCE:
            raise Card2Error(f"outer moments disagree with accepted card3 for {unit['target_unit_id']}: {difference}")
        moments_diffs.append(difference)
        cv = inner_cv_reverse(donors, str(unit["neuron"]), ctx.traces)
        if cv["status"] != "selected":
            folds.append(base | {"status": "unsupported_tuning", "reason": cv["reason"], "source": {"D_s": population["D"], "R_a": population["R"], "moments": moments, "cv": cv}, "target_pairs": [], "unit_values": {}})
            continue
        fit = fit_reverse(population, moments, float(cv["selected_lambda"]))
        if fit.get("status") != "ok":
            folds.append(base | {"status": "unsupported_outer_fit", "reason": str(fit.get("status")), "source": {"D_s": population["D"], "R_a": population["R"], "moments": moments, "cv": cv, "outer_fit": fit}, "target_pairs": [], "unit_values": {}})
            continue
        try:
            scored = card1.score_unit(unit, ctx, donors, population, moments, fit, cv, difference, model_name="R")
        except Card2Error as error:
            folds.append(base | {"status": "unsupported_target_scoring", "reason": str(error), "source": None, "target_pairs": [], "unit_values": {}})
            continue
        intercept_abs.append(float(scored["intercept_abs_max"]))
        folds.append(base | scored)
    unit_field_rows, animal_rows, stratum_rows, summary, record_slots = card1.summarize_folds(folds, ctx, phase, "R")
    summary["checks"] = {
        "max_abs_outer_moments_diff_vs_accepted_card3": max(moments_diffs) if moments_diffs else None,
        "max_abs_intercept_R": max(intercept_abs) if intercept_abs else None,
        "expected_reverse_source_rows_across_65_traces": EXPECTED_REVERSE_SOURCE_ROWS,
        "computed_reverse_source_rows_across_65_traces": sum(max(0, len(states) - 1) for states in ctx.traces.values()),
        "expected_target_h1_rows_full_cohort": EXPECTED_TARGET_H1_ROWS,
        "protocol_sha256": card1.PROTOCOL_SHA256,
        "design_sha256": card1.DESIGN_SHA256,
    }
    result = {
        "schema": "toyoshima_temporal_order_round_card2_results_v1",
        "phase": phase,
        "protocol_sha256": card1.PROTOCOL_SHA256,
        "design_sha256": card1.DESIGN_SHA256,
        "model": "reverse-time source map R: X=Z_(j+1), Y=Z_j; own-lambda selected on forward h1 validation; scored on forward h1 targets",
        "folds": folds,
        "unit_rows": unit_field_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "record_slots": record_slots,
        "summary": summary,
        "interpretation_limits": [
            "R is fitted on reversed source rows but scored on genuine forward held-animal h1 targets; target labels were not reversed.",
            "R applied to Z_j predicts a reverse predecessor; the comparison asks whether that reversed source map transfers to forward scoring.",
            "165 reverse source rows and 165 forward target rows are exported rows, not independent N.",
            "Reused T1/persistence/source-mean references are the accepted Card 3 values on the identical 165 h1 target rows; they were not refitted.",
            "No p-values, confidence intervals, bootstrap, equivalence test, or permutation significance test.",
            "Reverse transfer or no forward-specific advantage does not imply no dynamics; reversible processes can have matching forward and reverse maps.",
        ],
    }
    return result, {"moments_diffs": moments_diffs, "intercepts": intercept_abs}

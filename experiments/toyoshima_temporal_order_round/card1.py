"""Card 1: chronology-erased association predictor.

All ordered-distinct state pairs within each eligible source trace are used as
training rows.  The model is a 3-input x 3-output affine ridge map; its lambda
is selected by source-animal inner LOAO scored on genuine forward h1 rows.
This module reads only the accepted state cache, accepted Card 3 results, and
the pinned source plan.  It does not modify any old artifact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.toyoshima_predictive_state_round import core, run as old_run

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

PROTOCOL_REL = "experiments/toyoshima_temporal_order_round/protocol.json"
DESIGN_REL = "experiments/toyoshima_temporal_order_round/DESIGN.zh-CN.md"
PROTOCOL_SHA256 = "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2"
DESIGN_SHA256 = "912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5"

LITERAL_NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
SMOKE_ANIMALS = ("1", "15", "17", "23")
LAMBDA_GRID = core.LAMBDA_GRID
MOMENT_TOLERANCE = 1e-9
WEIGHT_TOLERANCE = 1e-12
EXPECTED_SOURCE_PAIR_ROWS = 618
EXPECTED_TARGET_H1_ROWS = 165


def model_field_names(model_name: str) -> tuple[str, ...]:
    return (
        model_name,
        "T1",
        "persistence",
        "source_mean",
        f"{model_name}_minus_T1",
        f"{model_name}_minus_persistence",
        f"{model_name}_minus_source_mean",
    )


class Card1Error(RuntimeError):
    pass


@dataclass(frozen=True)
class Context:
    protocol: Mapping[str, Any]
    cache: Mapping[str, Any]
    card3: Mapping[str, Any]
    plan: Mapping[str, Any]
    traces: Mapping[tuple[str, str], tuple[Mapping[str, Any], ...]]
    cohort_records: Mapping[tuple[str, int], tuple[str, ...]]
    old_folds: Mapping[str, Mapping[str, Any]]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _expected_sha(path: Path, expected: str, label: str) -> str:
    actual = core.sha256_file(path)
    if actual != expected:
        raise Card1Error(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def load_context() -> Context:
    protocol_path = ROOT / PROTOCOL_REL
    _expected_sha(protocol_path, PROTOCOL_SHA256, "protocol")
    _expected_sha(ROOT / DESIGN_REL, DESIGN_SHA256, "design")
    protocol = read_json(protocol_path)
    protocol_pins = core.verify_protocol_pins(protocol)

    prior_path = core.project_path(str(protocol["pinned_inputs"]["prior_protocol"]["path"]))
    prior = read_json(prior_path)
    prior_pins = core.verify_protocol_pins(prior)
    if prior_pins["source_plan"] != str(prior["pinned_inputs"]["source_plan"]["sha256"]):
        raise Card1Error("source_plan pin did not verify through the prior protocol")

    cache_path = core.project_path(str(protocol["pinned_inputs"]["frozen_card3_state_cache"]["path"]))
    card3_path = core.project_path(str(protocol["pinned_inputs"]["accepted_card3_results"]["path"]))
    cache = read_json(cache_path)
    card3 = read_json(card3_path)
    plan = read_json(core.project_path(str(prior["pinned_inputs"]["source_plan"]["path"])))
    if cache.get("schema") != "toyoshima_predictive_state_round_card3_state_cache_v1":
        raise Card1Error("unexpected state cache schema")

    traces: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for state in cache["states"]:
        if state.get("status") != "ready":
            continue
        key = (str(state["record_id"]), str(state["neuron"]))
        traces.setdefault(key, []).append(state)
    for key, values in traces.items():
        values.sort(key=lambda row: int(row["j"]))
        if [int(row["j"]) for row in values] != list(range(len(values))):
            raise Card1Error(f"non-contiguous state indices for trace {key}")

    cohort_records: dict[tuple[str, int], tuple[str, ...]] = {}
    for key, records in plan["cohort"]["expected_record_repeats_by_animal_an"].items():
        animal, anesthesia = key.split("|")
        cohort_records[(animal, int(anesthesia))] = tuple(str(value) for value in records)

    old_folds = {str(fold["target_unit_id"]): fold for fold in card3["folds"]}
    if len(old_folds) != 76:
        raise Card1Error(f"expected 76 accepted card3 folds, found {len(old_folds)}")
    return Context(
        protocol=protocol,
        cache=cache,
        card3=card3,
        plan=plan,
        traces={key: tuple(value) for key, value in traces.items()},
        cohort_records=cohort_records,
        old_folds=old_folds,
    )


def donor_records(context: Context, unit: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Same-AN, same-neuron donor animals with >=1 eligible present record."""
    animal = str(unit["animal"])
    anesthesia = int(unit["AN"])
    neuron = str(unit["neuron"])
    donors: dict[str, tuple[str, ...]] = {}
    for (candidate, candidate_an), records in context.cohort_records.items():
        if candidate_an != anesthesia or candidate == animal:
            continue
        available = [record for record in records if (record, neuron) in context.traces and len(context.traces[(record, neuron)]) >= 2]
        if available:
            donors[candidate] = tuple(sorted(available, key=lambda value: int(value)))
    return dict(sorted(donors.items(), key=lambda item: int(item[0])))


def forward_pairs(records: Sequence[str], neuron: str, traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Genuine forward h1 rows; records equal, transitions equal within record."""
    rows: list[dict[str, Any]] = []
    record_count = len(records)
    for record in records:
        states = traces[(str(record), neuron)]
        length = len(states)
        if length < 2:
            continue
        weight = 1.0 / (record_count * (length - 1))
        for j in range(length - 1):
            rows.append(
                {
                    "record_id": str(record),
                    "j": j,
                    "input_raw": tuple(float(v) for v in states[j]["raw"]),
                    "target_raw": tuple(float(v) for v in states[j + 1]["raw"]),
                    "weight": weight,
                }
            )
    return rows


def build_source_basis(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    min_states: int = 2,
) -> dict[str, Any]:
    """Distinct-block moments and record metadata shared by E, R, and triples."""
    donor_count = len(donors)
    if donor_count == 0:
        return {"status": "no_source_donor", "samples": [], "sample_weights": [], "records": [], "D": 0, "R": {}, "block_weight_sum": 0.0}
    samples: list[tuple[float, float, float]] = []
    sample_weights: list[float] = []
    records: list[dict[str, Any]] = []
    record_counts: dict[str, int] = {}
    for donor in sorted(donors, key=lambda value: int(value)):
        donor_records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_counts[donor] = len(donor_records)
        record_weight = 1.0 / (donor_count * len(donor_records))
        for record in donor_records:
            states = traces[(str(record), neuron)]
            length = len(states)
            if length < min_states:
                raise Card1Error(f"eligible record has fewer than {min_states} states: {record}")
            block_weight = record_weight / length
            for state in states:
                samples.append(tuple(float(v) for v in state["raw"]))
                sample_weights.append(block_weight)
            records.append(
                {
                    "donor": donor,
                    "record_id": str(record),
                    "L": length,
                    "pair_count": length * (length - 1),
                    "record_weight": record_weight,
                    "distinct_block_weight": block_weight,
                }
            )
    total_block_weight = sum(sample_weights)
    if abs(total_block_weight - 1.0) > WEIGHT_TOLERANCE:
        raise Card1Error(f"source block weights do not sum to one: {total_block_weight}")
    moments = core.weighted_state_moments(samples, sample_weights)
    return {
        "status": "ok" if moments["status"] == "ok" else "moments_invalid",
        "samples": samples,
        "sample_weights": sample_weights,
        "records": records,
        "D": donor_count,
        "R": record_counts,
        "moments": moments,
        "block_weight_sum": float(total_block_weight),
    }


def build_population(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """All ordered-distinct pairs and distinct-block moment samples."""
    basis = build_source_basis(donors, neuron, traces)
    if basis["status"] != "ok":
        return {**basis, "rows": [], "pair_row_count": 0, "pair_weight_sum": 0.0}
    rows: list[dict[str, Any]] = []
    for record in basis["records"]:
        states = traces[(str(record["record_id"]), neuron)]
        length = len(states)
        pair_weight = float(record["record_weight"]) / (length * (length - 1))
        for i in range(length):
            input_raw = tuple(float(v) for v in states[i]["raw"])
            for k in range(length):
                if i == k:
                    continue
                rows.append(
                    {
                        "donor": record["donor"],
                        "record_id": str(record["record_id"]),
                        "i": i,
                        "k": k,
                        "input_raw": input_raw,
                        "target_raw": tuple(float(v) for v in states[k]["raw"]),
                        "weight": pair_weight,
                    }
                )
    total_weight = sum(row["weight"] for row in rows)
    if abs(total_weight - 1.0) > WEIGHT_TOLERANCE:
        raise Card1Error(f"source pair weights do not sum to one: {total_weight}")
    return {
        **basis,
        "rows": rows,
        "pair_row_count": len(rows),
        "pair_weight_sum": float(total_weight),
    }


def fit_population(population: Mapping[str, Any], moments: Mapping[str, Any], lam: float) -> dict[str, Any]:
    if moments.get("status") != "ok":
        return {"status": "moments_invalid", "lambda": float(lam), "n_rows": 0, "b": None, "A": None, "rank": None}
    x_rows = [old_run._normalize(row["input_raw"], moments["mean"], moments["scale"]) for row in population["rows"]]
    y_rows = [old_run._normalize(row["target_raw"], moments["mean"], moments["scale"]) for row in population["rows"]]
    weights = [float(row["weight"]) for row in population["rows"]]
    return core.fit_affine_ridge(x_rows, y_rows, weights, lam)


def inner_cv(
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
        population = build_population(training, neuron, traces)
        moments = population.get("moments", {"status": population["status"], "mean": None, "scale": None})
        validation_rows = forward_pairs(donors[validation], neuron, traces)
        for lam in LAMBDA_GRID:
            key = repr(float(lam))
            if moments.get("status") != "ok" or population["status"] != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": f"moments_{moments.get('status')}"})
                continue
            fit = fit_population(population, moments, lam)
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


def _moments_difference(moments: Mapping[str, Any], reference: Mapping[str, Any]) -> float:
    if moments.get("status") != "ok" or reference.get("status") != "ok":
        raise Card1Error("cannot compare moments with a non-ok status")
    mean_diff = max(abs(float(a) - float(b)) for a, b in zip(moments["mean"], reference["mean"]))
    scale_diff = max(abs(float(a) - float(b)) for a, b in zip(moments["scale"], reference["scale"]))
    return float(max(mean_diff, scale_diff))


def score_unit(
    unit: Mapping[str, Any],
    context: Context,
    donors: Mapping[str, Sequence[str]],
    population: Mapping[str, Any],
    moments: Mapping[str, Any],
    fit: Mapping[str, Any],
    cv: Mapping[str, Any],
    moments_diff: float,
    model_name: str = "E",
) -> dict[str, Any]:
    old_fold = context.old_folds[str(unit["target_unit_id"])]
    old_h1 = [pair for pair in old_fold.get("target_pairs") or [] if int(pair["horizon"]) == 1]
    expected_pairs = int(old_fold["target_pair_counts"]["h1"])
    if len(old_h1) != expected_pairs:
        raise Card1Error(f"h1 pair count mismatch for {unit['target_unit_id']}: {len(old_h1)} != {expected_pairs}")
    pair_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    for pair in old_h1:
        prediction = core.affine_predict(fit, pair["input_z"])
        if prediction is None:
            raise Card1Error(f"nonfinite {model_name} prediction for {unit['target_unit_id']}")
        model_loss = old_run._component_mse(prediction, pair["target_z"])
        losses = {model_name: float(model_loss)}
        predictions = {model_name: list(prediction), "T1": pair["predictions"].get("T1"), "persistence": list(pair["input_z"]), "source_mean": pair["predictions"].get("source_mean")}
        for name in ("T1", "persistence", "source_mean"):
            value = pair["losses"].get(name)
            if value is None:
                raise Card1Error(f"missing reused reference loss {name} for {unit['target_unit_id']}")
            losses[name] = float(value)
        pair_rows.append(
            {
                "record_id": str(pair["record_id"]),
                "j": int(pair["j"]),
                "input_state": pair["input_state"],
                "target_state": pair["target_state"],
                "input_z": list(pair["input_z"]),
                "target_z": list(pair["target_z"]),
                "predictions": predictions,
                "losses": losses,
            }
        )
        model_rows.append({"record_id": str(pair["record_id"]), "losses": losses})
    model_field = old_run._aggregate_pair_field(model_rows, model_name)
    if model_field["loss"] is None:
        raise Card1Error(f"{model_name} unit aggregation undefined for {unit['target_unit_id']}")
    h1_unit = old_fold.get("h1_unit") or {}
    values = {model_name: float(model_field["loss"])}
    for name, key in (("T1", "h1_T1"), ("persistence", "h1_persistence"), ("source_mean", "h1_source_mean")):
        if h1_unit.get(key) is None:
            raise Card1Error(f"missing reused h1 unit field {key} for {unit['target_unit_id']}")
        values[name] = float(h1_unit[key])
    for name in ("T1", "persistence", "source_mean"):
        values[f"{model_name}_minus_{name}"] = values[model_name] - values[name]
    b_abs = max(abs(float(value)) for value in fit["b"])
    return {
        "status": "scored",
        "reason": None,
        "source": {
            "D_s": population["D"],
            "R_a": population["R"],
            "records": population["records"],
            "pair_row_count": population["pair_row_count"],
            "pair_weight_sum": population["pair_weight_sum"],
            "block_weight_sum": population["block_weight_sum"],
            "moments": moments,
            "moments_max_abs_diff_vs_accepted_card3": moments_diff,
            "cv": cv,
            "outer_fit": {"lambda": fit["lambda"], "A": fit["A"], "b": fit["b"], "B": fit.get("B"), "rank": fit["rank"], "n_rows": fit["n_rows"], "status": fit["status"]},
        },
        "target_pairs": pair_rows,
        "fields": {
            model_name: model_field,
            "T1": {"status": "reused", "loss": values["T1"]},
            "persistence": {"status": "reused", "loss": values["persistence"]},
            "source_mean": {"status": "reused", "loss": values["source_mean"]},
        },
        "unit_values": values,
        "intercept_abs_max": float(b_abs),
    }


def summarize_folds(
    folds: Sequence[Mapping[str, Any]],
    context: Context,
    phase: str,
    model_name: str,
    fields: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    fields = tuple(fields) if fields is not None else model_field_names(model_name)
    unit_field_rows: list[dict[str, Any]] = []
    for fold in folds:
        values = fold.get("unit_values") or {}
        unit_field_rows.append(
            {
                "target_unit_id": fold["target_unit_id"],
                "animal": fold["animal"],
                "AN": fold["AN"],
                "neuron": fold["neuron"],
                "status": fold["status"],
                **{name: values.get(name) for name in fields},
            }
        )
    animal_rows = []
    animal_values_by_field: dict[str, dict[str, float]] = {}
    for field in fields:
        animal_values_by_field[field] = core.unit_animal_summary(unit_field_rows, field)
    for animal in sorted({str(row["animal"]) for row in unit_field_rows}, key=lambda value: int(value)):
        animal_rows.append(
            {
                "animal": animal,
                "unit_slots": sum(1 for row in unit_field_rows if str(row["animal"]) == animal),
                "scored_units": sum(1 for row in unit_field_rows if str(row["animal"]) == animal and row["status"] == "scored"),
                **{field: animal_values_by_field[field].get(animal) for field in fields},
            }
        )
    stratum_rows = []
    for field in fields:
        for row in core.stratum_summary(unit_field_rows, field):
            stratum_rows.append({"field": field, **row})
    summary = {
        "coverage": {
            "phase": phase,
            "unit_slots": len(unit_field_rows),
            "scored_units": sum(1 for row in unit_field_rows if row["status"] == "scored"),
            "status_counts": {status: sum(1 for row in unit_field_rows if row["status"] == status) for status in sorted({row["status"] for row in unit_field_rows})},
            "animals": len({row["animal"] for row in unit_field_rows}),
            "anesthesia_neuron_strata": len({(row["AN"], row["neuron"]) for row in unit_field_rows}),
            "target_h1_pairs": sum(len(fold.get("target_pairs") or []) for fold in folds),
            "source_records": sum(len((fold.get("source") or {}).get("records") or []) for fold in folds),
            "source_pair_rows": sum(int((fold.get("source") or {}).get("pair_row_count") or 0) for fold in folds),
        },
        "metrics": {field: core.summarize_values(animal_values_by_field[field]) for field in fields},
        "lambda_counts": {repr(float(lam)): sum(1 for fold in folds if ((fold.get("source") or {}).get("cv") or {}).get("selected_lambda") == lam) for lam in LAMBDA_GRID},
    }
    record_slots: list[dict[str, Any]] = []
    for record in context.plan["records"]:
        for neuron in LITERAL_NEURONS:
            spec = record["labels"]["literal_primary_rows"][neuron]
            present = (str(record["sample_id"]), neuron) in context.traces
            if spec["status"] == "present" and present:
                status = "present"
            elif spec["status"] == "present":
                status = "unsupported_state_cache_missing"
            else:
                status = "missing_label"
            record_slots.append(
                {
                    "record_id": str(record["sample_id"]),
                    "animal": str(record["animal"]),
                    "AN": int(record["anesthesia"]),
                    "neuron": neuron,
                    "status": status,
                    "states": len(context.traces.get((str(record["sample_id"]), neuron), ())),
                }
            )
    if phase == "smoke":
        record_slots = [row for row in record_slots if row["animal"] in SMOKE_ANIMALS]
    return unit_field_rows, animal_rows, stratum_rows, summary, record_slots


def run_card1(phase: str, context: Context | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if phase not in ("smoke", "full"):
        raise Card1Error(f"unknown phase: {phase}")
    ctx = context or load_context()
    unit_rows = sorted(ctx.card3["unit_rows"], key=lambda row: (int(row["animal"]), int(row["AN"]), str(row["neuron"])))
    selected = unit_rows if phase == "full" else [unit for unit in unit_rows if str(unit["animal"]) in SMOKE_ANIMALS]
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
        donors = donor_records(ctx, unit)
        if not donors:
            folds.append(base | {"status": "unsupported_no_source_donor", "reason": "same_stratum_available_record_donors_empty", "source": None, "target_pairs": [], "unit_values": {}})
            continue
        population = build_population(donors, str(unit["neuron"]), ctx.traces)
        if population["status"] != "ok":
            folds.append(base | {"status": "unsupported_moments", "reason": population["status"], "source": {"D_s": population["D"], "R_a": population["R"]}, "target_pairs": [], "unit_values": {}})
            continue
        moments = population["moments"]
        old_moments = (old_fold.get("source") or {}).get("moments")
        if not old_moments or old_moments.get("status") != "ok":
            raise Card1Error(f"accepted card3 moments unavailable for {unit['target_unit_id']}")
        difference = _moments_difference(moments, old_moments)
        if difference > MOMENT_TOLERANCE:
            raise Card1Error(f"outer moments disagree with accepted card3 for {unit['target_unit_id']}: {difference}")
        moments_diffs.append(difference)
        cv = inner_cv(donors, str(unit["neuron"]), ctx.traces)
        if cv["status"] != "selected":
            folds.append(base | {"status": "unsupported_tuning", "reason": cv["reason"], "source": {"D_s": population["D"], "R_a": population["R"], "moments": moments, "cv": cv}, "target_pairs": [], "unit_values": {}})
            continue
        fit = fit_population(population, moments, float(cv["selected_lambda"]))
        if fit.get("status") != "ok":
            folds.append(base | {"status": "unsupported_outer_fit", "reason": str(fit.get("status")), "source": {"D_s": population["D"], "R_a": population["R"], "moments": moments, "cv": cv, "outer_fit": fit}, "target_pairs": [], "unit_values": {}})
            continue
        try:
            scored = score_unit(unit, ctx, donors, population, moments, fit, cv, difference)
        except Card1Error as error:
            folds.append(base | {"status": "unsupported_target_scoring", "reason": str(error), "source": None, "target_pairs": [], "unit_values": {}})
            continue
        intercept_abs.append(float(scored["intercept_abs_max"]))
        folds.append(base | scored)

    unit_field_rows, animal_rows, stratum_rows, summary, record_slots = summarize_folds(folds, ctx, phase, "E")
    summary["checks"] = {
        "max_abs_outer_moments_diff_vs_accepted_card3": max(moments_diffs) if moments_diffs else None,
        "max_abs_intercept_E": max(intercept_abs) if intercept_abs else None,
        "expected_source_pair_rows_across_65_traces": EXPECTED_SOURCE_PAIR_ROWS,
        "computed_source_pair_rows_across_65_traces": sum(len(states) * (len(states) - 1) for states in ctx.traces.values()),
        "expected_target_h1_rows_full_cohort": EXPECTED_TARGET_H1_ROWS,
        "protocol_sha256": PROTOCOL_SHA256,
        "design_sha256": DESIGN_SHA256,
    }
    result = {
        "schema": "toyoshima_temporal_order_round_card1_results_v1",
        "phase": phase,
        "protocol_sha256": PROTOCOL_SHA256,
        "design_sha256": DESIGN_SHA256,
        "model": "chronology-erased association predictor E: all ordered-distinct source pairs; own-lambda forward-h1 inner LOAO",
        "folds": folds,
        "unit_rows": unit_field_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "record_slots": record_slots,
        "summary": summary,
        "interpretation_limits": [
            "Only the fit pairing is chronology-erased; lambda is selected on genuine forward h1 validation, so the whole procedure still uses chronology.",
            "618 source pair rows are exported rows, not independent N; states recur across pairs and records are nested in animals.",
            "Reused T1/persistence/source-mean references are the accepted Card 3 values on the identical 165 h1 target rows; they were not refitted.",
            "No p-values, confidence intervals, bootstrap, equivalence test, or permutation significance test.",
            "E intercept near zero is an implementation invariant only, with no scientific threshold or model selection.",
        ],
    }
    return result, {"moments_diffs": moments_diffs, "intercepts": intercept_abs}

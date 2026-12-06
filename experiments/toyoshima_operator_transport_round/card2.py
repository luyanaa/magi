"""Card 2: exchangeable background BLUP with matched order-free/recency corrections.

Fixed target mask: adjacent j>=1 rows S_j -> S_(j+1) on the accepted temporal
Card 3 triple mask. Accepted C is copied exactly. G is fitted only from source
states. S/R are matched 3x3 residual corrections under nested source-animal
cross-fitted nuisance. No target parameters, no target future means.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_predictive_state_round import core
from experiments.toyoshima_temporal_order_round import card3 as temporal_card3
from experiments.toyoshima_operator_transport_round import background
from experiments.toyoshima_operator_transport_round import transport_core as tc

TEMPORAL_C3_PATH = tc.ROOT / "experiments/toyoshima_temporal_order_round/card3_results.json"
TEMPORAL_C3_SHA256 = "bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605"
C3_ROW_TOLERANCE = 1e-12
FIELDS = (
    "C",
    "G",
    "S",
    "R",
    "P",
    "source_mean",
    "G_minus_C",
    "S_minus_G",
    "R_minus_G",
    "R_minus_S",
)
CONTRAST_FIELDS = FIELDS[6:]
MODEL_DESCRIPTION = (
    "Accepted temporal C copied exactly; exchangeable random-intercept BLUP G; matched order-free S "
    "and recency R residual corrections on the fixed j>=1 triple mask."
)


class Card2Error(RuntimeError):
    pass


def _standardize(raw: Sequence[float], moments: Mapping[str, Any]) -> tuple[float, float, float]:
    return tc.normalize(raw, moments)


def _standardize_states(states: Sequence[Mapping[str, Any]], moments: Mapping[str, Any]) -> list[list[float]]:
    return [list(_standardize(state["raw"], moments)) for state in states]


def _weighted_moments_from_donors(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """C-style source full distinct-state moments on the current donor pool."""
    donor_count = len(donors)
    if donor_count == 0:
        return {"status": "no_source_donor", "mean": None, "scale": None, "D_s": 0, "R_a": {}, "records": [], "state_weight_sum": 0.0}
    samples: list[tuple[float, float, float]] = []
    weights: list[float] = []
    records: list[dict[str, Any]] = []
    record_counts: dict[str, int] = {}
    for donor in sorted(donors, key=lambda value: int(value)):
        donor_records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_counts[donor] = len(donor_records)
        record_weight = 1.0 / (donor_count * len(donor_records))
        for record_id in donor_records:
            states = traces[(str(record_id), neuron)]
            length = len(states)
            if length < 3:
                raise Card2Error(f"source trace shorter than three states: {record_id}|{neuron}")
            state_weight = record_weight / length
            for state in states:
                samples.append(tuple(float(value) for value in state["raw"]))
                weights.append(state_weight)
            records.append(
                {
                    "donor": donor,
                    "record_id": str(record_id),
                    "L": length,
                    "record_weight": float(record_weight),
                    "state_weight": float(state_weight),
                }
            )
    total = sum(weights)
    if abs(total - 1.0) > tc.WEIGHT_TOLERANCE:
        raise Card2Error(f"source full-state weights sum to {total}, not one")
    moments = core.weighted_state_moments(samples, weights)
    return {
        "status": moments["status"],
        "mean": moments.get("mean"),
        "scale": moments.get("scale"),
        "n_blocks": int(moments.get("n_blocks") or 0),
        "D_s": donor_count,
        "R_a": record_counts,
        "records": records,
        "state_weight_sum": float(total),
    }


def _build_nuisance(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    moments: Mapping[str, Any],
) -> dict[str, Any]:
    if moments.get("status") != "ok":
        return {"status": "moments_invalid", "reason": f"moments_{moments.get('status')}", "D_s": len(donors), "R_a": {}, "records": []}
    if len(donors) < 2:
        return {"status": "unsupported_source_donor_count", "reason": "fewer_than_two_source_donors", "D_s": len(donors), "R_a": {}, "records": []}
    donor_count = len(donors)
    records = []
    record_counts: dict[str, int] = {}
    for donor in sorted(donors, key=lambda value: int(value)):
        donor_records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_counts[donor] = len(donor_records)
        record_weight = 1.0 / (donor_count * len(donor_records))
        for record_id in donor_records:
            states = traces[(str(record_id), neuron)]
            records.append(
                {
                    "donor": donor,
                    "record_id": str(record_id),
                    "L": len(states),
                    "weight": float(record_weight),
                    "states_z": _standardize_states(states, moments),
                }
            )
    try:
        fitted = background.background_moments(records)
    except background.BackgroundError as error:
        return {"status": "nuisance_error", "reason": str(error), "D_s": donor_count, "R_a": record_counts, "records": []}
    if fitted.get("status") != "ok":
        return {"status": fitted.get("status"), "reason": "background_moments", "D_s": donor_count, "R_a": record_counts, "records": []}
    return {
        **fitted,
        "D_s": donor_count,
        "R_a": record_counts,
        "moments": moments,
        "record_ids": [str(record["record_id"]) for record in records],
        "record_weights": [float(record["weight"]) for record in records],
        "source_record_count": sum(len(values) for values in donors.values()),
        "source_state_count": sum(len(traces[(record, neuron)]) for values in donors.values() for record in values),
        "triple_row_count": sum(len(traces[(record, neuron)]) - 2 for values in donors.values() for record in values),
    }


def _record_rows(
    records: Sequence[str],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    source_animal: str,
    record_weight: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record_id in records:
        states = traces[(str(record_id), neuron)]
        length = len(states)
        if length < 3:
            raise Card2Error(f"target trace shorter than three states: {record_id}|{neuron}")
        row_weight = float(record_weight) / float(length - 2)
        for j in range(1, length - 1):
            rows.append(
                {
                    "row_id": f"record={record_id}|neuron={neuron}|j={j}|target={j + 1}",
                    "record_id": str(record_id),
                    "neuron": neuron,
                    "animal": source_animal,
                    "j": int(j),
                    "L": length,
                    "prefix_raw": [tuple(float(value) for value in state["raw"]) for state in states[: j + 1]],
                    "target_raw": tuple(float(value) for value in states[j + 1]["raw"]),
                    "target_state": f"record={record_id}|neuron={neuron}|state={j + 1}",
                    "weight": float(row_weight),
                }
            )
    return rows


def _audit_nuisance(nuisance: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": nuisance.get("status"),
        "mu": nuisance.get("mu"),
        "B_raw": nuisance.get("B_raw"),
        "B": nuisance.get("B"),
        "W": nuisance.get("W"),
        "V": nuisance.get("V"),
        "q": nuisance.get("q"),
        "B_projection": nuisance.get("B_projection"),
        "W_check": nuisance.get("W_check"),
        "D_s": nuisance.get("D_s"),
        "R_a": nuisance.get("R_a"),
        "moments": nuisance.get("moments"),
        "record_ids": list(nuisance.get("record_ids") or []),
        "record_weights": list(nuisance.get("record_weights") or []),
    }


def _source_residual_rows(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    common_moments: Mapping[str, Any],
) -> dict[str, Any]:
    if common_moments.get("status") != "ok":
        return {"status": "common_moments_invalid", "reason": f"moments_{common_moments.get('status')}", "rows": []}
    if len(donors) < 3:
        return {"status": "crossfit_unsupported", "reason": "fewer_than_three_source_donors", "rows": []}
    donor_count = len(donors)
    common_mean = np.asarray(common_moments["mean"], dtype=np.float64)
    common_scale = np.asarray(common_moments["scale"], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    crossfit: dict[str, Any] = {}
    for donor in sorted(donors, key=lambda value: int(value)):
        other = {candidate: records for candidate, records in donors.items() if candidate != donor}
        other_moments = _weighted_moments_from_donors(other, neuron, traces)
        other_nuisance = _build_nuisance(other, neuron, traces, other_moments)
        if other_nuisance.get("status") != "ok":
            return {"status": "crossfit_unsupported", "reason": f"{donor}:{other_nuisance.get('status')}:{other_nuisance.get('reason')}", "rows": [], "crossfit": crossfit}
        crossfit[donor] = {
            "other_animals": sorted(other, key=lambda value: int(value)),
            "record_map": {candidate: list(records) for candidate, records in sorted(other.items(), key=lambda item: int(item[0]))},
            "moments": other_moments,
            "nuisance": _audit_nuisance(other_nuisance),
        }
        donor_records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_weight = 1.0 / (donor_count * len(donor_records))
        for record_id in donor_records:
            states = traces[(str(record_id), neuron)]
            length = len(states)
            for j in range(1, length - 1):
                prefix_raw = [tuple(float(value) for value in state["raw"]) for state in states[: j + 1]]
                prefix_z = [_standardize(raw, other_moments) for raw in prefix_raw]
                g_result = background.predict_g(other_nuisance, prefix_z)
                if g_result.get("status") != "ok":
                    return {"status": "crossfit_prediction_failed", "reason": f"{donor}:{record_id}:{j}:{g_result.get('status')}", "rows": [], "crossfit": crossfit}
                g_cf = np.asarray(g_result["G"], dtype=np.float64)
                other_mean = np.asarray(other_moments["mean"], dtype=np.float64)
                other_scale = np.asarray(other_moments["scale"], dtype=np.float64)
                g_raw = other_mean + other_scale * g_cf
                prefix_array = np.asarray(prefix_raw, dtype=np.float64)
                prefix_mean_raw = np.mean(prefix_array, axis=0)
                latest_raw = np.asarray(prefix_raw[-1], dtype=np.float64)
                target_raw = np.asarray(states[j + 1]["raw"], dtype=np.float64)
                u = (target_raw - g_raw) / common_scale
                d_s = (prefix_mean_raw - g_raw) / common_scale
                d_r = (latest_raw - g_raw) / common_scale
                g_common = (g_raw - common_mean) / common_scale
                row_weight = float(record_weight) / float(length - 2)
                if not all(np.isfinite(value).all() for value in (g_raw, u, d_s, d_r, g_common)):
                    return {"status": "nonfinite_crossfit", "reason": f"{donor}:{record_id}:{j}", "rows": [], "crossfit": crossfit}
                rows.append(
                    {
                        "row_id": f"donor={donor}|record={record_id}|neuron={neuron}|j={j}",
                        "donor": donor,
                        "record_id": str(record_id),
                        "j": int(j),
                        "L": length,
                        "weight": row_weight,
                        "prefix_raw": prefix_raw,
                        "target_raw": [float(value) for value in target_raw],
                        "mu_cf": [float(value) for value in other_mean],
                        "sigma_cf": [float(value) for value in other_scale],
                        "G_cf": [float(value) for value in g_cf],
                        "G_raw": [float(value) for value in g_raw],
                        "g_c": [float(value) for value in g_common],
                        "d_S": [float(value) for value in d_s],
                        "d_R": [float(value) for value in d_r],
                        "u": [float(value) for value in u],
                    }
                )
    total = sum(row["weight"] for row in rows)
    if abs(total - 1.0) > tc.WEIGHT_TOLERANCE:
        raise Card2Error(f"source residual weights sum to {total}, not one")
    return {"status": "ok", "rows": rows, "crossfit": crossfit, "weight_sum": float(total)}


def _fit_correction(rows: Sequence[Mapping[str, Any]], feature: str, lam: float) -> dict[str, Any]:
    if not rows:
        return {"status": "no_rows", "lambda": float(lam), "b": None, "A": None, "rank": None, "n_rows": 0, "input_dimension": 3}
    x_rows = [row[feature] for row in rows]
    y_rows = [row["u"] for row in rows]
    weights = [float(row["weight"]) for row in rows]
    return temporal_card3.fit_generic_ridge(x_rows, y_rows, weights, lam)


def _predict_correction(fit: Mapping[str, Any], feature: Sequence[float]) -> tuple[float, float, float] | None:
    return temporal_card3.predict_generic(fit, feature)


def _cv_validation_rows(
    validation: str,
    training_donors: Mapping[str, Sequence[str]],
    validation_records: Sequence[str],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    common_moments: Mapping[str, Any],
) -> dict[str, Any]:
    nuisance = _build_nuisance(training_donors, neuron, traces, common_moments)
    if nuisance.get("status") != "ok":
        return {"status": "validation_nuisance_invalid", "rows": [], "reason": nuisance.get("status")}
    rows = _record_rows(validation_records, neuron, traces, validation, 1.0 / len(validation_records))
    common_mean = np.asarray(common_moments["mean"], dtype=np.float64)
    common_scale = np.asarray(common_moments["scale"], dtype=np.float64)
    prepared = []
    for row in rows:
        prefix_z = [_standardize(raw, common_moments) for raw in row["prefix_raw"]]
        g_result = background.predict_g(nuisance, prefix_z)
        if g_result.get("status") != "ok":
            return {"status": "validation_prediction_failed", "rows": [], "reason": g_result.get("status")}
        g_cf = np.asarray(g_result["G"], dtype=np.float64)
        g_raw = common_mean + common_scale * g_cf
        prefix_array = np.asarray(row["prefix_raw"], dtype=np.float64)
        prefix_mean_raw = np.mean(prefix_array, axis=0)
        latest_raw = np.asarray(row["prefix_raw"][-1], dtype=np.float64)
        target_z = _standardize(row["target_raw"], common_moments)
        prepared.append(
            {
                **row,
                "target_z": [float(value) for value in target_z],
                "G_cf": [float(value) for value in g_cf],
                "G_raw": [float(value) for value in g_raw],
                "g_c": [float(value) for value in (g_raw - common_mean) / common_scale],
                "d_S": [float(value) for value in (prefix_mean_raw - g_raw) / common_scale],
                "d_R": [float(value) for value in (latest_raw - g_raw) / common_scale],
            }
        )
    return {
        "status": "ok",
        "rows": prepared,
        "nuisance": _audit_nuisance(nuisance),
        "record_map": {validation: list(validation_records)},
    }


def _correction_cv(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    feature: str,
    capture_audit: bool = False,
) -> dict[str, Any]:
    active = sorted(donors, key=lambda value: int(value))
    if len(active) < 3:
        return {
            "status": "tuning_unsupported",
            "reason": "fewer_than_three_inner_source_animals",
            "feature": feature,
            "active_animals": active,
            "animal_losses": {},
            "mean_loss": {repr(lam): None for lam in tc.LAMBDA_GRID},
            "selected_lambda": None,
            "selected_cv_loss": None,
            "failures": [],
            "splits": [] if capture_audit else [],
        }
    animal_losses: dict[str, dict[str, float | None]] = {animal: {} for animal in active}
    failures: list[dict[str, Any]] = []
    splits: list[dict[str, Any]] = []
    for validation in active:
        training = {animal: records for animal, records in donors.items() if animal != validation}
        training_record_map = {animal: list(records) for animal, records in sorted(training.items(), key=lambda item: int(item[0]))}
        common_moments = _weighted_moments_from_donors(training, neuron, traces)
        if common_moments.get("status") != "ok":
            for lam in tc.LAMBDA_GRID:
                animal_losses[validation][repr(float(lam))] = None
            failures.append({"animal": validation, "reason": "inner_common_moments_invalid"})
            if capture_audit:
                splits.append(
                    {
                        "validation_animal": validation,
                        "training_animals": sorted(training, key=lambda value: int(value)),
                        "training_record_map": training_record_map,
                        "validation_record_map": {validation: list(donors[validation])},
                        "common_moments": common_moments,
                        "status": "error",
                        "reason": "inner_common_moments_invalid",
                    }
                )
            continue
        training_rows = _source_residual_rows(training, neuron, traces, common_moments)
        validation_rows = _cv_validation_rows(validation, training, donors[validation], neuron, traces, common_moments)
        if capture_audit:
            split = {
                "validation_animal": validation,
                "training_animals": sorted(training, key=lambda value: int(value)),
                "training_record_map": training_record_map,
                "validation_record_map": {validation: list(donors[validation])},
                "common_moments": common_moments,
                "status": "ok" if training_rows.get("status") == "ok" and validation_rows.get("status") == "ok" else "error",
                "reason": None if training_rows.get("status") == "ok" and validation_rows.get("status") == "ok" else (training_rows.get("reason") or validation_rows.get("reason")),
            }
            if training_rows.get("status") == "ok":
                split["training_crossfit"] = training_rows.get("crossfit")
                split["training_residual_rows"] = training_rows.get("rows")
            if validation_rows.get("status") == "ok":
                split["validation_nuisance"] = validation_rows.get("nuisance")
                split["validation_rows"] = validation_rows.get("rows")
            splits.append(split)
        for lam in tc.LAMBDA_GRID:
            key = repr(float(lam))
            if training_rows.get("status") != "ok" or validation_rows.get("status") != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": training_rows.get("reason") or validation_rows.get("reason")})
                continue
            fit = _fit_correction(training_rows["rows"], feature, lam)
            if fit.get("status") != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": f"fit_{fit.get('status')}"})
                continue
            by_record: dict[str, list[float]] = {}
            defined = True
            reason = None
            for row in validation_rows["rows"]:
                correction = _predict_correction(fit, row[feature])
                if correction is None:
                    defined = False
                    reason = "nonfinite_correction_prediction"
                    break
                prediction = np.asarray(row["g_c"], dtype=np.float64) + np.asarray(correction, dtype=np.float64)
                target = np.asarray(row["target_z"], dtype=np.float64)
                if not np.isfinite(prediction).all() or not np.isfinite(target).all():
                    defined = False
                    reason = "nonfinite_validation_prediction_or_target"
                    break
                loss = tc.mse3(prediction, target)
                if not math.isfinite(loss):
                    defined = False
                    reason = "nonfinite_validation_loss"
                    break
                by_record.setdefault(str(row["record_id"]), []).append(float(loss))
            if defined:
                record_means = [sum(values) / len(values) for values in by_record.values()]
                risk = sum(record_means) / len(record_means) if record_means else None
                if risk is None or not math.isfinite(float(risk)):
                    defined = False
                    reason = "nonfinite_validation_loss"
                else:
                    animal_losses[validation][key] = float(risk)
            if not defined:
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": reason})
    mean_loss: dict[str, float | None] = {}
    for lam in tc.LAMBDA_GRID:
        key = repr(float(lam))
        values = [animal_losses[animal][key] for animal in active]
        mean_loss[key] = None if any(value is None or not math.isfinite(float(value)) for value in values) else float(sum(values) / len(values))
    selected, best = core.choose_lambda(mean_loss)
    return {
        "status": "selected" if selected is not None else "tuning_unsupported",
        "reason": None if selected is not None else "common_inner_comparison_impossible",
        "feature": feature,
        "active_animals": active,
        "animal_losses": animal_losses,
        "mean_loss": mean_loss,
        "selected_lambda": float(selected) if selected is not None else None,
        "selected_cv_loss": float(best) if best is not None else None,
        "failures": failures[:20],
        "splits": splits if capture_audit else [],
    }


def _target_rows(
    unit: Mapping[str, Any],
    c_unit: Mapping[str, Any],
    context: tc.Context,
    nuisance: Mapping[str, Any],
    common_moments: Mapping[str, Any],
    fit_s: Mapping[str, Any],
    fit_r: Mapping[str, Any],
) -> list[dict[str, Any]]:
    records = tuple(str(value) for value in unit.get("present_record_ids") or [])
    if not records:
        raise Card2Error("no target records")
    c_rows = {(str(row["record_id"]), int(row["j"])): row for row in c_unit.get("target_triples") or []}
    common_mean = np.asarray(common_moments["mean"], dtype=np.float64)
    common_scale = np.asarray(common_moments["scale"], dtype=np.float64)
    output = []
    for record_id in records:
        states = context.traces[(record_id, str(unit["neuron"]))]
        length = len(states)
        for j in range(1, length - 1):
            c_row = c_rows.get((record_id, j))
            if c_row is None:
                raise Card2Error(f"missing accepted C row for {unit['target_unit_id']} {record_id} j={j}")
            prefix_raw = [tuple(float(value) for value in state["raw"]) for state in states[: j + 1]]
            target_raw = tuple(float(value) for value in states[j + 1]["raw"])
            target_z = _standardize(target_raw, common_moments)
            c_target_z = np.asarray(c_row["target_z"], dtype=np.float64)
            if not np.allclose(target_z, c_target_z, atol=C3_ROW_TOLERANCE, rtol=0.0):
                raise Card2Error(f"C target coordinate mismatch for {unit['target_unit_id']} {record_id} j={j}")
            prefix_z = [_standardize(raw, common_moments) for raw in prefix_raw]
            g_result = background.predict_g(nuisance, prefix_z)
            if g_result.get("status") != "ok":
                raise Card2Error(f"G prediction failed for {unit['target_unit_id']} {record_id} j={j}: {g_result.get('status')}")
            g_cf = np.asarray(g_result["G"], dtype=np.float64)
            nuisance_mean = np.asarray(nuisance["moments"]["mean"], dtype=np.float64)
            nuisance_scale = np.asarray(nuisance["moments"]["scale"], dtype=np.float64)
            g_raw = nuisance_mean + nuisance_scale * g_cf
            prefix_array = np.asarray(prefix_raw, dtype=np.float64)
            prefix_mean_raw = np.mean(prefix_array, axis=0)
            latest_raw = np.asarray(prefix_raw[-1], dtype=np.float64)
            g_c = (g_raw - common_mean) / common_scale
            d_s = (prefix_mean_raw - g_raw) / common_scale
            d_r = (latest_raw - g_raw) / common_scale
            correction_s = _predict_correction(fit_s, d_s)
            correction_r = _predict_correction(fit_r, d_r)
            if correction_s is None or correction_r is None:
                raise Card2Error(f"correction prediction failed for {unit['target_unit_id']} {record_id} j={j}")
            s_z = g_c + np.asarray(correction_s, dtype=np.float64)
            r_z = g_c + np.asarray(correction_r, dtype=np.float64)
            c_z = np.asarray(c_row["predictions"]["C"], dtype=np.float64)
            p_z = np.asarray(c_row["predictions"]["persistence"], dtype=np.float64)
            mean_z = np.asarray(c_row["predictions"]["source_mean"], dtype=np.float64)
            values_z = {"C": c_z, "G": g_c, "S": s_z, "R": r_z, "P": p_z, "source_mean": mean_z}
            losses = {name: float(tc.mse3(value, c_target_z)) for name, value in values_z.items()}
            losses["G_minus_C"] = losses["G"] - losses["C"]
            losses["S_minus_G"] = losses["S"] - losses["G"]
            losses["R_minus_G"] = losses["R"] - losses["G"]
            losses["R_minus_S"] = losses["R"] - losses["S"]
            if not all(math.isfinite(value) for value in losses.values()):
                raise Card2Error(f"nonfinite target loss for {unit['target_unit_id']} {record_id} j={j}")
            raw_predictions = {name: [float(value) for value in common_mean + common_scale * value] for name, value in values_z.items()}
            output.append(
                {
                    "row_id": f"record={record_id}|neuron={unit['neuron']}|j={j}|target={j + 1}",
                    "record_id": record_id,
                    "animal": str(unit["animal"]),
                    "target_unit_id": str(unit["target_unit_id"]),
                    "j": int(j),
                    "L": length,
                    "prefix_raw": [list(value) for value in prefix_raw],
                    "target_raw": list(target_raw),
                    "target_state": f"record={record_id}|neuron={unit['neuron']}|state={j + 1}",
                    "target_z": [float(value) for value in c_target_z],
                    "mu_cf": [float(value) for value in nuisance_mean],
                    "sigma_cf": [float(value) for value in nuisance_scale],
                    "G_cf": [float(value) for value in g_cf],
                    "G_raw": [float(value) for value in g_raw],
                    "g_c": [float(value) for value in g_c],
                    "d_S": [float(value) for value in d_s],
                    "d_R": [float(value) for value in d_r],
                    "predictions_z": {name: [float(value) for value in value] for name, value in values_z.items()},
                    "predictions_raw": raw_predictions,
                    "losses": losses,
                }
            )
    return output


def _unit_values(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    by_record: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_record.setdefault(str(row["record_id"]), []).append(row)
    values: dict[str, float | None] = {}
    for field in FIELDS:
        record_means = [sum(float(row["losses"][field]) for row in record_rows) / len(record_rows) for record_rows in by_record.values()]
        values[field] = float(sum(record_means) / len(record_means)) if record_means else None
    return values


def load_c_binding(context: tc.Context) -> dict[str, Any]:
    actual_sha = tc.sha256_file(TEMPORAL_C3_PATH)
    if actual_sha != TEMPORAL_C3_SHA256:
        raise Card2Error(f"accepted temporal C3 sha mismatch: {actual_sha}")
    card3 = tc.read_json(TEMPORAL_C3_PATH)
    if card3.get("schema") != "toyoshima_temporal_order_round_card3_results_v1":
        raise Card2Error("unexpected accepted temporal C3 schema")
    folds = {str(fold["target_unit_id"]): fold for fold in card3["folds"]}
    if len(folds) != 76:
        raise Card2Error("accepted temporal C3 does not expose 76 folds")
    max_target_z = 0.0
    max_c_loss = 0.0
    max_p_loss = 0.0
    max_mean_loss = 0.0
    max_unit_c = 0.0
    target_rows = 0
    source_triple_total = 0
    j_counter = Counter()
    for unit in context.unit_rows:
        if str(unit["status"]) != "scored":
            continue
        fold = folds[str(unit["target_unit_id"])]
        moments = fold["source"]["moments"]
        if moments.get("status") != "ok":
            raise Card2Error(f"accepted C moments not ok for {unit['target_unit_id']}")
        source_triple_total += int(fold["source"]["triple_row_count"])
        c_rows = {(str(row["record_id"]), int(row["j"])): row for row in fold["target_triples"]}
        computed_count = 0
        by_record: dict[str, list[float]] = {}
        for record_id in unit.get("present_record_ids") or []:
            states = context.traces[(str(record_id), str(unit["neuron"]))]
            for j in range(1, len(states) - 1):
                row = c_rows.get((str(record_id), j))
                if row is None:
                    raise Card2Error(f"missing accepted C target row for {unit['target_unit_id']} {record_id} j={j}")
                computed_count += 1
                target_rows += 1
                j_counter[int(j)] += 1
                target_z = _standardize(states[j + 1]["raw"], moments)
                max_target_z = max(max_target_z, max(abs(float(a) - float(b)) for a, b in zip(target_z, row["target_z"])))
                c_loss = tc.mse3(row["predictions"]["C"], row["target_z"])
                p_loss = tc.mse3(row["predictions"]["persistence"], row["target_z"])
                mean_loss = tc.mse3(row["predictions"]["source_mean"], row["target_z"])
                max_c_loss = max(max_c_loss, abs(c_loss - float(row["losses"]["C"])))
                max_p_loss = max(max_p_loss, abs(p_loss - float(row["losses"]["persistence"])))
                max_mean_loss = max(max_mean_loss, abs(mean_loss - float(row["losses"]["source_mean"])))
                by_record.setdefault(str(record_id), []).append(float(row["losses"]["C"]))
        if computed_count != len(c_rows):
            raise Card2Error(f"accepted C target row count mismatch for {unit['target_unit_id']}")
        record_means = [sum(values) / len(values) for values in by_record.values()]
        unit_c = sum(record_means) / len(record_means) if record_means else None
        if unit_c is None:
            raise Card2Error(f"accepted C unit value undefined for {unit['target_unit_id']}")
        max_unit_c = max(max_unit_c, abs(unit_c - float(fold["unit_values"]["C"])))
        if max_target_z > C3_ROW_TOLERANCE or max_c_loss > C3_ROW_TOLERANCE or max_p_loss > C3_ROW_TOLERANCE or max_mean_loss > C3_ROW_TOLERANCE or max_unit_c > C3_ROW_TOLERANCE:
            raise Card2Error(f"accepted C binding mismatch for {unit['target_unit_id']}")
    if target_rows != 100 or source_triple_total != 757:
        raise Card2Error(f"accepted C mask mismatch: target_rows={target_rows}, source_triples={source_triple_total}")
    if dict(sorted(j_counter.items())) != {1: 65, 2: 29, 3: 3, 4: 3}:
        raise Card2Error(f"accepted C j distribution mismatch: {dict(j_counter)}")
    return {
        "path": str(TEMPORAL_C3_PATH.relative_to(tc.ROOT)),
        "sha256": actual_sha,
        "folds": folds,
        "target_rows": int(target_rows),
        "source_triples": int(source_triple_total),
        "j_distribution": {str(key): value for key, value in sorted(j_counter.items())},
        "max_abs_target_z_diff": float(max_target_z),
        "max_abs_C_loss_diff": float(max_c_loss),
        "max_abs_persistence_loss_diff": float(max_p_loss),
        "max_abs_source_mean_loss_diff": float(max_mean_loss),
        "max_abs_unit_C_diff": float(max_unit_c),
    }


def _c_unit_for(unit: Mapping[str, Any], binding: Mapping[str, Any]) -> Mapping[str, Any]:
    return binding["folds"][str(unit["target_unit_id"])]


def _donors_from_c(c_unit: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    donors: dict[str, list[str]] = {}
    for record in c_unit["source"]["records"]:
        donors.setdefault(str(record["donor"]), []).append(str(record["record_id"]))
    return {donor: tuple(sorted(records, key=int)) for donor, records in sorted(donors.items(), key=lambda item: int(item[0]))}


def run_unit(unit: Mapping[str, Any], context: tc.Context, binding: Mapping[str, Any]) -> dict[str, Any]:
    base = {
        "target_unit_id": str(unit["target_unit_id"]),
        "animal": str(unit["animal"]),
        "AN": int(unit["AN"]),
        "neuron": str(unit["neuron"]),
        "accepted_status": str(unit["status"]),
        "expected_record_ids": list(context.cohort_records[(str(unit["animal"]), int(unit["AN"]))]),
        "present_record_ids": list(tc.target_records(context, unit)),
    }
    if not base["present_record_ids"]:
        return {**base, "status": "unsupported_no_present_record", "reason": "no_present_target_trace", "source": None, "target_rows": [], "unit_values": {}}
    c_unit = _c_unit_for(unit, binding)
    if str(c_unit["status"]) != "scored":
        return {**base, "status": "unsupported_accepted_C", "reason": f"accepted_C_{c_unit['status']}", "source": None, "target_rows": [], "unit_values": {}}
    donors = _donors_from_c(c_unit)
    if len(donors) < 2:
        return {**base, "status": "unsupported_source_donors", "reason": "fewer_than_two_source_donors", "source": None, "target_rows": [], "unit_values": {}}
    common_moments = c_unit["source"]["moments"]
    nuisance = _build_nuisance(donors, str(base["neuron"]), context.traces, common_moments)
    if nuisance.get("status") != "ok":
        return {**base, "status": "unsupported_background", "reason": nuisance.get("reason") or nuisance.get("status"), "source": {"D_s": nuisance.get("D_s"), "R_a": nuisance.get("R_a"), "nuisance": nuisance}, "target_rows": [], "unit_values": {}}
    cv_s = _correction_cv(donors, str(base["neuron"]), context.traces, "d_S", capture_audit=True)
    if cv_s.get("status") != "selected":
        return {**base, "status": "unsupported_tuning_S", "reason": cv_s.get("reason"), "source": {"D_s": nuisance["D_s"], "R_a": nuisance["R_a"], "nuisance": nuisance, "cv_S": cv_s}, "target_rows": [], "unit_values": {}}
    cv_r = _correction_cv(donors, str(base["neuron"]), context.traces, "d_R")
    if cv_r.get("status") != "selected":
        return {**base, "status": "unsupported_tuning_R", "reason": cv_r.get("reason"), "source": {"D_s": nuisance["D_s"], "R_a": nuisance["R_a"], "nuisance": nuisance, "cv_S": cv_s, "cv_R": cv_r}, "target_rows": [], "unit_values": {}}
    inner_audit = {
        "splits": cv_s.pop("splits", []),
        "audit_ref": "source.inner_audit",
        "note": "one feature-agnostic split record per source-animal validation; per-lambda risks remain under cv_S/cv_R and are not duplicated here",
    }
    cv_s["audit_ref"] = "source.inner_audit"
    cv_r["audit_ref"] = "source.inner_audit"
    residual_rows = _source_residual_rows(donors, str(base["neuron"]), context.traces, common_moments)
    if residual_rows.get("status") != "ok":
        return {**base, "status": "unsupported_crossfit", "reason": residual_rows.get("reason"), "source": {"D_s": nuisance["D_s"], "R_a": nuisance["R_a"], "nuisance": nuisance, "cv_S": cv_s, "cv_R": cv_r, "residual_status": residual_rows.get("status")}, "target_rows": [], "unit_values": {}}
    fit_s = _fit_correction(residual_rows["rows"], "d_S", float(cv_s["selected_lambda"]))
    fit_r = _fit_correction(residual_rows["rows"], "d_R", float(cv_r["selected_lambda"]))
    if fit_s.get("status") != "ok" or fit_r.get("status") != "ok":
        return {**base, "status": "unsupported_outer_fit", "reason": f"S:{fit_s.get('status')};R:{fit_r.get('status')}", "source": {"D_s": nuisance["D_s"], "R_a": nuisance["R_a"], "nuisance": nuisance, "cv_S": cv_s, "cv_R": cv_r, "residual_status": residual_rows.get("status"), "fit_S": fit_s, "fit_R": fit_r}, "target_rows": [], "unit_values": {}}
    try:
        target_rows = _target_rows(unit, c_unit, context, nuisance, common_moments, fit_s, fit_r)
    except Card2Error as error:
        return {**base, "status": "unsupported_target_scoring", "reason": str(error), "source": {"D_s": nuisance["D_s"], "R_a": nuisance["R_a"], "nuisance": nuisance, "cv_S": cv_s, "cv_R": cv_r, "residual_status": residual_rows.get("status"), "fit_S": fit_s, "fit_R": fit_r}, "target_rows": [], "unit_values": {}}
    values = _unit_values(target_rows)
    return {
        **base,
        "status": "scored",
        "reason": None,
        "source": {
            "D_s": nuisance["D_s"],
            "R_a": nuisance["R_a"],
            "source_record_count": nuisance["source_record_count"],
            "source_state_count": nuisance["source_state_count"],
            "source_triple_count": nuisance["triple_row_count"],
            "common_moments": common_moments,
            "nuisance": nuisance,
            "crossfit": residual_rows["crossfit"],
            "residual_rows": residual_rows["rows"],
            "residual_weight_sum": residual_rows["weight_sum"],
            "inner_audit": inner_audit,
            "cv_S": cv_s,
            "cv_R": cv_r,
            "fit_S": fit_s,
            "fit_R": fit_r,
        },
        "target_rows": target_rows,
        "unit_values": values,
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
        rows.append(
            {
                "animal": animal,
                "phase_selected": animal in phase,
                "unit_slots": len(animal_units),
                "scored_units": sum(1 for item in animal_units if item["status"] == "scored"),
                "unsupported_units": sum(1 for item in animal_units if item["status"] != "scored"),
                "values": {field: values_by_field[field].get(animal) for field in FIELDS},
            }
        )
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


def summarize(
    folds: Sequence[Mapping[str, Any]],
    context: tc.Context,
    phase: str,
    phase_animals: Sequence[str],
    binding: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    unit_rows = [_unit_flat(fold) for fold in folds]
    animal_rows = _animal_rows(context, unit_rows, phase_animals)
    stratum_rows = _stratum_rows(context, unit_rows, phase_animals)
    record_slots = tc.build_record_slots(context, phase_animals)
    status_counts = Counter(str(fold["status"]) for fold in folds)
    target_rows = sum(len(fold.get("target_rows") or []) for fold in folds)
    phase_slots = [slot for slot in record_slots if slot["phase_selected"]]
    coverage = {
        "phase": phase,
        "executed_unit_slots": len(folds),
        "frozen_unit_slots": 76,
        "status_counts": dict(sorted(status_counts.items())),
        "scored_units": status_counts.get("scored", 0),
        "unsupported_units": sum(count for status, count in status_counts.items() if status != "scored"),
        "target_animals": len(set(str(value) for value in phase_animals)),
        "all_animals": len({str(unit["animal"]) for unit in unit_rows}),
        "target_rows": int(target_rows),
        "record_slots": {
            "frozen": len(record_slots),
            "phase_selected": len(phase_slots),
            "phase_present": sum(1 for slot in phase_slots if slot["status"] == "present"),
            "phase_missing_label": sum(1 for slot in phase_slots if slot["status"] == "missing_label"),
            "frozen_present": sum(1 for slot in record_slots if slot["status"] == "present"),
            "frozen_missing_label": sum(1 for slot in record_slots if slot["status"] == "missing_label"),
        },
        "anesthesia_neuron_strata": len({(int(fold["AN"]), str(fold["neuron"])) for fold in folds}),
        "accepted_C_mask": {
            "target_rows": binding["target_rows"],
            "source_triples": binding["source_triples"],
            "j_distribution": binding["j_distribution"],
        },
    }
    animal_values = {field: {row["animal"]: row["values"][field] for row in animal_rows if row["values"][field] is not None} for field in FIELDS}
    metrics = {field: core.summarize_values(values) for field, values in animal_values.items()}
    lambda_counts = {
        "S": dict(sorted(Counter(str(fold["source"]["cv_S"]["selected_lambda"]) for fold in folds if fold["status"] == "scored").items())),
        "R": dict(sorted(Counter(str(fold["source"]["cv_R"]["selected_lambda"]) for fold in folds if fold["status"] == "scored").items())),
    }
    residual_rows_total = sum(int(fold["source"]["source_triple_count"]) for fold in folds if fold["status"] == "scored")
    source_weight_deviation = max(
        [abs(float(fold["source"]["residual_weight_sum"]) - 1.0) for fold in folds if fold["status"] == "scored"] + [0.0]
    )
    checks = {
        "executed_units": len(folds),
        "scored_units": coverage["scored_units"],
        "unsupported_units": coverage["unsupported_units"],
        "target_rows": int(target_rows),
        "accepted_C_target_rows": int(binding["target_rows"]),
        "accepted_C_source_triples": int(binding["source_triples"]),
        "source_residual_rows_scored_repeated": int(residual_rows_total),
        "max_abs_source_residual_weight_sum_deviation": float(source_weight_deviation),
        "cv_S_selected_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["cv_S"]["status"] == "selected"),
        "cv_R_selected_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["cv_R"]["status"] == "selected"),
        "outer_fit_S_ok_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["fit_S"]["status"] == "ok"),
        "outer_fit_R_ok_units": sum(1 for fold in folds if fold["status"] == "scored" and fold["source"]["fit_R"]["status"] == "ok"),
        "max_abs_C_target_z_diff": binding["max_abs_target_z_diff"],
        "max_abs_C_loss_diff": binding["max_abs_C_loss_diff"],
        "max_abs_C_unit_value_diff": binding["max_abs_unit_C_diff"],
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
                "paired_animals_R_minus_S": len(animal_values["R_minus_S"]),
            }
            for field in FIELDS
        },
    }
    return unit_rows, animal_rows, stratum_rows, record_slots, summary


def run_card2(phase: str, context: tc.Context | None = None) -> dict[str, Any]:
    if phase not in ("smoke", "full"):
        raise Card2Error(f"unknown phase: {phase}")
    ctx = context or tc.load_context()
    binding = load_c_binding(ctx)
    if phase == "smoke":
        selected = [unit for unit in ctx.unit_rows if str(unit["animal"]) in tc.SMOKE_ANIMALS]
        phase_animals = sorted({str(unit["animal"]) for unit in selected}, key=int)
    else:
        selected = list(ctx.unit_rows)
        phase_animals = sorted({str(unit["animal"]) for unit in ctx.unit_rows}, key=int)
    folds = [run_unit(unit, ctx, binding) for unit in selected]
    unit_rows, animal_rows, stratum_rows, record_slots, summary = summarize(folds, ctx, phase, phase_animals, binding)
    return {
        "schema": "toyoshima_operator_transport_round_card2_results_v1",
        "phase": phase,
        "protocol_sha256": tc.PROTOCOL_SHA256,
        "design_sha256": tc.DESIGN_SHA256,
        "preflight_sha256": tc.PREFLIGHT_SHA256,
        "model": MODEL_DESCRIPTION,
        "fields": list(FIELDS),
        "accepted_C_binding": {
            "path": binding["path"],
            "sha256": binding["sha256"],
            "target_rows": binding["target_rows"],
            "source_triples": binding["source_triples"],
            "j_distribution": binding["j_distribution"],
        },
        "folds": folds,
        "unit_rows": unit_rows,
        "animal_rows": animal_rows,
        "stratum_rows": stratum_rows,
        "record_slots": record_slots,
        "summary": summary,
        "interpretation_limits": [
            "G is a fixed exchangeable second-order BLUP plug-in; it is not a biological latent state.",
            "W is within-record variation/noise under the static model; fast dynamics may enter it, and it is not physically identified instrument noise.",
            "S/R are two matched 3x3 residual correction policies; finite-sample gains may reflect nuisance error, calibration, drift or misspecification.",
            "R-S is the main recency-role contrast; R-G mixes calibration and recency and is descriptive only.",
            "The fixed 100 rows are adjacent j>=1 transitions, not direct h2 rows and not independent N.",
            "No p-values, confidence intervals, bootstrap, equivalence/significance tests, or result-driven cutoffs.",
        ],
    }

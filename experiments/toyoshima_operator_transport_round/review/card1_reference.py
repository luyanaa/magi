#!/usr/bin/env python3
"""Independent numerical reference for Toyoshima operator-transport Card 1.

Standalone: Python standard library only; no project producer, normalization,
fitting, or scoring helpers are imported. Small 3x3 ridge systems are solved
with a private Cholesky routine after weighted centering.

Predeclared comparison tolerance (fixed before producer outputs are read):
abs(a-b) <= 3e-10 + 1e-10 * max(abs(a), abs(b)).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments/toyoshima_operator_transport_round"
REVIEW = ROUND / "review"
PROTOCOL_PATH = ROUND / "protocol.json"
CACHE_REL = "experiments/toyoshima_predictive_state_round/card3_state_cache.json"
PLAN_REL = "experiments/toyoshima_state_sufficiency/source_plan.json"
DESIGN_REL = "experiments/toyoshima_operator_transport_round/DESIGN.zh-CN.md"
OUTPUT_PATH = REVIEW / "card1_reference.json"
COMMAND = "python3 experiments/toyoshima_operator_transport_round/review/card1_reference.py"
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NEURON_ORDER = ("ASEL", "ASER", "BAGL", "BAGR")
ABS_TOLERANCE = 3e-10
REL_TOLERANCE = 1e-10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def numeric_key(value: str) -> tuple[int, str]:
    return (int(value), value)


def finite_vector(value: Any) -> list[float]:
    result = [float(x) for x in value]
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError(f"expected finite 3-vector, got {result!r}")
    return result


def json_vector(value: Any) -> list[float]:
    return [float(x) for x in value]


def json_matrix(value: Any) -> list[list[float]]:
    return [[float(x) for x in row] for row in value]


def vector_add(left: list[float], right: list[float]) -> list[float]:
    return [a + b for a, b in zip(left, right)]


def vector_sub(left: list[float], right: list[float]) -> list[float]:
    return [a - b for a, b in zip(left, right)]


def vector_div(left: list[float], right: list[float]) -> list[float]:
    return [a / b for a, b in zip(left, right)]


def vector_dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def weighted_vector_mean(values: list[list[float]], weights: list[float]) -> list[float]:
    if not values or len(values) != len(weights):
        raise ValueError("weighted mean requires matching nonempty rows and weights")
    total = sum(weights)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(f"invalid total weight {total}")
    return [sum(weight * value[k] for value, weight in zip(values, weights)) / total for k in range(3)]


def mean_scalar(values: list[float]) -> float:
    if not values:
        raise ValueError("mean requires nonempty values")
    return sum(values) / len(values)


def close_weight_sum(value: float) -> bool:
    return abs(value - 1.0) <= 2e-14


def load_frozen_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_NEW_FIT":
        raise RuntimeError("the pinned Card 1 protocol is not frozen")
    cache_pin = protocol["pinned_inputs"]["frozen_state_cache"]
    plan_pin = protocol["pinned_inputs"]["source_plan"]
    design_pin = protocol["design_sources"]["frozen_design"]
    resolved = {
        "cache": (ROOT / cache_pin["path"]).resolve(),
        "source_plan": (ROOT / plan_pin["path"]).resolve(),
        "design": (ROOT / design_pin["path"]).resolve(),
    }
    expected = {
        "cache": str(cache_pin["sha256"]),
        "source_plan": str(plan_pin["sha256"]),
        "design": str(design_pin["sha256"]),
    }
    actual = {name: sha256_file(path) for name, path in resolved.items()}
    mismatches = {name: {"expected": expected[name], "actual": actual[name]} for name in actual if actual[name] != expected[name]}
    if mismatches:
        raise RuntimeError(f"frozen input pin mismatch: {mismatches}")
    if resolved["cache"].relative_to(ROOT).as_posix() != CACHE_REL:
        raise RuntimeError("protocol cache path differs from the frozen reference input")
    if resolved["source_plan"].relative_to(ROOT).as_posix() != PLAN_REL:
        raise RuntimeError("protocol source-plan path differs from the frozen reference input")
    if resolved["design"].relative_to(ROOT).as_posix() != DESIGN_REL:
        raise RuntimeError("protocol design path differs from the frozen reference input")
    cache = read_json(resolved["cache"])
    plan = read_json(resolved["source_plan"])
    inputs = {
        "protocol": {"path": PROTOCOL_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(PROTOCOL_PATH)},
        "state_cache": {"path": CACHE_REL, "sha256": actual["cache"], "pinned_sha256": expected["cache"]},
        "source_plan": {"path": PLAN_REL, "sha256": actual["source_plan"], "pinned_sha256": expected["source_plan"]},
        "design": {"path": DESIGN_REL, "sha256": actual["design"], "pinned_sha256": expected["design"]},
    }
    return protocol, cache, plan, inputs


def build_layout(cache: dict[str, Any], plan: dict[str, Any]) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, list[str]], list[str], list[tuple[str, int]]]:
    record_by_id = {str(row["sample_id"]): row for row in plan["records"]}
    if len(record_by_id) != 20:
        raise RuntimeError(f"expected 20 source-plan records, found {len(record_by_id)}")
    expected_map = plan["cohort"]["expected_record_repeats_by_animal_an"]
    repeats: dict[str, list[str]] = {}
    animal_an_pairs: list[tuple[str, int]] = []
    for key, record_ids in expected_map.items():
        animal, an_text = str(key).split("|")
        an = int(an_text)
        ids = [str(value) for value in record_ids]
        if not ids:
            raise RuntimeError(f"empty expected repeat list for {key}")
        for record_id in ids:
            record = record_by_id[record_id]
            if str(record["animal"]) != animal or int(record["anesthesia"]) != an:
                raise RuntimeError(f"source-plan repeat identity mismatch at {key}/{record_id}")
        repeats[key] = ids
        animal_an_pairs.append((animal, an))
    animal_an_pairs.sort(key=lambda item: (int(item[0]), item[1]))
    animals = sorted({animal for animal, _ in animal_an_pairs}, key=numeric_key)
    if len(animals) != 17 or len(animal_an_pairs) != 19:
        raise RuntimeError(f"unexpected cohort layout: animals={len(animals)}, animal-AN units={len(animal_an_pairs)}")
    if tuple(plan["cohort"]["literal_primary_order"]) != NEURON_ORDER:
        raise RuntimeError("literal-neuron order differs from frozen protocol")

    traces: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in cache["states"]:
        if row.get("status") != "ready":
            continue
        record_id = str(row["record_id"])
        neuron = str(row["neuron"])
        if record_id not in record_by_id:
            raise RuntimeError(f"cache state references unknown source-plan record {record_id}")
        record = record_by_id[record_id]
        if str(row["animal"]) != str(record["animal"]) or int(row["AN"]) != int(record["anesthesia"]):
            raise RuntimeError(f"cache identity mismatch for {record_id}/{neuron}")
        raw = finite_vector(row["raw"])
        if raw != [float(row["psi"]), float(row["z_cos"]), float(row["z_sin"])]:
            raise RuntimeError(f"cache raw vector mismatch for {record_id}/{neuron}/{row['j']}")
        traces[(record_id, neuron)].append(row)
    for key, states in traces.items():
        states.sort(key=lambda row: int(row["j"]))
        j_values = [int(row["j"]) for row in states]
        if j_values != list(range(len(states))) or len(states) < 3:
            raise RuntimeError(f"noncontiguous or short state trace {key}: {j_values}")
    if len(cache["states"]) != 230 or sum(len(value) for value in traces.values()) != 230:
        raise RuntimeError("frozen state-cache support is not 230 ready states")
    if len(traces) != 65:
        raise RuntimeError(f"expected 65 present traces, found {len(traces)}")
    length_counts: dict[int, int] = defaultdict(int)
    for states in traces.values():
        length_counts[len(states)] += 1
    if dict(sorted(length_counts.items())) != {3: 36, 4: 26, 6: 3}:
        raise RuntimeError(f"unexpected trace lengths: {dict(length_counts)}")
    for record_id, neuron in traces:
        record = record_by_id[record_id]
        key = f"{record['animal']}|{int(record['anesthesia'])}"
        if record_id not in repeats[key] or neuron not in NEURON_ORDER:
            raise RuntimeError(f"cache trace outside source-plan expected cohort: {record_id}/{neuron}")
    return dict(traces), record_by_id, repeats, animals, animal_an_pairs


def source_donors_for(target_animal: str, an: int, neuron: str, repeats: dict[str, list[str]], traces: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, list[str]]:
    donors: dict[str, list[str]] = {}
    for key, record_ids in repeats.items():
        animal, an_text = key.split("|")
        if int(an_text) != an or animal == target_animal:
            continue
        available = [record_id for record_id in record_ids if (record_id, neuron) in traces]
        if available:
            donors[animal] = sorted(available, key=numeric_key)
    return dict(sorted(donors.items(), key=lambda item: numeric_key(item[0])))


def make_transition_rows(donors: dict[str, list[str]], neuron: str, phase: str, traces: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    if phase not in ("early", "relative_final"):
        raise ValueError(f"unknown phase {phase}")
    donor_ids = sorted(donors, key=numeric_key)
    donor_count = len(donor_ids)
    rows: list[dict[str, Any]] = []
    if donor_count == 0:
        return rows
    for animal in donor_ids:
        record_ids = donors[animal]
        if not record_ids:
            continue
        record_count = len(record_ids)
        source_weight = 1.0 / (donor_count * record_count)
        for record_id in record_ids:
            states = traces[(record_id, neuron)]
            length = len(states)
            j = 0 if phase == "early" else length - 2
            x_raw = finite_vector(states[j]["raw"])
            y_raw = finite_vector(states[j + 1]["raw"])
            rows.append({
                "animal": animal,
                "record_id": record_id,
                "j": j,
                "x_raw": x_raw,
                "y_raw": y_raw,
                "source_weight": source_weight,
                "weight_numerator": 1,
                "weight_denominator": donor_count * record_count,
                "donor_count": donor_count,
                "donor_record_count": record_count,
            })
    if len(rows) != sum(len(ids) for ids in donors.values()):
        raise RuntimeError("transition-row construction lost an eligible source trace")
    if not close_weight_sum(sum(row["source_weight"] for row in rows)):
        raise RuntimeError(f"source weights do not sum to one for {phase}: {sum(row['source_weight'] for row in rows)}")
    return rows


def source_early_metric(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]]) -> tuple[list[float], list[float], dict[str, Any]]:
    donor_ids = sorted(donors, key=numeric_key)
    if not donor_ids:
        raise RuntimeError("no source donors for early-only normalizer")
    donor_count = len(donor_ids)
    values: list[list[float]] = []
    weights: list[float] = []
    for animal in donor_ids:
        record_ids = donors[animal]
        state_weight = 1.0 / (donor_count * len(record_ids) * 2.0)
        for record_id in record_ids:
            states = traces[(record_id, neuron)]
            if len(states) < 2:
                raise RuntimeError(f"early-only source metric lacks S0/S1: {record_id}/{neuron}")
            for j in (0, 1):
                values.append(finite_vector(states[j]["raw"]))
                weights.append(state_weight)
    weight_sum = sum(weights)
    mean = weighted_vector_mean(values, weights)
    variance = [sum(weight * (value[k] - mean[k]) ** 2 for value, weight in zip(values, weights)) / weight_sum for k in range(3)]
    if any(value < 0.0 or not math.isfinite(value) for value in variance):
        raise RuntimeError("invalid weighted population variance in early-only source metric")
    scale = [math.sqrt(value) for value in variance]
    if not all(math.isfinite(value) for value in mean + scale) or any(value <= 0.0 for value in scale):
        raise RuntimeError(f"nonpositive or nonfinite early-only source scale: {scale}")
    if not close_weight_sum(weight_sum):
        raise RuntimeError(f"early metric state weights sum to {weight_sum}, not one")
    return mean, scale, {"weighted_state_count": len(values), "weight_sum": weight_sum, "variance_ddof": 0}


def weighted_target_mean(rows: list[dict[str, Any]], key: str) -> list[float]:
    if not rows:
        raise RuntimeError("cannot form source target mean from no rows")
    values = [row[key] for row in rows]
    weights = [row["source_weight"] for row in rows]
    return weighted_vector_mean(values, weights)


def normalize_rows(rows: list[dict[str, Any]], mean: list[float], scale: list[float]) -> tuple[list[list[float]], list[list[float]], list[float]]:
    x = [vector_div(vector_sub(row["x_raw"], mean), scale) for row in rows]
    y = [vector_div(vector_sub(row["y_raw"], mean), scale) for row in rows]
    return x, y, [float(row["source_weight"]) for row in rows]


def solve_positive_definite(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Cholesky solve for a small symmetric positive-definite 3x3 system."""
    n = len(rhs)
    lower = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            residual = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if residual <= 0.0 or not math.isfinite(residual):
                    raise ArithmeticError(f"ridge normal equation is not positive definite: diagonal={residual}")
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]
    forward = [0.0 for _ in range(n)]
    for i in range(n):
        forward[i] = (rhs[i] - sum(lower[i][k] * forward[k] for k in range(i))) / lower[i][i]
    solution = [0.0 for _ in range(n)]
    for i in range(n - 1, -1, -1):
        solution[i] = (forward[i] - sum(lower[k][i] * solution[k] for k in range(i + 1, n))) / lower[i][i]
    if not all(math.isfinite(value) for value in solution):
        raise ArithmeticError("nonfinite Cholesky solution")
    return solution


def fit_centered_normal_equations(x: list[list[float]], y: list[list[float]], weights: list[float], lam: float) -> dict[str, Any]:
    """Independent WLS/ridge via weighted centering and a private 3x3 solver."""
    if not x or len(x) != len(y) or len(x) != len(weights) or any(len(row) != 3 for row in x + y):
        raise ValueError("affine fit requires matching nonempty n x 3 matrices")
    if any(weight <= 0.0 or not math.isfinite(weight) for weight in weights):
        raise ValueError("invalid positive source row weights")
    weight_sum = sum(weights)
    x_mean = weighted_vector_mean(x, weights)
    y_mean = weighted_vector_mean(y, weights)
    x_centered = [vector_sub(row, x_mean) for row in x]
    y_centered = [vector_sub(row, y_mean) for row in y]
    gram = [[sum(weights[row] * x_centered[row][i] * x_centered[row][j] for row in range(len(x))) for j in range(3)] for i in range(3)]
    cross = [[sum(weights[row] * x_centered[row][i] * y_centered[row][out] for row in range(len(x))) for out in range(3)] for i in range(3)]
    regularized = [[gram[i][j] + (float(lam) if i == j else 0.0) for j in range(3)] for i in range(3)]
    slope_in_by_out = [[0.0 for _ in range(3)] for _ in range(3)]
    for out in range(3):
        rhs = [cross[i][out] for i in range(3)]
        solution = solve_positive_definite(regularized, rhs)
        for i in range(3):
            slope_in_by_out[i][out] = solution[i]
    slope_out_by_in = [[slope_in_by_out[i][out] for i in range(3)] for out in range(3)]
    intercept = [y_mean[out] - sum(slope_out_by_in[out][i] * x_mean[i] for i in range(3)) for out in range(3)]
    prediction = predict_centered_fit({"intercept": intercept, "slope_out_by_in": slope_out_by_in}, x)
    weighted_sse = sum(weights[row] * sum((y[row][out] - prediction[row][out]) ** 2 for out in range(3)) for row in range(len(x)))
    penalty = float(lam) * sum(value * value for row in slope_out_by_in for value in row)
    objective = weighted_sse + penalty
    if not all(math.isfinite(value) for value in intercept + [value for row in slope_out_by_in for value in row] + [objective]):
        raise RuntimeError("nonfinite independent affine ridge fit")
    return {
        "intercept": intercept,
        "slope_out_by_in": slope_out_by_in,
        "weight_sum": weight_sum,
        "weighted_sse": weighted_sse,
        "penalty": penalty,
        "objective": objective,
    }


def predict_centered_fit(fit: dict[str, Any], x: list[list[float]]) -> list[list[float]]:
    return [[fit["intercept"][out] + sum(fit["slope_out_by_in"][out][i] * row[i] for i in range(3)) for out in range(3)] for row in x]


def mse3_by_row(y: list[list[float]], prediction: list[list[float]]) -> list[float]:
    return [sum((target[k] - pred[k]) ** 2 for k in range(3)) / 3.0 for target, pred in zip(y, prediction)]


def serialize_fit(fit: dict[str, Any], lam: float, source_rows: list[dict[str, Any]], family: str) -> dict[str, Any]:
    return {
        "family": family,
        "lambda": float(lam),
        "intercept": json_vector(fit["intercept"]),
        "slope_out_by_in": json_matrix(fit["slope_out_by_in"]),
        "prediction_convention": "z_hat = intercept + slope_out_by_in @ x_column",
        "training_source_rows": len(source_rows),
        "training_source_records": [str(row["record_id"]) for row in source_rows],
        "training_source_animals": sorted({str(row["animal"]) for row in source_rows}, key=numeric_key),
        "source_row_weights": [
            {"animal": str(row["animal"]), "record_id": str(row["record_id"]), "weight": float(row["source_weight"]), "fraction": [int(row["weight_numerator"]), int(row["weight_denominator"])]}
            for row in source_rows
        ],
        "source_weight_sum": float(fit["weight_sum"]),
        "weighted_sse": float(fit["weighted_sse"]),
        "ridge_penalty": float(fit["penalty"]),
        "objective": float(fit["objective"]),
    }


def validation_row_json(row: dict[str, Any], mean: list[float], scale: list[float], prediction: list[float], error: float, row_weight: float) -> dict[str, Any]:
    x_z = vector_div(vector_sub(row["x_raw"], mean), scale)
    y_z = vector_div(vector_sub(row["y_raw"], mean), scale)
    return {
        "animal": str(row["animal"]),
        "record_id": str(row["record_id"]),
        "j": int(row["j"]),
        "input_raw": json_vector(row["x_raw"]),
        "target_raw": json_vector(row["y_raw"]),
        "input_common": json_vector(x_z),
        "target_common": json_vector(y_z),
        "prediction_common": json_vector(prediction),
        "validation_record_weight_within_animal": float(row_weight),
        "MSE3": float(error),
    }


def cross_validate_family(outer_donors: dict[str, list[str]], neuron: str, phase: str, traces: dict[tuple[str, str], list[dict[str, Any]]], family: str) -> dict[str, Any]:
    validation_folds: list[dict[str, Any]] = []
    risks_by_lambda: dict[float, list[float]] = {lam: [] for lam in LAMBDA_GRID}
    fit_count = 0
    donor_ids = sorted(outer_donors, key=numeric_key)
    for validation_animal in donor_ids:
        inner_donors = {animal: list(record_ids) for animal, record_ids in outer_donors.items() if animal != validation_animal}
        if not inner_donors:
            raise RuntimeError(f"inner LOAO leaves no training donor for {family}, validation animal {validation_animal}")
        mean, scale, metric_info = source_early_metric(inner_donors, neuron, traces)
        train_rows = make_transition_rows(inner_donors, neuron, phase, traces)
        val_rows = make_transition_rows({validation_animal: list(outer_donors[validation_animal])}, neuron, phase, traces)
        if not train_rows or not val_rows:
            raise RuntimeError(f"empty nested source/validation rows for {family}, validation animal {validation_animal}")
        x_train, y_train, train_weights = normalize_rows(train_rows, mean, scale)
        x_val = [vector_div(vector_sub(row["x_raw"], mean), scale) for row in val_rows]
        y_val = [vector_div(vector_sub(row["y_raw"], mean), scale) for row in val_rows]
        training_weights = [
            {"animal": str(row["animal"]), "record_id": str(row["record_id"]), "weight": float(row["source_weight"]), "fraction": [int(row["weight_numerator"]), int(row["weight_denominator"])]}
            for row in train_rows
        ]
        by_lambda: list[dict[str, Any]] = []
        for lam in LAMBDA_GRID:
            fit = fit_centered_normal_equations(x_train, y_train, train_weights, lam)
            predictions = predict_centered_fit(fit, x_val)
            row_errors = mse3_by_row(y_val, predictions)
            val_risk = mean_scalar(row_errors)
            risks_by_lambda[lam].append(val_risk)
            by_lambda.append({
                "lambda": float(lam),
                "fit": serialize_fit(fit, lam, train_rows, family),
                "validation_records": [
                    validation_row_json(row, mean, scale, predictions[index], row_errors[index], 1.0 / len(val_rows))
                    for index, row in enumerate(val_rows)
                ],
                "validation_animal_MSE3": val_risk,
            })
            fit_count += 1
        validation_folds.append({
            "validation_animal": str(validation_animal),
            "training_animals": sorted(inner_donors, key=numeric_key),
            "training_source_rows": len(train_rows),
            "training_source_weights": training_weights,
            "source_early_normalizer": {"mean": json_vector(mean), "scale": json_vector(scale), **metric_info},
            "lambda_evaluations": by_lambda,
        })
    mean_risks = {lam: mean_scalar(risks_by_lambda[lam]) for lam in LAMBDA_GRID}
    if not all(math.isfinite(value) for value in mean_risks.values()):
        raise RuntimeError(f"nonfinite inner CV risk for {family}")
    best_risk = min(mean_risks.values())
    selected_lambda = max(lam for lam, risk in mean_risks.items() if risk == best_risk)
    return {
        "family": family,
        "validation_unit": "source physical animal; mean record risk within validation animal, then equal mean over validation animals",
        "training_domain": f"source {phase} transition rows only; source early S0/S1 coordinates only",
        "lambda_grid": [float(value) for value in LAMBDA_GRID],
        "lambda_risk_aggregation": "arithmetic mean over validation animals; exact risk ties select the larger lambda",
        "validation_folds": validation_folds,
        "mean_validation_MSE3_by_lambda": [
            {"lambda": float(lam), "mean_validation_animal_MSE3": mean_risks[lam]}
            for lam in LAMBDA_GRID
        ],
        "selected_lambda": float(selected_lambda),
        "selected_mean_validation_MSE3": float(best_risk),
        "inner_lambda_fit_count": fit_count,
    }


def export_source_rows(rows: list[dict[str, Any]], mean: list[float] | None, scale: list[float] | None) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        entry: dict[str, Any] = {
            "animal": str(row["animal"]),
            "record_id": str(row["record_id"]),
            "j": int(row["j"]),
            "input_raw": json_vector(row["x_raw"]),
            "target_raw": json_vector(row["y_raw"]),
            "source_weight": float(row["source_weight"]),
            "weight_fraction": [int(row["weight_numerator"]), int(row["weight_denominator"])],
        }
        if mean is not None and scale is not None:
            entry["input_common"] = json_vector(vector_div(vector_sub(row["x_raw"], mean), scale))
            entry["target_common"] = json_vector(vector_div(vector_sub(row["y_raw"], mean), scale))
        output.append(entry)
    return output


def fit_outer_family(donors: dict[str, list[str]], neuron: str, phase: str, traces: dict[tuple[str, str], list[dict[str, Any]]], mean: list[float], scale: list[float], family: str) -> tuple[dict[str, Any], dict[str, Any]]:
    cv = cross_validate_family(donors, neuron, phase, traces, family)
    rows = make_transition_rows(donors, neuron, phase, traces)
    x, y, weights = normalize_rows(rows, mean, scale)
    fit = fit_centered_normal_equations(x, y, weights, float(cv["selected_lambda"]))
    outer = serialize_fit(fit, float(cv["selected_lambda"]), rows, family)
    outer["normalizer"] = {"mean_raw": json_vector(mean), "scale_raw": json_vector(scale), "scope": "outer source animals; first two states S0/S1 only"}
    outer["outer_source_donors"] = sorted(donors, key=numeric_key)
    return {"inner_cv": cv, "outer_fit": outer}, fit


def target_row_prediction(record_id: str, animal: str, an: int, neuron: str, phase: str, trace: list[dict[str, Any]], mean: list[float], scale: list[float], fit_early: dict[str, Any], fit_final: dict[str, Any], mean_early_raw: list[float], mean_final_raw: list[float] | None) -> dict[str, Any]:
    length = len(trace)
    j = 0 if phase == "early" else length - 2
    current_raw = finite_vector(trace[j]["raw"])
    future_raw = finite_vector(trace[j + 1]["raw"])
    current_common = vector_div(vector_sub(current_raw, mean), scale)
    future_common = vector_div(vector_sub(future_raw, mean), scale)
    model_predictions: dict[str, list[float]] = {
        "T_E": predict_centered_fit(fit_early, [current_common])[0],
        "P": list(current_common),
        "M_E": vector_div(vector_sub(mean_early_raw, mean), scale),
    }
    if phase == "relative_final":
        if mean_final_raw is None:
            raise RuntimeError("missing source-final mean for final target")
        model_predictions["T_L"] = predict_centered_fit(fit_final, [current_common])[0]
        model_predictions["M_L"] = vector_div(vector_sub(mean_final_raw, mean), scale)
    predictions: dict[str, Any] = {}
    for model, predicted_common in model_predictions.items():
        predicted_raw = [mean[k] + scale[k] * predicted_common[k] for k in range(3)]
        errors = [(future_common[k] - predicted_common[k]) ** 2 for k in range(3)]
        predictions[model] = {
            "prediction_common": json_vector(predicted_common),
            "prediction_raw": json_vector(predicted_raw),
            "MSE3": sum(errors) / 3.0,
        }
    return {
        "animal": animal,
        "AN": int(an),
        "neuron": neuron,
        "record_id": record_id,
        "phase": phase,
        "j": int(j),
        "input_raw": json_vector(current_raw),
        "target_raw": json_vector(future_raw),
        "input_common": json_vector(current_common),
        "target_common": json_vector(future_common),
        "predictions": predictions,
    }


def hierarchy_for(model: str, phase: str, target_rows: list[dict[str, Any]], all_animals: list[str], unit_specs: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [row for row in target_rows if model in row["predictions"]]
    record_groups: dict[str, list[float]] = defaultdict(list)
    for row in selected:
        record_groups[str(row["unit_id"]) + "|record=" + str(row["record_id"])].append(float(row["predictions"][model]["MSE3"]))
    record_risks = {key: mean_scalar(values) for key, values in sorted(record_groups.items())}
    unit_meta = {str(row["unit_id"]): row for row in unit_specs}
    unit_groups: dict[str, list[float]] = defaultdict(list)
    for key, risk in record_risks.items():
        unit_id = key.split("|record=", 1)[0]
        unit_groups[unit_id].append(risk)
    unit_risks = {unit_id: mean_scalar(values) for unit_id, values in sorted(unit_groups.items())}
    an_groups: dict[str, list[float]] = defaultdict(list)
    for unit_id, risk in unit_risks.items():
        item = unit_meta[unit_id]
        an_groups[f"animal={item['animal']}|AN={item['AN']}"].append(risk)
    an_risks = {key: mean_scalar(values) for key, values in sorted(an_groups.items())}
    animal_groups: dict[str, list[float]] = defaultdict(list)
    for key, risk in an_risks.items():
        animal = key.split("|", 1)[0].split("=", 1)[1]
        animal_groups[animal].append(risk)
    animal_risks = {animal: (mean_scalar(animal_groups[animal]) if animal in animal_groups else None) for animal in all_animals}
    available_animals = [animal for animal in all_animals if animal_risks[animal] is not None]
    return {
        "model": model,
        "phase": phase,
        "aggregation": "record rows equal within record; records equal within unit; units equal within AN; ANs equal within animal; animals equal in group mean",
        "record_MSE3": record_risks,
        "unit_MSE3": unit_risks,
        "animal_AN_MSE3": an_risks,
        "animal_MSE3": animal_risks,
        "animal_count_with_risk": len(available_animals),
        "group_animal_equal_mean_MSE3": mean_scalar([animal_risks[animal] for animal in available_animals]) if available_animals else None,
        "group_mean_denominator_animals": available_animals,
    }


def paired_contrast(name: str, formula: str, terms: list[tuple[str, str, float]], risks: dict[str, Any], animals: list[str]) -> dict[str, Any]:
    component_lookup = {(item["model"], item["phase"]): item["animal_MSE3"] for item in risks.values()}
    values: dict[str, float | None] = {}
    for animal in animals:
        if any(component_lookup[(model, phase)].get(animal) is None for model, phase, _ in terms):
            values[animal] = None
        else:
            values[animal] = sum(coefficient * component_lookup[(model, phase)][animal] for model, phase, coefficient in terms)
    available = [value for value in values.values() if value is not None]
    return {
        "name": name,
        "formula": formula,
        "per_animal": values,
        "animal_count_with_pair": len(available),
        "group_animal_equal_mean": mean_scalar(available) if available else None,
    }


def main() -> int:
    protocol, cache, plan, input_hashes = load_frozen_inputs()
    traces, record_by_id, repeats, animals, animal_an_pairs = build_layout(cache, plan)
    unit_specs: list[dict[str, Any]] = []
    for animal, an in animal_an_pairs:
        for neuron in NEURON_ORDER:
            unit_specs.append({
                "animal": animal,
                "AN": int(an),
                "neuron": neuron,
                "unit_id": f"animal={animal}|AN={an}|neuron={neuron}",
                "repeat_key": f"{animal}|{an}",
            })
    if len(unit_specs) != 76:
        raise RuntimeError(f"expected 76 fixed animal-AN-neuron slots, found {len(unit_specs)}")

    unit_outputs: list[dict[str, Any]] = []
    target_rows: dict[str, list[dict[str, Any]]] = {"early": [], "relative_final": []}
    row_counts = {
        "all76": {"early": 0, "relative_final": 0},
        "scoreable63": {"early": 0, "relative_final": 0},
        "unsupported13": {"early": 0, "relative_final": 0},
        "target": {"early": 0, "relative_final": 0},
    }
    outer_fit_count = 0
    inner_lambda_fit_count = 0
    lambda_counts = {"T_E": {lam: 0 for lam in LAMBDA_GRID}, "T_L": {lam: 0 for lam in LAMBDA_GRID}}

    for spec in unit_specs:
        animal = str(spec["animal"])
        an = int(spec["AN"])
        neuron = str(spec["neuron"])
        target_ids_all = repeats[spec["repeat_key"]]
        target_record_ids = [record_id for record_id in target_ids_all if (record_id, neuron) in traces]
        donors = source_donors_for(animal, an, neuron, repeats, traces)
        early_source = make_transition_rows(donors, neuron, "early", traces)
        final_source = make_transition_rows(donors, neuron, "relative_final", traces)
        if len(early_source) != len(final_source):
            raise RuntimeError(f"early/final source row support differs for {spec['unit_id']}")
        row_counts["all76"]["early"] += len(early_source)
        row_counts["all76"]["relative_final"] += len(final_source)
        status = "scored" if target_record_ids else "unsupported_no_present_record"
        unit_out: dict[str, Any] = {
            **spec,
            "status": status,
            "target_record_ids": target_record_ids,
            "source_donors": [
                {"animal": donor, "available_record_ids": record_ids, "R_a": len(record_ids)}
                for donor, record_ids in donors.items()
            ],
            "D_s": len(donors),
            "source_record_count": len(early_source),
            "source_weight_sum_early": float(sum(row["source_weight"] for row in early_source)),
            "source_weight_sum_final": float(sum(row["source_weight"] for row in final_source)),
            "source_rows": {"early": export_source_rows(early_source, None, None), "relative_final": export_source_rows(final_source, None, None)},
        }
        if not target_record_ids:
            row_counts["unsupported13"]["early"] += len(early_source)
            row_counts["unsupported13"]["relative_final"] += len(final_source)
            unit_out["reason"] = "unsupported_no_present_record"
            unit_outputs.append(unit_out)
            continue

        row_counts["scoreable63"]["early"] += len(early_source)
        row_counts["scoreable63"]["relative_final"] += len(final_source)
        if len(donors) < 2:
            raise RuntimeError(f"scored unit has fewer than two source animals: {spec['unit_id']}")
        if animal in donors:
            raise RuntimeError(f"target animal leaked into source pool: {spec['unit_id']}")
        mean, scale, metric_info = source_early_metric(donors, neuron, traces)
        unit_out["early_only_source_normalizer"] = {"mean": json_vector(mean), "scale": json_vector(scale), **metric_info}
        unit_out["source_rows"] = {
            "early": export_source_rows(early_source, mean, scale),
            "relative_final": export_source_rows(final_source, mean, scale),
        }

        te_result, te_fit = fit_outer_family(donors, neuron, "early", traces, mean, scale, "T_E")
        tl_result, tl_fit = fit_outer_family(donors, neuron, "relative_final", traces, mean, scale, "T_L")
        outer_fit_count += 2
        inner_lambda_fit_count += int(te_result["inner_cv"]["inner_lambda_fit_count"]) + int(tl_result["inner_cv"]["inner_lambda_fit_count"])
        lambda_counts["T_E"][float(te_result["inner_cv"]["selected_lambda"])] += 1
        lambda_counts["T_L"][float(tl_result["inner_cv"]["selected_lambda"])] += 1
        unit_out["fits"] = {"T_E": te_result, "T_L": tl_result}

        mean_early_raw = weighted_target_mean(early_source, "y_raw")
        mean_final_raw = weighted_target_mean(final_source, "y_raw")
        unit_out["source_baselines"] = {
            "M_E_raw": json_vector(mean_early_raw),
            "M_E_common": json_vector(vector_div(vector_sub(mean_early_raw, mean), scale)),
            "M_L_raw": json_vector(mean_final_raw),
            "M_L_common": json_vector(vector_div(vector_sub(mean_final_raw, mean), scale)),
            "note": "M_L is final-target-only and does not enter T_E moments, CV/lambda, fit, or selection.",
        }
        rows_for_unit: dict[str, list[dict[str, Any]]] = {"early": [], "relative_final": []}
        for record_id in target_record_ids:
            trace = traces[(record_id, neuron)]
            for phase in ("early", "relative_final"):
                row = target_row_prediction(record_id, animal, an, neuron, phase, trace, mean, scale, te_fit, tl_fit, mean_early_raw, mean_final_raw)
                row["unit_id"] = spec["unit_id"]
                rows_for_unit[phase].append(row)
                target_rows[phase].append(row)
                row_counts["target"][phase] += 1
        unit_out["target_predictions"] = rows_for_unit
        unit_outputs.append(unit_out)

    scored_count = sum(1 for row in unit_outputs if row["status"] == "scored")
    if len(unit_outputs) != 76 or scored_count != 63 or outer_fit_count != 126:
        raise RuntimeError(f"outer coverage mismatch: slots={len(unit_outputs)}, scored={scored_count}, fits={outer_fit_count}")
    expected_source_counts = {
        "all76": {"early": 569, "relative_final": 569},
        "scoreable63": {"early": 482, "relative_final": 482},
        "unsupported13": {"early": 87, "relative_final": 87},
        "target": {"early": 65, "relative_final": 65},
    }
    if row_counts != expected_source_counts:
        raise RuntimeError(f"independent row-count reconstruction differs from frozen cohort contract: {row_counts}")
    for phase in ("early", "relative_final"):
        if len(target_rows[phase]) != 65:
            raise RuntimeError(f"expected 65 {phase} target rows, found {len(target_rows[phase])}")

    risks: dict[str, Any] = {}
    models_by_phase = {
        "early": ("T_E", "P", "M_E"),
        "relative_final": ("T_E", "T_L", "P", "M_E", "M_L"),
    }
    for phase, models in models_by_phase.items():
        for model in models:
            key = f"{model}|{phase}"
            risks[key] = hierarchy_for(model, phase, target_rows[phase], animals, unit_specs)
            if risks[key]["animal_count_with_risk"] != 17:
                raise RuntimeError(f"not all 17 animals have {model}/{phase} risk")

    contrasts = [
        paired_contrast("delta_late_operator", "R(T_E,final)-R(T_L,final)", [("T_E", "relative_final", 1.0), ("T_L", "relative_final", -1.0)], risks, animals),
        paired_contrast("relative_to_persistence_change", "[R(T_E,final)-R(P,final)]-[R(T_E,early)-R(P,early)]", [("T_E", "relative_final", 1.0), ("P", "relative_final", -1.0), ("T_E", "early", -1.0), ("P", "early", 1.0)], risks, animals),
        paired_contrast("T_E_late_vs_P", "R(T_E,final)-R(P,final)", [("T_E", "relative_final", 1.0), ("P", "relative_final", -1.0)], risks, animals),
        paired_contrast("T_E_late_vs_M_E", "R(T_E,final)-R(M_E,final)", [("T_E", "relative_final", 1.0), ("M_E", "relative_final", -1.0)], risks, animals),
        paired_contrast("T_E_late_vs_M_L", "R(T_E,final)-R(M_L,relative_final)", [("T_E", "relative_final", 1.0), ("M_L", "relative_final", -1.0)], risks, animals),
        paired_contrast("T_E_raw_early_late_change", "R(T_E,final)-R(T_E,early)", [("T_E", "relative_final", 1.0), ("T_E", "early", -1.0)], risks, animals),
    ]
    for contrast in contrasts:
        if contrast["animal_count_with_pair"] != 17:
            raise RuntimeError(f"paired contrast lacks full 17-animal coverage: {contrast['name']}")

    script_hash = sha256_file(Path(__file__).resolve())
    output = {
        "schema": "toyoshima_operator_transport_card1_independent_reference_v1",
        "status": "COMPLETE_INDEPENDENT_REFERENCE_PENDING_PRODUCER_COMPARISON",
        "exit_status": 0,
        "command": COMMAND,
        "implementation": {
            "independent": True,
            "imports": ["Python standard library only"],
            "project_helper_imports": [],
            "fit_method": "Weighted-centering then private 3x3 normal equations solved by Cholesky; intercept recovered unpenalized; slope Frobenius ridge penalty.",
            "source_rows_and_weights_rebuilt_from": ["pinned cache states", "pinned source-plan expected animal/AN record layout"],
            "producer_outputs_read": False,
            "comparison_tolerances_predeclared_before_producer_outputs": {
                "absolute": ABS_TOLERANCE,
                "relative": REL_TOLERANCE,
                "rule": "abs(reference-producer) <= absolute + relative*max(abs(reference),abs(producer))",
                "source": "Parent instruction; numerical implementation comparison only, not a scientific threshold.",
            },
        },
        "provenance": {
            "reference_script": {"path": Path(__file__).resolve().relative_to(ROOT).as_posix(), "sha256": script_hash},
            "input_hashes": input_hashes,
            "python": platform.python_version(),
            "protocol_status": protocol["status"],
            "only_reference_inputs_used": [CACHE_REL, PLAN_REL, "experiments/toyoshima_operator_transport_round/protocol.json", DESIGN_REL],
        },
        "frozen_method": {
            "outer_unit": "leave one physical animal out within each animal x AN x literal-neuron unit; all records for held animal excluded from source",
            "T_E": "one source S0->S1 transition per eligible trace; own lambda by source-animal inner LOAO trained/validated on early rows only",
            "T_L": "one source S_(L-2)->S_(L-1) transition per eligible trace; own lambda by source-animal inner LOAO trained/validated on final rows only",
            "normalizer": "For every inner/outer fit, weighted population mean/variance over only source S0 and S1; donors equal, records within donor equal, the two distinct states within record equal; ddof=0. T_L uses the same early-derived coordinates.",
            "source_row_weight": "1/(D_s*R_a), donors equal and available present source records equal within donor; one row per source record for each phase.",
            "ridge_objective": "sum_i w_i*||y_i-(b+A*x_i)||^2 + lambda*||A||_F^2, intercept unpenalized; all six frozen lambdas; exact ties choose larger lambda.",
            "M_E": "source early S1 mean, weighted by the same donor/record source weights; target early and final phases",
            "M_L": "source final S_(L-1) mean, same weights; final target phase only; never enters T_E normalization/CV/fit/selection",
            "P": "target persistence using the row's current state",
            "risk_hierarchy": "record rows equal; records equal within unit; units equal within AN; ANs equal within animal; animals equal",
            "phases": "early S0->S1 and relative-final S_(L-2)->S_(L-1); final j differs by trace length and is not a common absolute clock",
        },
        "coverage": {
            "physical_animals": len(animals),
            "animal_an_units": len(animal_an_pairs),
            "unit_slots": len(unit_outputs),
            "scored_units": scored_count,
            "unsupported_units": len(unit_outputs) - scored_count,
            "present_traces": len(traces),
            "ready_states": sum(len(states) for states in traces.values()),
            "trace_length_distribution": {str(length): sum(len(states) == length for states in traces.values()) for length in (3, 4, 6)},
            "source_row_counts_by_scope_and_phase": row_counts,
            "outer_fits": outer_fit_count,
            "outer_fits_by_family": {"T_E": 63, "T_L": 63},
            "inner_lambda_fit_count": inner_lambda_fit_count,
            "target_rows_by_phase": {phase: len(rows) for phase, rows in target_rows.items()},
            "animal_risk_coverage_by_model_phase": {key: value["animal_count_with_risk"] for key, value in risks.items()},
        },
        "lambda_selection_counts": {
            model: [{"lambda": float(lam), "unit_count": int(count)} for lam, count in counts.items()]
            for model, counts in lambda_counts.items()
        },
        "risk_hierarchy": risks,
        "paired_animal_equal_contrasts": contrasts,
        "units": unit_outputs,
        "target_prediction_rows": target_rows,
    }
    REVIEW.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        "status": output["status"],
        "reference_script_sha256": script_hash,
        "output": OUTPUT_PATH.relative_to(ROOT).as_posix(),
        "coverage": output["coverage"],
        "group_risks": {key: value["group_animal_equal_mean_MSE3"] for key, value in risks.items()},
        "contrasts": {row["name"]: row["group_animal_equal_mean"] for row in contrasts},
        "exit_status": 0,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

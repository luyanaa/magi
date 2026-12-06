#!/usr/bin/env python3
"""Independent same-mask Card 3 reference: C current, M unordered, O ordered."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ROUND = ROOT / "experiments/toyoshima_temporal_order_round"
STATE_CACHE_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json"
OLD_CARD3_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json"
SOURCE_PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
DESIGN_PATH = ROUND / "DESIGN.zh-CN.md"
PROTOCOL_PATH = ROUND / "protocol.json"
HELPER_PATH = HERE / "reference_card1.py"
OUTPUT_PATH = HERE / "reference_card3.json"
EXPECTED_SHA = {
    STATE_CACHE_PATH: "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    OLD_CARD3_PATH: "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    SOURCE_PLAN_PATH: "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
    DESIGN_PATH: "912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5",
    PROTOCOL_PATH: "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
}
MODEL_NAMES = ("C_current_only", "M_unordered_sum", "O_ordered_sum_difference")
MODEL_LABELS = {"C_current_only": "C", "M_unordered_sum": "M", "O_ordered_sum_difference": "O"}
BASELINES = ("persistence_current", "source_triple_target_mean")
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
TOL = 3e-10


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_independent_helper():
    spec = importlib.util.spec_from_file_location("toyoshima_card1_independent_reference", HELPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load independent Card 1 helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if "generic affine ridge via weighted centering and qr" not in module.fit_affine_ridge.__doc__.lower():
        raise RuntimeError("independent helper is not the accepted generic QR ridge implementation")
    return module


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def natural_animal(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return 2**31 - 1, value


def record_order(record: Mapping[str, Any]) -> tuple[int, str]:
    rid = str(record["record_id"])
    try:
        return int(rid), rid
    except ValueError:
        return 2**31 - 1, rid


def standardize_records(records: Sequence[Mapping[str, Any]], moments: Mapping[str, Any]) -> dict[str, list[np.ndarray]]:
    mean = np.asarray(moments["mean"], dtype=np.float64)
    scale = np.asarray(moments["scale"], dtype=np.float64)
    result: dict[str, list[np.ndarray]] = {}
    for record in records:
        z = [(state["raw"] - mean) / scale for state in record["states"]]
        result[str(record["record_id"])] = z
    return result


def build_triple_rows(
    records: Sequence[Mapping[str, Any]], moments: Mapping[str, Any], source_weights: bool
) -> dict[str, Any]:
    """Construct only j>=1 triples; next is label, never an input feature."""
    if not records:
        raise RuntimeError("triple domain has no eligible records")
    donors = sorted({str(record["animal"]) for record in records}, key=natural_animal)
    D_s = len(donors)
    R_a: dict[str, int] = defaultdict(int)
    for record in records:
        R_a[str(record["animal"])] += 1
    if source_weights and (D_s != int(moments["D_s"]) or R_a != {str(a): int(n) for a, n in moments["R_a"].items()}):
        raise RuntimeError("triple eligibility D/R differs from distinct-state moment domain")

    X: dict[str, list[np.ndarray]] = {name: [] for name in MODEL_NAMES}
    Y: list[np.ndarray] = []
    weights: list[float] = []
    weight_sum = Fraction(0, 1)
    rows: list[dict[str, Any]] = []
    record_audit: list[dict[str, Any]] = []
    z_by_record = standardize_records(records, moments)
    for record in sorted(records, key=record_order):
        record_id = str(record["record_id"])
        animal = str(record["animal"])
        states = record["states"]
        zstates = z_by_record[record_id]
        L = len(states)
        T = L - 2
        if T < 1:
            raise RuntimeError(f"record lacks an eligible triple: {record_id}")
        row_weight: Fraction | None = None
        pair_weight: Fraction | None = None
        if source_weights:
            row_weight = Fraction(1, D_s * int(R_a[animal]) * T)
            pair_weight = Fraction(1, D_s * int(R_a[animal]))
        for j in range(1, L - 1):
            z_prev = zstates[j - 1]
            z_current = zstates[j]
            z_next = zstates[j + 1]
            m = (z_current + z_prev) / math.sqrt(2.0)
            d = (z_current - z_prev) / math.sqrt(2.0)
            X["C_current_only"].append(z_current)
            X["M_unordered_sum"].append(m)
            X["O_ordered_sum_difference"].append(np.concatenate((m, d)))
            Y.append(z_next)
            if source_weights:
                assert row_weight is not None and pair_weight is not None
                weights.append(float(row_weight))
                weight_sum += row_weight
            prev_state = states[j - 1]
            current_state = states[j]
            next_state = states[j + 1]
            rows.append(
                {
                    "record_id": record_id,
                    "trace_id": str(record["trace_id"]),
                    "animal": animal,
                    "AN": int(record["AN"]),
                    "neuron": str(record["neuron"]),
                    "j": j,
                    "triple_id": f"{record['trace_id']}|triple_current={j}",
                    "previous_state": str(prev_state["state_id"]),
                    "input_state": str(current_state["state_id"]),
                    "target_state": str(next_state["state_id"]),
                    "z_previous": z_prev,
                    "z_current": z_current,
                    "z_next": z_next,
                    "m_unordered": m,
                    "d_ordered": d,
                    "feature_C": z_current,
                    "feature_M": m,
                    "feature_O": np.concatenate((m, d)),
                    "source_row_weight_fraction": fraction_text(row_weight) if row_weight is not None else None,
                }
            )
        record_audit.append(
            {
                "animal": animal,
                "record_id": record_id,
                "trace_id": str(record["trace_id"]),
                "L": L,
                "T_triples": T,
                "R_a": int(R_a[animal]),
                "triple_rows": T,
                "record_weight_fraction": fraction_text(pair_weight) if pair_weight is not None else None,
                "per_triple_weight_fraction": fraction_text(row_weight) if row_weight is not None else None,
            }
        )
        if source_weights and Fraction(T, 1) * row_weight != pair_weight:
            raise RuntimeError(f"triple weights do not sum to record weight for {record_id}")

    if source_weights and weight_sum != Fraction(1, 1):
        raise RuntimeError(f"source triple weights do not sum to one: {weight_sum}")
    X_arrays = {name: np.asarray(values, dtype=np.float64) for name, values in X.items()}
    Y_array = np.asarray(Y, dtype=np.float64)
    if not rows or Y_array.shape != (len(rows), 3):
        raise RuntimeError("invalid triple target matrix")
    if any(X_arrays[name].shape != (len(rows), (6 if name == "O_ordered_sum_difference" else 3)) for name in MODEL_NAMES):
        raise RuntimeError("invalid triple predictor matrix geometry")
    weight_array = np.asarray(weights, dtype=np.float64) if source_weights else None
    if source_weights and (weight_array is None or len(weight_array) != len(rows) or abs(float(weight_array.sum()) - 1.0) > 3e-14):
        raise RuntimeError("invalid source triple weights")
    return {
        "X": X_arrays,
        "Y": Y_array,
        "weights": weight_array,
        "rows": rows,
        "record_audit": record_audit,
        "D_s": D_s,
        "donors": donors,
        "R_a": dict(R_a),
        "weight_sum_fraction": fraction_text(weight_sum) if source_weights else None,
    }


def score_record_rows(helper: Any, fit: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], model: str) -> tuple[float, list[dict[str, Any]]]:
    losses: list[float] = []
    details: list[dict[str, Any]] = []
    feature_key = {"C_current_only": "feature_C", "M_unordered_sum": "feature_M", "O_ordered_sum_difference": "feature_O"}[model]
    for row in rows:
        prediction = helper.predict(fit, row[feature_key])
        loss = helper.mseeq(row["z_next"], prediction)
        if not math.isfinite(loss) or not np.isfinite(prediction).all():
            raise RuntimeError("nonfinite triple validation/target loss")
        losses.append(loss)
        details.append({"row": row, "prediction": prediction, "loss": loss})
    if not losses:
        raise RuntimeError("record has no triple rows to score")
    return float(np.mean(losses)), details


def choose_model_lambda(
    helper: Any, source_records: Sequence[Mapping[str, Any]], model: str
) -> dict[str, Any]:
    donors = sorted({str(record["animal"]) for record in source_records}, key=natural_animal)
    if len(donors) < 2:
        return {"status": "tuning_unsupported", "reason": "fewer_than_two_inner_validation_animals", "donors": donors}
    records_by_animal: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in source_records:
        records_by_animal[str(record["animal"])].append(record)
    candidate_losses = {repr(float(lam)): {} for lam in LAMBDA_GRID}
    inner_audits: dict[str, Any] = {}
    for validation_animal in donors:
        training_records = [record for record in source_records if str(record["animal"]) != validation_animal]
        validation_records = records_by_animal[validation_animal]
        moments = helper.source_moments(training_records)
        training = build_triple_rows(training_records, moments, source_weights=True)
        validation = build_triple_rows(validation_records, moments, source_weights=False)
        inner_audits[validation_animal] = {
            "D_s": int(moments["D_s"]),
            "donors": moments["donors"],
            "R_a": moments["R_a"],
            "training_record_ids": [str(record["record_id"]) for record in sorted(training_records, key=record_order)],
            "normalizer": {
                "mean": moments["mean"].tolist(),
                "scale": moments["scale"].tolist(),
                "distinct_source_blocks": int(moments["block_count"]),
                "weight_sum_fraction": moments["weight_sum_fraction"],
            },
            "source_triple_rows": int(training["Y"].shape[0]),
            "source_weight_sum_fraction": training["weight_sum_fraction"],
            "source_record_weight_audit": training["record_audit"],
            "validation_record_ids": [str(record["record_id"]) for record in sorted(validation_records, key=record_order)],
            "validation_triple_rows": int(validation["Y"].shape[0]),
        }
        for lam in LAMBDA_GRID:
            fit = helper.fit_affine_ridge(training["X"][model], training["Y"], training["weights"], float(lam))
            if fit.get("status") != "ok":
                candidate_losses[repr(float(lam))][validation_animal] = None
                continue
            per_record = [score_record_rows(helper, fit, [row for row in validation["rows"] if row["record_id"] == str(record["record_id"])], model)[0] for record in validation_records]
            candidate_losses[repr(float(lam))][validation_animal] = float(np.mean(per_record))

    incomplete = [
        {"lambda": lam, "validation_animal": animal, "loss": loss}
        for lam, by_animal in candidate_losses.items()
        for animal, loss in by_animal.items()
        if not isinstance(loss, (int, float)) or not math.isfinite(float(loss))
    ]
    expected_animals = set(donors)
    if incomplete or any(set(by_animal) != expected_animals for by_animal in candidate_losses.values()):
        return {
            "status": "tuning_unsupported",
            "reason": "incomplete_candidate_validation_grid",
            "donors": donors,
            "candidate_validation_losses": candidate_losses,
            "inner_source_audits": inner_audits,
            "incomplete_cells": incomplete,
        }
    means = {lam: float(np.mean([by_animal[animal] for animal in donors])) for lam, by_animal in candidate_losses.items()}
    best_loss = min(means.values())
    tied = [float(lam) for lam, loss in means.items() if loss == best_loss]
    selected = max(tied)
    return {
        "status": "selected",
        "reason": None,
        "donors": donors,
        "candidate_validation_losses": candidate_losses,
        "animal_equal_mean_losses": means,
        "selected_lambda": selected,
        "selected_cv_loss": best_loss,
        "tie_rule": "largest exact-tied lambda",
        "incomplete_cells": [],
        "inner_source_audits": inner_audits,
    }


def output_fit(fit: Mapping[str, Any], source_rows: int, weights: np.ndarray, X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    slope = np.asarray(fit["slope_output_input"], dtype=np.float64)
    intercept = np.asarray(fit["intercept"], dtype=np.float64)
    residual = Y - (intercept[None, :] + X @ slope.T)
    weighted_sse = float(np.sum(weights[:, None] * residual**2))
    penalty = float(float(fit["lambda"]) * np.sum(slope**2))
    if abs(weighted_sse - float(fit["weighted_sse"])) > 2e-12 or abs(penalty - float(fit["penalty"])) > 2e-12:
        raise RuntimeError("weighted ridge objective/invariant mismatch")
    return {
        "status": fit["status"],
        "lambda": float(fit["lambda"]),
        "intercept": intercept.tolist(),
        "slope_output_input": slope.tolist(),
        "rank": int(fit["rank"]),
        "source_triple_rows": int(source_rows),
        "weighted_sse": weighted_sse,
        "penalty": penalty,
        "objective": weighted_sse + penalty,
    }


def old_h2_invariant(old_fold: Mapping[str, Any], source: Mapping[str, Any], source_mean: np.ndarray, tolerance: float = TOL) -> dict[str, Any]:
    old_rows = old_fold.get("source", {}).get("source_pairs", {}).get("2", [])
    old_by_key: dict[tuple[str, int], float] = {}
    for item in old_rows:
        pair = item["pair"]
        old_by_key[(str(pair["record_id"]), int(pair["target_index"]))] = float(item["weight"])
    new_by_key: dict[tuple[str, int], float] = {}
    for row, weight in zip(source["rows"], source["weights"]):
        target_index = int(row["j"]) + 1
        new_by_key[(str(row["record_id"]), target_index)] = float(weight)
    if set(old_by_key) != set(new_by_key):
        return {"target_key_match": False, "weight_max_abs_diff": None, "mean_max_abs_diff": None, "status": "target_mask_mismatch"}
    weight_diff = max((abs(old_by_key[key] - new_by_key[key]) for key in old_by_key), default=0.0)
    old_mean = np.asarray(old_fold["source"]["source_target_mean"]["h2"], dtype=np.float64)
    mean_diff = float(np.max(np.abs(source_mean - old_mean)))
    return {
        "target_key_match": True,
        "target_rows": len(new_by_key),
        "weight_max_abs_diff": weight_diff,
        "mean_max_abs_diff": mean_diff,
        "status": "matches" if weight_diff <= tolerance and mean_diff <= tolerance else "numeric_mismatch",
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Fraction):
        return fraction_text(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def main() -> None:
    for path, expected in EXPECTED_SHA.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"pinned input SHA-256 mismatch: {path} {actual} != {expected}")
    helper = load_independent_helper()
    helper.verify_pins()
    source_plan = helper.read_json(SOURCE_PLAN_PATH)
    state_cache = helper.read_json(STATE_CACHE_PATH)
    old = helper.read_json(OLD_CARD3_PATH)
    label_status_counts = Counter(
        label["status"]
        for record_meta in source_plan["records"]
        for label in record_meta["labels"]["literal_primary_rows"].values()
    )
    record_slot_count = sum(len(record_meta["labels"]["literal_primary_rows"]) for record_meta in source_plan["records"])
    if record_slot_count != 80 or label_status_counts != {"present": 65, "missing_label": 15}:
        raise RuntimeError(f"unexpected fixed label coverage: slots={record_slot_count}, statuses={dict(label_status_counts)}")
    records, _, units_by_id = helper.build_cohort(source_plan, state_cache)
    groups = helper.group_records(records)
    old_folds = {str(fold["target_unit_id"]): fold for fold in old["folds"]}
    if set(old_folds) != set(units_by_id):
        raise RuntimeError("pinned old Card 3 unit slots differ from frozen metadata")

    triple_count_by_trace = {record["trace_id"]: len(record["states"]) - 2 for record in records}
    length_distribution = Counter(str(len(record["states"])) for record in records)
    if sum(triple_count_by_trace.values()) != 100 or len(records) != 65:
        raise RuntimeError("frozen triple count/cohort differs from 100 rows / 65 traces")
    if sorted(length_distribution.items()) != [("3", 36), ("4", 26), ("6", 3)]:
        raise RuntimeError(f"unexpected trace length distribution: {length_distribution}")

    eye3 = np.eye(3, dtype=np.float64)
    orthogonal = np.block([[eye3, eye3], [eye3, -eye3]]) / math.sqrt(2.0)
    orthogonal_max_abs_diff = float(np.max(np.abs(orthogonal.T @ orthogonal - np.eye(6))))
    if orthogonal_max_abs_diff > 2e-15:
        raise RuntimeError(f"mean/difference transform is not numerically orthogonal: {orthogonal_max_abs_diff}")

    full_units: list[dict[str, Any]] = list(units_by_id.values())
    fold_results: list[dict[str, Any]] = []
    target_predictions: list[dict[str, Any]] = []
    unit_loss_rows: list[dict[str, Any]] = []
    source_triple_rows_total = 0
    outer_model_fits = Counter()
    inner_model_cells = Counter()
    selected_lambda_counts: dict[str, dict[str, int]] = {model: {repr(float(lam)): 0 for lam in LAMBDA_GRID} for model in MODEL_NAMES}
    old_mean_max = old_weight_max = 0.0
    old_mask_matches = 0

    for unit_id, unit in units_by_id.items():
        animal, an, neuron = str(unit["animal"]), int(unit["AN"]), str(unit["neuron"])
        target_records = [record for record in groups[(an, neuron)] if str(record["record_id"]) in set(unit["present_record_ids"])]
        fold: dict[str, Any] = {
            "target_unit_id": unit_id,
            "animal": animal,
            "AN": an,
            "neuron": neuron,
            "status": unit["status"],
            "expected_record_ids": list(unit["expected_record_ids"]),
            "present_record_ids": list(unit["present_record_ids"]),
            "target_triple_count": sum(len(record["states"]) - 2 for record in target_records),
            "source": None,
            "inner_cv": None,
            "models": None,
            "record_losses": None,
            "unit_values": None,
            "old_h2_source_mean_invariant": None,
            "predictions": [],
        }
        unit_values: dict[str, float | None] = {name: None for name in (*MODEL_NAMES, *BASELINES, "delta_OC", "delta_OM")}
        if unit["status"] == "unsupported_no_present_record":
            if target_records:
                raise RuntimeError(f"unsupported unit unexpectedly has target traces: {unit_id}")
            fold["unit_values"] = unit_values
            fold_results.append(fold)
            unit_loss_rows.append({"target_unit_id": unit_id, "animal": animal, "AN": an, "neuron": neuron, "status": unit["status"], "values": unit_values})
            continue
        if not target_records:
            raise RuntimeError(f"scored unit has no target records: {unit_id}")

        source_records = [record for record in groups[(an, neuron)] if str(record["animal"]) != animal and len(record["states"]) >= 3]
        source_records.sort(key=record_order)
        if not source_records:
            raise RuntimeError(f"outer triple source empty for {unit_id}")
        moments = helper.source_moments(source_records)
        source = build_triple_rows(source_records, moments, source_weights=True)
        target = build_triple_rows(target_records, moments, source_weights=False)
        if len(source["rows"]) == 0 or len(target["rows"]) != int(fold["target_triple_count"]):
            raise RuntimeError(f"source/target triple row mismatch for {unit_id}")
        source_triple_rows_total += len(source["rows"])
        source_target_mean = np.sum(source["weights"][:, None] * source["Y"], axis=0) / float(source["weights"].sum())
        old_invariant = old_h2_invariant(old_folds[unit_id], source, source_target_mean)
        if old_invariant["status"] != "matches":
            raise RuntimeError(f"triplet target-mean vs old h2 invariant failed for {unit_id}: {old_invariant}")
        old_mean_max = max(old_mean_max, float(old_invariant["mean_max_abs_diff"]))
        old_weight_max = max(old_weight_max, float(old_invariant["weight_max_abs_diff"]))
        old_mask_matches += 1

        inner_cv: dict[str, Any] = {"models": {}, "shared_inner_source_audits": None}
        model_selection: dict[str, Any] = {}
        for model in MODEL_NAMES:
            selection = choose_model_lambda(helper, source_records, model)
            model_selection[model] = selection
            if selection["status"] != "selected":
                raise RuntimeError(f"independent tuning unsupported for {unit_id}/{model}: {selection.get('reason')}")
            selected_lambda_counts[model][repr(float(selection["selected_lambda"]))] += 1
            inner_model_cells[model] += sum(len(by_animal) for by_animal in selection["candidate_validation_losses"].values())
            inner_cv["models"][model] = {key: value for key, value in selection.items() if key != "inner_source_audits"}
        # Same source moments and eligible triples for all families; retain one independent audit copy.
        inner_cv["shared_inner_source_audits"] = model_selection[MODEL_NAMES[0]]["inner_source_audits"]
        for model in MODEL_NAMES[1:]:
            other = model_selection[model]["inner_source_audits"]
            if other != inner_cv["shared_inner_source_audits"]:
                raise RuntimeError(f"model-specific inner source domains differ for {unit_id}/{model}")

        model_fits: dict[str, Any] = {}
        predictions_by_name: dict[str, dict[str, np.ndarray]] = {model: {} for model in MODEL_NAMES}
        model_losses_by_record: dict[str, dict[str, float]] = {model: {} for model in MODEL_NAMES}
        baseline_losses_by_record: dict[str, dict[str, float]] = {name: {} for name in BASELINES}
        target_rows_by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in target["rows"]:
            target_rows_by_record[str(row["record_id"])].append(row)

        losses_by_name: dict[str, dict[str, float]] = {model: {} for model in MODEL_NAMES}
        baseline_row_losses_by_name: dict[str, dict[str, float]] = {name: {} for name in BASELINES}
        for model in MODEL_NAMES:
            lam = float(model_selection[model]["selected_lambda"])
            fit = helper.fit_affine_ridge(source["X"][model], source["Y"], source["weights"], lam)
            if fit.get("status") != "ok":
                raise RuntimeError(f"outer fit failed for {unit_id}/{model}")
            outer_model_fits[model] += 1
            model_fits[model] = output_fit(fit, len(source["rows"]), source["weights"], source["X"][model], source["Y"])
            feature_key = {"C_current_only": "feature_C", "M_unordered_sum": "feature_M", "O_ordered_sum_difference": "feature_O"}[model]
            row_loss_by_record: dict[str, list[float]] = defaultdict(list)
            for row in target["rows"]:
                prediction = helper.predict(fit, row[feature_key])
                loss = helper.mseeq(row["z_next"], prediction)
                if not math.isfinite(loss) or not np.isfinite(prediction).all():
                    raise RuntimeError(f"nonfinite outer triple prediction for {unit_id}/{model}")
                predictions_by_name[model][row["triple_id"]] = prediction
                losses_by_name[model][row["triple_id"]] = loss
                row_loss_by_record[str(row["record_id"])].append(loss)
            model_losses_by_record[model] = {rid: float(np.mean(losses)) for rid, losses in row_loss_by_record.items()}

        for record in target_records:
            rid = str(record["record_id"])
            rows = target_rows_by_record[rid]
            per_record_persistence: list[float] = []
            per_record_mean: list[float] = []
            for row in rows:
                persistence_loss = helper.mseeq(row["z_next"], row["z_current"])
                mean_loss = helper.mseeq(row["z_next"], source_target_mean)
                per_record_persistence.append(persistence_loss)
                per_record_mean.append(mean_loss)
                baseline_row_losses_by_name["persistence_current"][row["triple_id"]] = persistence_loss
                baseline_row_losses_by_name["source_triple_target_mean"][row["triple_id"]] = mean_loss
            baseline_losses_by_record["persistence_current"][rid] = float(np.mean(per_record_persistence))
            baseline_losses_by_record["source_triple_target_mean"][rid] = float(np.mean(per_record_mean))

        for row in target["rows"]:
            triple_id = row["triple_id"]
            model_predictions = {model: predictions_by_name[model][triple_id] for model in MODEL_NAMES}
            loss_map = {model: losses_by_name[model][triple_id] for model in MODEL_NAMES}
            baseline_predictions = {
                "persistence_current": row["z_current"],
                "source_triple_target_mean": source_target_mean,
            }
            baseline_row_losses = {name: baseline_row_losses_by_name[name][triple_id] for name in BASELINES}
            pred_row = {
                "target_unit_id": unit_id,
                "record_id": str(row["record_id"]),
                "trace_id": str(row["trace_id"]),
                "animal": animal,
                "AN": an,
                "neuron": neuron,
                "j": int(row["j"]),
                "triple_id": str(row["triple_id"]),
                "previous_state": str(row["previous_state"]),
                "input_state": str(row["input_state"]),
                "target_state": str(row["target_state"]),
                "z_previous": row["z_previous"],
                "input_z_current": row["z_current"],
                "target_z_next": row["z_next"],
                "m_unordered": row["m_unordered"],
                "d_ordered": row["d_ordered"],
                "predictor_inputs": {model: row[{"C_current_only": "feature_C", "M_unordered_sum": "feature_M", "O_ordered_sum_difference": "feature_O"}[model]] for model in MODEL_NAMES},
                "predictions": {**model_predictions, **baseline_predictions},
                "losses": {**loss_map, **baseline_row_losses},
            }
            fold["predictions"].append(pred_row)
            target_predictions.append(pred_row)

        for model in MODEL_NAMES:
            unit_values[model] = float(np.mean(list(model_losses_by_record[model].values())))
        for baseline in BASELINES:
            unit_values[baseline] = float(np.mean(list(baseline_losses_by_record[baseline].values())))
        unit_values["delta_OC"] = float(unit_values["O_ordered_sum_difference"] - unit_values["C_current_only"])
        unit_values["delta_OM"] = float(unit_values["O_ordered_sum_difference"] - unit_values["M_unordered_sum"])
        fold["source"] = {
            "D_s": int(moments["D_s"]),
            "donors": moments["donors"],
            "R_a": moments["R_a"],
            "normalizer": {
                "mean": moments["mean"].tolist(),
                "scale": moments["scale"].tolist(),
                "distinct_source_blocks": int(moments["block_count"]),
                "weight_sum_fraction": moments["weight_sum_fraction"],
            },
            "triple_rows": int(len(source["rows"])),
            "triple_weight_sum": float(source["weights"].sum()),
            "triple_weight_sum_fraction": source["weight_sum_fraction"],
            "record_weight_audit": source["record_audit"],
            "source_triple_target_mean": source_target_mean.tolist(),
            "source_triple_target_mean_from_old_h2": old_folds[unit_id]["source"]["source_target_mean"]["h2"],
        }
        fold["inner_cv"] = inner_cv
        fold["models"] = {
            model: {
                "lambda_selection": {key: value for key, value in model_selection[model].items() if key != "inner_source_audits"},
                "fit": model_fits[model],
                "record_losses": model_losses_by_record[model],
            }
            for model in MODEL_NAMES
        }
        fold["record_losses"] = {
            **model_losses_by_record,
            **baseline_losses_by_record,
        }
        fold["unit_values"] = unit_values
        fold["old_h2_source_mean_invariant"] = old_invariant
        fold_results.append(fold)
        unit_loss_rows.append({"target_unit_id": unit_id, "animal": animal, "AN": an, "neuron": neuron, "status": unit["status"], "values": unit_values})

    # All three models and both baselines have identical support, then aggregate with the frozen hierarchy.
    unit_values_by_name = {name: {row["target_unit_id"]: row["values"][name] for row in unit_loss_rows} for name in (*MODEL_NAMES, *BASELINES, "delta_OC", "delta_OM")}
    aggregate: dict[str, Any] = {}
    summaries: dict[str, Any] = {}
    for name, values in unit_values_by_name.items():
        animals, scored_unit_counts = helper.aggregate_units(full_units, values)
        animal_values = [animals[a] for a in sorted(animals, key=natural_animal)]
        aggregate[name] = animals
        summaries[name] = {
            "animals": len(animals),
            "mean": float(np.mean(animal_values)) if animal_values else None,
            "median": float(np.median(animal_values)) if animal_values else None,
            "scored_units": int(sum(scored_unit_counts.values())),
            "animal_losses": animals,
        }

    # Stratum means are descriptive only and never gates.
    strata: dict[str, Any] = {}
    for an, neuron in sorted(groups, key=lambda key: (key[0], key[1])):
        ids = [u["target_unit_id"] for u in full_units if int(u["AN"]) == an and str(u["neuron"]) == neuron]
        row = {"AN": an, "neuron": neuron, "expected_units": len(ids)}
        for name, values in unit_values_by_name.items():
            available = [values[unit_id] for unit_id in ids if values[unit_id] is not None]
            row[name] = float(np.mean(available)) if available else None
            row[f"{name}_scored_units"] = len(available)
        strata[f"AN={an}|neuron={neuron}"] = row

    prediction_keys = {(row["record_id"], row["j"], row["target_state"]) for row in target_predictions}
    if len(target_predictions) != 100 or len(prediction_keys) != 100:
        raise RuntimeError(f"expected 100 triple rows with all three model predictions, got {len(target_predictions)} rows")
    if len([row for row in unit_loss_rows if row["status"] == "scored"]) != 63 or len(unit_loss_rows) != 76:
        raise RuntimeError("unexpected triple target unit coverage")
    if any(summaries[name]["animals"] != 17 for name in (*MODEL_NAMES, *BASELINES, "delta_OC", "delta_OM")):
        raise RuntimeError("a primary triple score did not retain all 17 animals")
    if any(inner_model_cells[model] != 2772 for model in MODEL_NAMES):
        raise RuntimeError(f"unexpected inner CV cell count: {dict(inner_model_cells)}")
    if any(outer_model_fits[model] != 63 for model in MODEL_NAMES):
        raise RuntimeError(f"unexpected outer fit count: {dict(outer_model_fits)}")
    if old_mask_matches != 63:
        raise RuntimeError(f"old h2 source-target mean/mask invariant failed on {63-old_mask_matches} scored units")
    record23_source_audit = []
    for fold in fold_results:
        if int(fold["AN"]) != 0 or str(fold["neuron"]) != "ASER" or fold["status"] != "scored":
            continue
        source = fold["source"]
        records23 = [record for record in source["record_weight_audit"] if str(record["record_id"]) == "23"]
        records24 = [record for record in source["record_weight_audit"] if str(record["record_id"]) == "24"]
        if fold["animal"] == "23":
            if str(23) in source["R_a"] or records23 or records24:
                raise RuntimeError("held-out animal 23 ASER records leaked into triple source")
            record23_source_audit.append({"target_unit_id": fold["target_unit_id"], "D_s": source["D_s"], "R_23": None, "record_ids_from_donor23": []})
        else:
            if source["R_a"].get("23") != 1 or len(records23) != 1 or records24:
                raise RuntimeError(f"animal 23 ASER availability/missing-repeat domain mismatch in {fold['target_unit_id']}")
            record23_source_audit.append({
                "target_unit_id": fold["target_unit_id"],
                "D_s": source["D_s"],
                "R_23": source["R_a"]["23"],
                "record_ids_from_donor23": [str(record["record_id"]) for record in records23],
                "record23_weight_fraction": records23[0]["record_weight_fraction"],
            })
    if len(record23_source_audit) != 8:
        raise RuntimeError(f"expected eight AN0 ASER unit folds in record 23 audit, got {len(record23_source_audit)}")

    result = {
        "schema": "toyoshima_temporal_order_round_card3_independent_reference_v1",
        "status": "reference_ready_formal_review_waits_for_parent_producer_full",
        "inputs": {
            str(path.relative_to(ROOT)): sha256(path) for path in EXPECTED_SHA
        },
        "independent_helper": {
            "path": str(HELPER_PATH.relative_to(ROOT)),
            "sha256": sha256(HELPER_PATH),
            "implementation": "accepted generic weighted-centering / QR affine ridge, accepts p=3 or p=6 and q=3; no producer numerical module imported",
        },
        "method": {
            "triple_mask": "j>=1; rows (S[j-1],S[j],S[j+1]); input uses only previous/current; target is next; no h2 or full-record/future mean",
            "row_counts": "36*(3-2)+26*(4-2)+3*(6-2)=100; 36 L3 + 26 L4 + 3 L6 traces",
            "source_normalizer": "distinct source state blocks only, donor -> eligible available present records -> blocks, ddof=0; rebuilt using inner training donors on every validation split",
            "source_weights": "record total 1/(D_s*R_a); each of T=L-2 triples receives 1/T of record weight",
            "C": "feature z_current, affine output z_next",
            "M": "feature (z_current+z_previous)/sqrt(2), affine output z_next",
            "O": "features [(z_current+z_previous)/sqrt(2),(z_current-z_previous)/sqrt(2)], six-input / three-output affine ridge; all six slopes Frobenius-penalized, intercept unpenalized",
            "objective": "sum_i w_i ||y_i-b-A x_i||^2 + lambda ||A||_F^2; report MSE3 mean across three output components",
            "lambda": "own source-animal LOAO lambda separately for C/M/O; six frozen candidates; forward same-mask validation; strict complete-grid policy; exact ties choose largest lambda",
            "baselines": "same-mask persistence z_current and source-only weighted triple-target mean; no target/future record statistics",
            "primary_contrasts": "animal-equal mean delta_OC=L_O-L_C and delta_OM=L_O-L_M; negative is lower O loss; no majority/median/stratum PASS",
            "old_h2_invariant": "new triple target states and source weights exactly equal old h2 target states/weights; source triple-target-mean independently recomputed and checked against old h2 mean; old T2/persistence are not reused as C or persistence",
        },
        "geometry": {
            "feature_dimensions": {"C_current_only": 3, "M_unordered_sum": 3, "O_ordered_sum_difference": 6},
            "output_dimension": 3,
            "orthogonal_transform_max_abs_error": orthogonal_max_abs_diff,
            "intercept_unpenalized": True,
            "O_all_six_slopes_penalized": True,
            "M_is_O_with_difference_slopes_zero": True,
        },
        "coverage": {
            "records_present": len(records),
            "trace_length_distribution": dict(sorted(length_distribution.items(), key=lambda item: int(item[0]))),
            "triple_targets_full_cohort": 100,
            "triple_rows_by_trace_length": {"L3": 36, "L4": 52, "L6": 12},
            "record_slots": record_slot_count,
            "missing_label_traces": int(label_status_counts["missing_label"]),
            "unit_slots": len(full_units),
            "scored_units": sum(unit["status"] == "scored" for unit in full_units),
            "unsupported_no_present_record": sum(unit["status"] == "unsupported_no_present_record" for unit in full_units),
            "animals": len({str(unit["animal"]) for unit in full_units}),
            "strata": len(groups),
            "outer_fits_by_model": dict(outer_model_fits),
            "source_triple_rows_across_63_outer_fits": source_triple_rows_total,
            "forward_predictions_by_model": {model: 100 for model in MODEL_NAMES},
            "source_only_inner_cv_cells_by_model": dict(inner_model_cells),
            "source_only_inner_splits_shared": 462,
            "old_h2_source_mean_invariant_scored_units": old_mask_matches,
            "old_h2_source_target_mean_max_abs_difference": old_mean_max,
            "old_h2_source_weight_max_abs_difference": old_weight_max,
        },
        "record23_AN0_ASER_source_audit": record23_source_audit,
        "selected_lambda_counts": selected_lambda_counts,
        "animal_equal_summary": summaries,
        "animal_equal_losses": aggregate,
        "stratum_rows": strata,
        "folds": fold_results,
        "unit_rows": unit_loss_rows,
        "target_predictions": target_predictions,
        "formal_review": {
            "producer_card3_full_compared": False,
            "producer_card3_result_read": False,
            "formal_review_trigger": "Parent confirms producer Card 3 full result and receipt are complete.",
        },
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(to_jsonable(result), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "status": result["status"],
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
        "coverage": result["coverage"],
        "selected_lambda_counts": result["selected_lambda_counts"],
        "primary_contrasts": {name: result["animal_equal_summary"][name] for name in ("delta_OC", "delta_OM")},
        "old_h2_invariant": {"scored_units": old_mask_matches, "max_mean_abs_diff": old_mean_max, "max_weight_abs_diff": old_weight_max},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

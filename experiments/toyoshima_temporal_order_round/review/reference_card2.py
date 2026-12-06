#!/usr/bin/env python3
"""Independent Card 2 reverse-source / forward-target reference.

Uses only pinned cache/metadata and the independent Card 1 helper. It imports
no producer module/function and does not read producer Card 2 outputs. Run with
``python -B``; writes only review/reference_card2.json.
"""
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
OLD_PROTOCOL_PATH = ROOT / "experiments/toyoshima_predictive_state_round/protocol.json"
SOURCE_PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
DESIGN_PATH = ROUND / "DESIGN.zh-CN.md"
PROTOCOL_PATH = ROUND / "protocol.json"
CARD1_HELPER_PATH = HERE / "reference_card1.py"
OUTPUT_PATH = HERE / "reference_card2.json"
EXPECTED_SHA = {
    STATE_CACHE_PATH: "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    OLD_CARD3_PATH: "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    OLD_PROTOCOL_PATH: "dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb",
    SOURCE_PLAN_PATH: "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
    DESIGN_PATH: "912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5",
    PROTOCOL_PATH: "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
}
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
TOL = 3e-10


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_independent_helper():
    spec = importlib.util.spec_from_file_location("toyoshima_card1_independent_reference", CARD1_HELPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load independent Card 1 helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def natural_animal(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return 2**31 - 1, value


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def make_reverse_arrays(
    records: Sequence[Mapping[str, Any]], moments: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build reversed source h1 rows using equal record/transition weights."""
    if not records:
        raise RuntimeError("reverse h1 source has no eligible records")
    D = int(moments["D_s"])
    R = {str(a): int(n) for a, n in moments["R_a"].items()}
    mean = np.asarray(moments["mean"], dtype=np.float64)
    scale = np.asarray(moments["scale"], dtype=np.float64)
    donors = {str(record["animal"]) for record in records}
    if donors != set(moments["donors"]):
        raise RuntimeError("moment donor set differs from reverse h1 source records")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    weights: list[float] = []
    record_audit: list[dict[str, Any]] = []
    weight_sum = Fraction(0, 1)
    for record in records:
        animal = str(record["animal"])
        states = record["states"]
        L = len(states)
        J = L - 1
        if J < 1:
            raise RuntimeError(f"record lacks an h1 transition: {record['record_id']}")
        record_weight = Fraction(1, D * R[animal])
        transition_weight = record_weight / J
        for j in range(J):
            # Reverse source orientation only: X=Z[j+1], Y=Z[j].
            xs.append((states[j + 1]["raw"] - mean) / scale)
            ys.append((states[j]["raw"] - mean) / scale)
            weights.append(float(transition_weight))
            weight_sum += transition_weight
        if Fraction(J, 1) * transition_weight != record_weight:
            raise RuntimeError(f"h1 transition weights do not sum to record weight: {record['record_id']}")
        record_audit.append(
            {
                "animal": animal,
                "record_id": str(record["record_id"]),
                "trace_id": str(record["trace_id"]),
                "L": L,
                "J_h1": J,
                "R_a": R[animal],
                "h1_rows": J,
                "record_weight_fraction": fraction_text(record_weight),
                "per_h1_row_weight_fraction": fraction_text(transition_weight),
            }
        )
    if weight_sum != Fraction(1, 1):
        raise RuntimeError(f"reverse h1 source weights do not sum to one: {weight_sum}")
    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if X.shape != Y.shape or X.shape[1:] != (3,) or len(w) != X.shape[0]:
        raise RuntimeError("invalid reversed h1 design arrays")
    if abs(float(w.sum()) - 1.0) > 3e-14:
        raise RuntimeError(f"reverse h1 pair weights do not sum to one: {w.sum()}")
    return X, Y, w, record_audit


def score_forward_record(
    helper: Any,
    fit: Mapping[str, Any],
    record: Mapping[str, Any],
    moments: Mapping[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    """Score the reverse-trained map on actual forward held-out h1 rows."""
    mean = np.asarray(moments["mean"], dtype=np.float64)
    scale = np.asarray(moments["scale"], dtype=np.float64)
    states = record["states"]
    rows: list[dict[str, Any]] = []
    losses: list[float] = []
    for j in range(len(states) - 1):
        x = (states[j]["raw"] - mean) / scale
        y = (states[j + 1]["raw"] - mean) / scale
        prediction = helper.predict(fit, x)
        loss = helper.mseeq(y, prediction)
        if not math.isfinite(loss) or not np.isfinite(prediction).all():
            raise RuntimeError("nonfinite forward h1 score in Card 2 reference")
        losses.append(loss)
        rows.append(
            {
                "record_id": str(record["record_id"]),
                "trace_id": str(record["trace_id"]),
                "animal": str(record["animal"]),
                "AN": int(record["AN"]),
                "neuron": str(record["neuron"]),
                "j": j,
                "input_state": states[j]["state_id"],
                "target_state": states[j + 1]["state_id"],
                "input_z": x.tolist(),
                "target_z": y.tolist(),
                "prediction_R": prediction.tolist(),
                "mse3_R": loss,
            }
        )
    return float(np.mean(losses)), rows


def select_reverse_lambda(
    helper: Any,
    source_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Own lambda: reversed inner training, forward h1 validation risk."""
    donors = sorted({str(record["animal"]) for record in source_records}, key=natural_animal)
    if len(donors) < 2:
        raise RuntimeError("inner LOAO requires at least two source validation animals")
    by_donor: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in source_records:
        by_donor[str(record["animal"])].append(record)

    candidate_rows: dict[str, Any] = {repr(float(lam)): {} for lam in LAMBDA_GRID}
    inner_audits: dict[str, Any] = {}
    for validation_animal in donors:
        training_records = [r for r in source_records if str(r["animal"]) != validation_animal]
        validation_records = by_donor[validation_animal]
        inner_moments = helper.source_moments(training_records)
        X, Y, weights, record_audit = make_reverse_arrays(training_records, inner_moments)
        inner_audits[validation_animal] = {
            "D_s": int(inner_moments["D_s"]),
            "donors": inner_moments["donors"],
            "R_a": inner_moments["R_a"],
            "training_record_ids": [str(r["record_id"]) for r in training_records],
            "normalizer": {
                "mean": inner_moments["mean"].tolist(),
                "scale": inner_moments["scale"].tolist(),
                "distinct_source_blocks": int(inner_moments["block_count"]),
                "weight_sum_fraction": inner_moments["weight_sum_fraction"],
            },
            "reverse_source_h1_rows": int(X.shape[0]),
            "reverse_source_pair_weight_sum": float(weights.sum()),
            "record_weight_audit": record_audit,
        }
        for lam in LAMBDA_GRID:
            fit = helper.fit_affine_ridge(X, Y, weights, float(lam))
            if fit.get("status") != "ok":
                candidate_rows[repr(float(lam))][validation_animal] = None
                continue
            per_record = [score_forward_record(helper, fit, r, inner_moments)[0] for r in validation_records]
            candidate_rows[repr(float(lam))][validation_animal] = float(np.mean(per_record))

    # Strict frozen failure policy: no candidate/validation omissions or nonfinite scores.
    incomplete_cells = [
        {"lambda": key, "validation_animal": animal, "loss": value}
        for key, by_animal in candidate_rows.items()
        for animal, value in by_animal.items()
        if not isinstance(value, (int, float)) or not math.isfinite(float(value))
    ]
    if incomplete_cells or any(set(by_animal) != set(donors) for by_animal in candidate_rows.values()):
        return {
            "status": "tuning_unsupported",
            "reason": "incomplete_candidate_validation_grid",
            "donors": donors,
            "candidate_validation_losses": candidate_rows,
            "inner_source_audits": inner_audits,
            "incomplete_cells": incomplete_cells,
            "selected_lambda": None,
            "selected_cv_loss": None,
        }
    mean_loss = {
        key: float(np.mean([candidate_rows[key][animal] for animal in donors]))
        for key in candidate_rows
    }
    best = min(mean_loss.values())
    tied = [float(key) for key, value in mean_loss.items() if value == best]
    selected = max(tied)
    return {
        "status": "selected",
        "reason": None,
        "donors": donors,
        "candidate_validation_losses": candidate_rows,
        "animal_equal_mean_losses": mean_loss,
        "inner_source_audits": inner_audits,
        "incomplete_cells": [],
        "selected_lambda": selected,
        "selected_cv_loss": best,
        "tie_rule": "largest exact-tied lambda",
    }


def make_transition_catalog(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for record in records:
        states = record["states"]
        J = len(states) - 1
        per_record = Fraction(1, J)
        for j in range(J):
            catalog.append(
                {
                    "trace_id": str(record["trace_id"]),
                    "animal": str(record["animal"]),
                    "AN": int(record["AN"]),
                    "neuron": str(record["neuron"]),
                    "record_id": str(record["record_id"]),
                    "L": len(states),
                    "J_h1": J,
                    "j": j,
                    "forward_input_state": states[j]["state_id"],
                    "forward_target_state": states[j + 1]["state_id"],
                    "within_record_transition_weight_fraction": fraction_text(per_record),
                }
            )
    if len(catalog) != 165:
        raise RuntimeError(f"forward h1 transition catalog count mismatch: {len(catalog)}")
    return catalog


def unit_order(units_by_id: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(units_by_id[key])
        for key in sorted(
            units_by_id,
            key=lambda value: (
                natural_animal(str(units_by_id[value]["animal"])),
                int(units_by_id[value]["AN"]),
                NEURONS.index(str(units_by_id[value]["neuron"])),
            ),
        )
    ]


def run_reference() -> dict[str, Any]:
    helper = load_independent_helper()
    actual_pins = {str(path.relative_to(ROOT)): sha256(path) for path in EXPECTED_SHA}
    for path, expected in EXPECTED_SHA.items():
        if actual_pins[str(path.relative_to(ROOT))] != expected:
            raise RuntimeError(f"pinned input changed: {path}")
    source_plan = load_json(SOURCE_PLAN_PATH)
    state_cache = load_json(STATE_CACHE_PATH)
    old_card3 = load_json(OLD_CARD3_PATH)
    records, _, units_by_id = helper.build_cohort(source_plan, state_cache)
    units = unit_order(units_by_id)
    groups = helper.group_records(records)
    old_folds = {str(fold["target_unit_id"]): fold for fold in old_card3["folds"]}
    if len(records) != 65 or len(units) != 76 or len(old_folds) != 76:
        raise RuntimeError("unexpected pinned Card 2 cohort coverage")
    if Counter(len(record["states"]) for record in records) != {3: 36, 4: 26, 6: 3}:
        raise RuntimeError("unexpected pinned state trace lengths")
    catalog = make_transition_catalog(records)

    R_folds: list[dict[str, Any]] = []
    R_target_rows: list[dict[str, Any]] = []
    R_unit_losses: dict[str, float | None] = {}
    R_baseline_unit_losses: dict[str, dict[str, float | None]] = {}
    source_records_total = 0
    source_h1_rows_total = 0
    target_units_scored = 0

    for unit in units:
        target_id = str(unit["target_unit_id"])
        target_records = [
            record for record in records
            if str(record["animal"]) == str(unit["animal"])
            and int(record["AN"]) == int(unit["AN"])
            and str(record["neuron"]) == str(unit["neuron"])
            and str(record["record_id"]) in set(unit["present_record_ids"])
        ]
        old_fold = old_folds[target_id]
        if not target_records:
            if old_fold.get("h1_status") != "unsupported_no_present_record":
                raise RuntimeError(f"old Card 3 status mismatch for unsupported unit {target_id}")
            R_unit_losses[target_id] = None
            R_baseline_unit_losses[target_id] = {"T1": None, "persistence": None, "source_mean": None}
            R_folds.append(
                {
                    "target_unit_id": target_id,
                    "animal": str(unit["animal"]),
                    "AN": int(unit["AN"]),
                    "neuron": str(unit["neuron"]),
                    "status": "unsupported_no_present_record",
                    "expected_record_ids": unit["expected_record_ids"],
                    "present_record_ids": [],
                    "source": None,
                    "lambda_selection": None,
                    "fit": None,
                    "record_losses_R": {},
                    "unit_loss_R": None,
                    "predictions": [],
                }
            )
            continue

        source_records = [
            record for record in groups[(int(unit["AN"]), str(unit["neuron"]))]
            if str(record["animal"]) != str(unit["animal"])
        ]
        moments = helper.source_moments(source_records)
        selection = select_reverse_lambda(helper, source_records)
        if selection["status"] != "selected":
            R_unit_losses[target_id] = None
            R_baseline_unit_losses[target_id] = {"T1": None, "persistence": None, "source_mean": None}
            R_folds.append(
                {
                    "target_unit_id": target_id,
                    "animal": str(unit["animal"]),
                    "AN": int(unit["AN"]),
                    "neuron": str(unit["neuron"]),
                    "status": "unsupported_tuning",
                    "expected_record_ids": unit["expected_record_ids"],
                    "present_record_ids": unit["present_record_ids"],
                    "source": None,
                    "lambda_selection": selection,
                    "fit": None,
                    "record_losses_R": {},
                    "unit_loss_R": None,
                    "predictions": [],
                }
            )
            continue

        X, Y, weights, source_record_audit = make_reverse_arrays(source_records, moments)
        fit = helper.fit_affine_ridge(X, Y, weights, float(selection["selected_lambda"]))
        if fit.get("status") != "ok":
            raise RuntimeError(f"outer reverse affine fit failed for {target_id}")
        record_losses: dict[str, float] = {}
        target_rows: list[dict[str, Any]] = []
        for record in target_records:
            loss, rows = score_forward_record(helper, fit, record, moments)
            record_losses[str(record["record_id"])] = loss
            target_rows.extend(rows)
        unit_loss = float(np.mean(list(record_losses.values())))
        target_units_scored += 1
        R_unit_losses[target_id] = unit_loss
        R_target_rows.extend(target_rows)
        source_records_total += len(source_records)
        source_h1_rows_total += int(X.shape[0])

        old_baseline = old_fold.get("h1_unit") or {}
        baseline_unit = {
            "T1": old_baseline.get("h1_T1"),
            "persistence": old_baseline.get("h1_persistence"),
            "source_mean": old_baseline.get("h1_source_mean"),
        }
        if any(value is None for value in baseline_unit.values()):
            raise RuntimeError(f"reused h1 baseline missing for {target_id}")
        R_baseline_unit_losses[target_id] = {key: float(value) for key, value in baseline_unit.items()}

        donor_record_weights = {
            str(row["record_id"]): row for row in source_record_audit
        }
        R_folds.append(
            {
                "target_unit_id": target_id,
                "animal": str(unit["animal"]),
                "AN": int(unit["AN"]),
                "neuron": str(unit["neuron"]),
                "status": "ok",
                "expected_record_ids": unit["expected_record_ids"],
                "present_record_ids": unit["present_record_ids"],
                "source": {
                    "D_s": int(moments["D_s"]),
                    "donors": moments["donors"],
                    "R_a": moments["R_a"],
                    "records": source_record_audit,
                    "normalizer": {
                        "mean": moments["mean"].tolist(),
                        "scale": moments["scale"].tolist(),
                        "distinct_source_blocks": int(moments["block_count"]),
                        "weight_sum_fraction": moments["weight_sum_fraction"],
                    },
                    "source_h1_rows": int(X.shape[0]),
                    "source_h1_weight_sum": float(weights.sum()),
                },
                "lambda_selection": selection,
                "fit": {
                    "lambda": float(fit["lambda"]),
                    "b": fit["intercept"].tolist(),
                    "A_output_input": fit["slope_output_input"].tolist(),
                    "rank": int(fit["rank"]),
                    "weighted_sse": float(fit["weighted_sse"]),
                    "penalty": float(fit["penalty"]),
                },
                "record_losses_R": record_losses,
                "unit_loss_R": unit_loss,
                "reused_baseline_unit_losses": R_baseline_unit_losses[target_id],
                "predictions": target_rows,
            }
        )

    if (target_units_scored, len(R_unit_losses), len(R_target_rows)) != (63, 76, 165):
        raise RuntimeError(f"Card 2 reference coverage mismatch: fits={target_units_scored}, units={len(R_unit_losses)}, targets={len(R_target_rows)}")
    if source_h1_rows_total != 1239:
        raise RuntimeError(f"outer source h1 row total mismatch: {source_h1_rows_total}")
    if source_records_total != 482:
        raise RuntimeError(f"outer source record total mismatch: {source_records_total}")

    R_animal, scored_counts = helper.aggregate_units(units, R_unit_losses)
    baseline_animals: dict[str, dict[str, float]] = {}
    for baseline in ("T1", "persistence", "source_mean"):
        values = {key: row[baseline] for key, row in R_baseline_unit_losses.items()}
        animal_values, counts = helper.aggregate_units(units, values)
        baseline_animals[baseline] = animal_values
        if counts != scored_counts:
            raise RuntimeError(f"reused baseline coverage mismatch for {baseline}")

    baseline_fields = helper.verify_old_references(records, groups, units, units_by_id, old_card3)
    if not all(baseline_fields["checks"].values()):
        raise RuntimeError("accepted Card 3 forward h1 reference reconstruction failed")
    baseline_rows = baseline_fields["per_animal_reference_losses"]
    baseline_unit_fields = baseline_fields["per_unit_reference_fields"]
    for unit in units:
        key = str(unit["target_unit_id"])
        old_values = baseline_unit_fields[key]
        for name, old_name in (("T1", "h1_T1"), ("persistence", "h1_persistence"), ("source_mean", "h1_source_mean")):
            left = R_baseline_unit_losses[key][name]
            right = old_values[old_name]
            if left is None and right is None:
                continue
            if left is None or right is None or abs(float(left) - float(right)) > TOL:
                raise RuntimeError(f"Card 2 reused baseline unit differs from Card 3: {key}/{name}")

    lambdas = Counter(repr(float(fold["lambda_selection"]["selected_lambda"])) for fold in R_folds if fold["status"] == "ok")
    loss_summary = {
        "R": {
            "animals": len(R_animal),
            "mean": float(np.mean(list(R_animal.values()))),
            "median": float(np.median(list(R_animal.values()))),
        },
        **{
            name: {
                "animals": len(values),
                "mean": float(np.mean(list(values.values()))),
                "median": float(np.median(list(values.values()))),
            }
            for name, values in baseline_animals.items()
        },
        **{
            f"R_minus_{name}": {
                "animals": len(R_animal),
                "mean": float(np.mean([R_animal[a] - baseline_animals[name][a] for a in R_animal])),
                "median": float(np.median([R_animal[a] - baseline_animals[name][a] for a in R_animal])),
            }
            for name in ("T1", "persistence", "source_mean")
        },
    }
    R23_folds = [
        {
            "target_unit_id": fold["target_unit_id"],
            "D_s": fold["source"]["D_s"],
            "R_23": fold["source"]["R_a"].get("23"),
            "record_ids_from_donor23": [r["record_id"] for r in fold["source"]["records"] if r["animal"] == "23"],
        }
        for fold in R_folds if fold["status"] == "ok" and fold["AN"] == 0 and fold["neuron"] == "ASER"
    ]

    return {
        "schema": "toyoshima_temporal_order_card2_independent_reference_v1",
        "status": "reference_ready_formal_review_waits_for_parent_producer_full",
        "inputs": actual_pins,
        "method": {
            "independent_implementation": "Loads the pinned state cache/source-plan metadata and uses only the independent Card 1 weighted moments and centered-QR affine helper; no producer module/numeric function or Card 2 result is read.",
            "source_orientation": "For each eligible forward source h1 transition, train reverse orientation X=Z_(j+1), Y=Z_j.",
            "source_weights": "D_s eligible source donor animals; R_a donor's available present record-neuron traces; each record total weight 1/(D_s*R_a), and each of its J=L-1 h1 transitions gets 1/J of that record weight.",
            "normalizer": "Distinct source state blocks weighted donor -> available present record -> blocks; weighted population variance ddof=0. Rebuilt using only inner-training donors at every validation split; target records never contribute target statistics.",
            "lambda_selection": "Own lambda per outer fold on the fixed grid. Inner training fits reverse h1 rows; validation risk is actual forward h1 S_j -> S_(j+1), transition-equal within record, record-equal within validation animal, and animal-equal across validation donors. A nonfinite/missing candidate-validation cell makes tuning unsupported; exact ties choose the larger lambda.",
            "outer_target": "Fit reversed source rows, then score forward h1 held-out target rows only. Reuse accepted Card 3 T1, persistence, and sourceTargetMean reference predictions/losses on the identical 165-row mask.",
            "excluded_estimands": ["no inverse or squared map", "no h2", "no all-pairs target score", "no Card 3 fit"],
            "qr_helper": "fit_affine_ridge is the independent weighted-centering/QR helper from reference_card1.py; input and output dimensions remain three.",
        },
        "coverage": {
            "present_traces": len(records),
            "h1_forward_source_rows_once": len(catalog),
            "h1_forward_source_rows_across_63_outer_fits": source_h1_rows_total,
            "source_records_across_63_outer_fits": source_records_total,
            "unit_slots": len(units),
            "outer_R_fits": target_units_scored,
            "forward_target_predictions": len(R_target_rows),
            "unsupported_no_present_record": sum(value is None for value in R_unit_losses.values()),
            "animal_equal_units_scored": len(R_animal),
            "trace_length_distribution": {str(k): int(v) for k, v in Counter(len(record["states"]) for record in records).items()},
        },
        "h1_transition_catalog": catalog,
        "R_folds": R_folds,
        "R_target_predictions": R_target_rows,
        "R_unit_losses": [
            {"target_unit_id": key, "loss_R": R_unit_losses[key], "baseline_unit_losses": R_baseline_unit_losses[key]}
            for key in sorted(R_unit_losses, key=lambda value: (natural_animal(value.split("|", 1)[0].split("=", 1)[1]), value))
        ],
        "animal_equal_losses": {
            "R": R_animal,
            "T1": baseline_animals["T1"],
            "persistence": baseline_animals["persistence"],
            "source_mean": baseline_animals["source_mean"],
        },
        "animal_equal_summary": loss_summary,
        "lambda_counts": {repr(float(lam)): int(lambdas.get(repr(float(lam)), 0)) for lam in LAMBDA_GRID},
        "record23_AN0_ASER_source_audit": R23_folds,
        "reused_card3_h1_reference_reconstruction": {
            "status": baseline_fields["status"],
            "checks": baseline_fields["checks"],
            "forward_h1_rows": baseline_fields["forward_h1_target_rows"],
            "normalizer_max_abs_diff": baseline_fields["normalizer_max_abs_diff_mean_or_scale"],
            "source_target_mean_max_abs_diff": baseline_fields["source_target_mean_max_abs_diff"],
            "target_predictions_are_reused": True,
        },
        "formal_review": {
            "producer_card2_full_compared": False,
            "producer_card2_result_read": False,
            "formal_review_trigger": "Parent confirms producer Card 2 full result and receipt are complete.",
            "card3_fitted": False,
        },
    }


def main() -> None:
    result = run_reference()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "status": result["status"],
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
        "coverage": result["coverage"],
        "lambda_counts": result["lambda_counts"],
        "reference_checks": result["reused_card3_h1_reference_reconstruction"]["checks"],
        "record23_AN0_ASER_source_audits": result["record23_AN0_ASER_source_audit"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Shared frozen-context and row/weight primitives for the operator-transport round.

Card 1 only. All numeric helpers are imported from the prior accepted modules;
this module adds the narrow early/final row builders, early-only moments, and
the record -> unit -> AN -> animal reporting plumbing. No target moments and no
full-trace normalization builder are used here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_state_sufficiency import state_core

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL_REL = "experiments/toyoshima_operator_transport_round/protocol.json"
DESIGN_REL = "experiments/toyoshima_operator_transport_round/DESIGN.zh-CN.md"
PREFLIGHT_REL = "experiments/toyoshima_operator_transport_round/preflight.json"
PREFLIGHT_SCRIPT_REL = "experiments/toyoshima_operator_transport_round/preflight.py"

PROTOCOL_SHA256 = "ff14165cc6405847f0ded321f0d53ddb1c1c912459dd4ca877a1e5a277ad7f53"
DESIGN_SHA256 = "8e643f7a1199f385f74463f0bef114fccf41d45cd26acb04a657a8341c89c294"
PREFLIGHT_SHA256 = "a0f11607801c9503934fb0ee06435c789069805079af406f1c011f6261066c1f"
PREFLIGHT_SCRIPT_SHA256 = "13cfb2f6b4fbf4e79b1cfe4eea75f3c63c00c35aa392d533ce3d6be0d8e04020"

LITERAL_NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
SMOKE_ANIMALS = ("1", "15", "17", "23")
LAMBDA_GRID = core.LAMBDA_GRID
WEIGHT_TOLERANCE = 1e-12
MOMENT_TOLERANCE = 1e-9


class TransportError(RuntimeError):
    pass


@dataclass(frozen=True)
class Context:
    protocol: Mapping[str, Any]
    cache: Mapping[str, Any]
    card3: Mapping[str, Any]
    plan: Mapping[str, Any]
    traces: Mapping[tuple[str, str], tuple[Mapping[str, Any], ...]]
    cohort_records: Mapping[tuple[str, int], tuple[str, ...]]
    record_by_id: Mapping[str, Mapping[str, Any]]
    unit_rows: tuple[Mapping[str, Any], ...]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_sha(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise TransportError(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def build_traces(cache: Mapping[str, Any]) -> dict[tuple[str, str], tuple[Mapping[str, Any], ...]]:
    traces: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for state in cache["states"]:
        if state.get("status") != "ready":
            raise TransportError(f"non-ready cached state: {state.get('block_id')}")
        key = (str(state["record_id"]), str(state["neuron"]))
        traces.setdefault(key, []).append(state)
    for key, values in traces.items():
        values.sort(key=lambda row: int(row["j"]))
        if [int(row["j"]) for row in values] != list(range(len(values))):
            raise TransportError(f"non-contiguous state indices for trace {key}")
        if len(values) < 3:
            raise TransportError(f"trace shorter than three states: {key}")
    return {key: tuple(values) for key, values in traces.items()}


def load_context() -> Context:
    protocol_path = ROOT / PROTOCOL_REL
    _expected_sha(protocol_path, PROTOCOL_SHA256, "protocol")
    _expected_sha(ROOT / DESIGN_REL, DESIGN_SHA256, "design")
    _expected_sha(ROOT / PREFLIGHT_REL, PREFLIGHT_SHA256, "preflight")
    _expected_sha(ROOT / PREFLIGHT_SCRIPT_REL, PREFLIGHT_SCRIPT_SHA256, "preflight script")

    protocol = read_json(protocol_path)
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_NEW_FIT":
        raise TransportError("protocol is not the frozen revision")
    frozen_design = protocol.get("design_sources", {}).get("frozen_design", {})
    if str(frozen_design.get("sha256")) != DESIGN_SHA256:
        raise TransportError("protocol frozen-design pin does not match this design")
    core.verify_protocol_pins(protocol)

    preflight = read_json(ROOT / PREFLIGHT_REL)
    if preflight.get("status") != "PASS" or preflight.get("hard_failures"):
        raise TransportError("metadata preflight is not PASS")

    cache = read_json(core.project_path(str(protocol["pinned_inputs"]["frozen_state_cache"]["path"])))
    card3 = read_json(core.project_path(str(protocol["pinned_inputs"]["accepted_state_round_card3_results"]["path"])))
    plan = read_json(core.project_path(str(protocol["pinned_inputs"]["source_plan"]["path"])))
    if cache.get("schema") != "toyoshima_predictive_state_round_card3_state_cache_v1":
        raise TransportError("unexpected state cache schema")
    if card3.get("schema") != "toyoshima_predictive_state_round_card3_results_v1":
        raise TransportError("unexpected accepted Card 3 schema")

    traces = build_traces(cache)
    cohort_records: dict[tuple[str, int], tuple[str, ...]] = {}
    for key, records in plan["cohort"]["expected_record_repeats_by_animal_an"].items():
        animal, anesthesia = key.split("|")
        cohort_records[(animal, int(anesthesia))] = tuple(str(value) for value in records)
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    unit_rows = tuple(sorted(card3["unit_rows"], key=lambda row: (int(row["animal"]), int(row["AN"]), str(row["neuron"]))))
    if len(unit_rows) != 76 or len(card3["folds"]) != 76:
        raise TransportError("accepted Card 3 does not expose 76 frozen unit slots")
    return Context(
        protocol=protocol,
        cache=cache,
        card3=card3,
        plan=plan,
        traces=traces,
        cohort_records=cohort_records,
        record_by_id=record_by_id,
        unit_rows=unit_rows,
    )


def donor_records(context: Context, unit: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Same-AN, same-neuron, other physical animal; >=3 present states only."""
    animal = str(unit["animal"])
    anesthesia = int(unit["AN"])
    neuron = str(unit["neuron"])
    donors: dict[str, tuple[str, ...]] = {}
    for (candidate, candidate_an), records in context.cohort_records.items():
        if candidate_an != anesthesia or candidate == animal:
            continue
        available = [record for record in records if (record, neuron) in context.traces and len(context.traces[(record, neuron)]) >= 3]
        if available:
            donors[candidate] = tuple(sorted(available, key=int))
    return dict(sorted(donors.items(), key=lambda item: int(item[0])))


def target_records(context: Context, unit: Mapping[str, Any]) -> tuple[str, ...]:
    animal = str(unit["animal"])
    anesthesia = int(unit["AN"])
    neuron = str(unit["neuron"])
    records = context.cohort_records[(animal, anesthesia)]
    return tuple(record for record in records if (record, neuron) in context.traces and len(context.traces[(record, neuron)]) >= 3)


def trace_row(record_id: str, neuron: str, traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]], kind: str) -> dict[str, Any]:
    states = traces[(str(record_id), neuron)]
    length = len(states)
    if length < 3:
        raise TransportError(f"trace shorter than three states: {record_id}|{neuron}")
    if kind == "early":
        input_index, target_index = 0, 1
    elif kind == "final":
        input_index, target_index = length - 2, length - 1
    else:
        raise TransportError(f"unknown row kind: {kind}")
    return {
        "row_id": f"record={record_id}|neuron={neuron}|transition={kind}",
        "record_id": str(record_id),
        "neuron": neuron,
        "kind": kind,
        "L": length,
        "input_index": int(input_index),
        "target_index": int(target_index),
        "input_raw": tuple(float(value) for value in states[input_index]["raw"]),
        "target_raw": tuple(float(value) for value in states[target_index]["raw"]),
    }


def source_rows(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    kind: str,
) -> list[dict[str, Any]]:
    donor_count = len(donors)
    if donor_count == 0:
        raise TransportError("source rows requested for an empty donor set")
    rows: list[dict[str, Any]] = []
    for donor in sorted(donors, key=lambda value: int(value)):
        records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_weight = 1.0 / (donor_count * len(records))
        for record_id in records:
            row = trace_row(record_id, neuron, traces, kind)
            rows.append(
                {
                    **row,
                    "donor": donor,
                    "record_weight": float(record_weight),
                    "weight": float(record_weight),
                }
            )
    total = sum(row["weight"] for row in rows)
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise TransportError(f"source {kind} row weights sum to {total}, not one")
    return rows


def source_early_moments(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Only S0,S1; donor -> record -> two distinct early states equal."""
    donor_count = len(donors)
    if donor_count == 0:
        return {"status": "no_source_donor", "mean": None, "scale": None, "n_blocks": 0, "D_s": 0, "R_a": {}, "records": [], "state_weight_sum": 0.0}
    samples: list[tuple[float, float, float]] = []
    weights: list[float] = []
    records: list[dict[str, Any]] = []
    record_counts: dict[str, int] = {}
    for donor in sorted(donors, key=lambda value: int(value)):
        donor_records = tuple(sorted(donors[donor], key=lambda value: int(value)))
        record_counts[donor] = len(donor_records)
        record_weight = 1.0 / (donor_count * len(donor_records))
        state_weight = record_weight / 2.0
        for record_id in donor_records:
            row = trace_row(record_id, neuron, traces, "early")
            samples.append(row["input_raw"])
            samples.append(row["target_raw"])
            weights.append(state_weight)
            weights.append(state_weight)
            records.append(
                {
                    "donor": donor,
                    "record_id": str(record_id),
                    "L": int(row["L"]),
                    "record_weight": float(record_weight),
                    "state_weight": float(state_weight),
                }
            )
    total = sum(weights)
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise TransportError(f"early state weights sum to {total}, not one")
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


def fit_rows(rows: Sequence[Mapping[str, Any]], moments: Mapping[str, Any], lam: float) -> dict[str, Any]:
    if moments.get("status") != "ok":
        return {"status": "moments_invalid", "lambda": float(lam), "n_rows": 0, "b": None, "A": None, "B": None, "rank": None}
    x_rows = [old_run._normalize(row["input_raw"], moments["mean"], moments["scale"]) for row in rows]
    y_rows = [old_run._normalize(row["target_raw"], moments["mean"], moments["scale"]) for row in rows]
    weights = [float(row["weight"]) for row in rows]
    return core.fit_affine_ridge(x_rows, y_rows, weights, lam)


def inner_cv(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    kind: str,
) -> dict[str, Any]:
    """Source-animal LOAO; train and validate on the same row kind only."""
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
        moments = source_early_moments(training, neuron, traces)
        train_rows = source_rows(training, neuron, traces, kind)
        validation_rows = source_rows({validation: donors[validation]}, neuron, traces, kind)
        for lam in LAMBDA_GRID:
            key = repr(float(lam))
            if moments.get("status") != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": f"moments_{moments.get('status')}"})
                continue
            fit = fit_rows(train_rows, moments, lam)
            if fit.get("status") != "ok":
                animal_losses[validation][key] = None
                failures.append({"animal": validation, "lambda": float(lam), "reason": f"fit_{fit.get('status')}"})
                continue
            total = 0.0
            defined = True
            reason: str | None = None
            for row in validation_rows:
                prediction = core.affine_predict(fit, old_run._normalize(row["input_raw"], moments["mean"], moments["scale"]))
                if prediction is None:
                    defined = False
                    reason = "nonfinite_prediction"
                    break
                target = old_run._normalize(row["target_raw"], moments["mean"], moments["scale"])
                if not all(math.isfinite(float(value)) for value in target):
                    defined = False
                    reason = "nonfinite_validation_target"
                    break
                loss = old_run._component_mse(prediction, target)
                if not math.isfinite(float(loss)):
                    defined = False
                    reason = "nonfinite_validation_loss"
                    break
                contribution = float(row["weight"]) * float(loss)
                if not math.isfinite(contribution):
                    defined = False
                    reason = "nonfinite_validation_loss"
                    break
                total += contribution
            if defined and not math.isfinite(total):
                defined = False
                reason = "nonfinite_validation_loss"
            animal_losses[validation][key] = float(total) if defined else None
            if not defined:
                failures.append({"animal": validation, "lambda": float(lam), "reason": reason or "nonfinite_validation_loss"})
    mean_loss: dict[str, float | None] = {}
    for lam in LAMBDA_GRID:
        key = repr(float(lam))
        values = [animal_losses[animal][key] for animal in active]
        mean_loss[key] = None if any(value is None or not math.isfinite(float(value)) for value in values) else float(sum(values) / len(values))
    selected, best = core.choose_lambda(mean_loss)
    return {
        "status": "selected" if selected is not None else "tuning_unsupported",
        "reason": None if selected is not None else "common_inner_comparison_impossible",
        "row_kind": kind,
        "active_animals": active,
        "animal_losses": animal_losses,
        "mean_loss": mean_loss,
        "selected_lambda": float(selected) if selected is not None else None,
        "selected_cv_loss": float(best) if best is not None else None,
        "failures": failures[:20],
    }


def source_constant_mean(
    donors: Mapping[str, Sequence[str]],
    neuron: str,
    traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    kind: str,
    moments: Mapping[str, Any],
) -> dict[str, Any]:
    rows = source_rows(donors, neuron, traces, kind)
    if moments.get("status") != "ok":
        return {"status": "moments_invalid", "mean": None, "n_rows": len(rows), "weight_sum": 0.0}
    total = 0.0
    values = [0.0, 0.0, 0.0]
    for row in rows:
        target = old_run._normalize(row["target_raw"], moments["mean"], moments["scale"])
        weight = float(row["weight"])
        total += weight
        for index in range(3):
            values[index] += weight * float(target[index])
    if total <= 0 or not math.isfinite(total):
        return {"status": "invalid_total_weight", "mean": None, "n_rows": len(rows), "weight_sum": float(total)}
    means = tuple(float(value / total) for value in values)
    if not all(math.isfinite(value) for value in means):
        return {"status": "nonfinite", "mean": None, "n_rows": len(rows), "weight_sum": float(total)}
    return {
        "status": "ok",
        "mean": means,
        "n_rows": len(rows),
        "weight_sum": float(total),
        "row_kind": kind,
    }


def build_record_slots(context: Context, phase_animals: Sequence[str]) -> list[dict[str, Any]]:
    phase = set(str(value) for value in phase_animals)
    slots: list[dict[str, Any]] = []
    for record in context.plan["records"]:
        record_id = str(record["sample_id"])
        animal = str(record["animal"])
        anesthesia = int(record["anesthesia"])
        for neuron in LITERAL_NEURONS:
            label = record["labels"]["literal_primary_rows"][neuron]
            present = (record_id, neuron) in context.traces
            length = len(context.traces[(record_id, neuron)]) if present else None
            if label["status"] != "present":
                status = "missing_label"
            elif not present:
                status = "present_without_trace"
            elif length is None or length < 3:
                status = "trace_too_short"
            else:
                status = "present"
            slots.append(
                {
                    "record_id": record_id,
                    "animal": animal,
                    "AN": anesthesia,
                    "neuron": neuron,
                    "unit_id": f"animal={animal}|AN={anesthesia}|neuron={neuron}",
                    "label_status": str(label["status"]),
                    "status": status,
                    "present_trace": present,
                    "L": length,
                    "early_rows": 1 if status == "present" else 0,
                    "final_rows": 1 if status == "present" else 0,
                    "phase_selected": animal in phase,
                }
            )
    return slots


def normalize(raw: Sequence[float], moments: Mapping[str, Any]) -> tuple[float, float, float]:
    return old_run._normalize(raw, moments["mean"], moments["scale"])


def mse3(prediction: Sequence[float], target: Sequence[float]) -> float:
    return old_run._component_mse(prediction, target)

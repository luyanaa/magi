#!/usr/bin/env python3
"""Independent Card 1 reference; reads pinned JSON artifacts only.

No imports from producer code. Run with ``python -B``. The module-level
weighted-centering/QR helpers are intentionally reusable for later cards.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STATE_CACHE_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json"
OLD_CARD3_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json"
SOURCE_PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
OUTPUT_PATH = HERE / "reference_card1.json"
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
EXPECTED_SHA256 = {
    STATE_CACHE_PATH: "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    OLD_CARD3_PATH: "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    SOURCE_PLAN_PATH: "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def ftext(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def animal_sort(value: str) -> tuple[int, str]:
    try:
        return (int(value), value)
    except ValueError:
        return (2**31 - 1, value)


def record_sort(record: Mapping[str, Any]) -> tuple[int, str]:
    rid = str(record["record_id"])
    try:
        return (int(rid), rid)
    except ValueError:
        return (2**31 - 1, rid)


def unit_id(animal: str, an: int, neuron: str) -> str:
    return f"animal={animal}|AN={an}|neuron={neuron}"


def state_id(record_id: str, neuron: str, j: int) -> str:
    return f"record={record_id}|neuron={neuron}|state={j}"


def verify_pins() -> dict[str, str]:
    actual: dict[str, str] = {}
    for path, expected in EXPECTED_SHA256.items():
        digest = sha256_file(path)
        if digest != expected:
            raise RuntimeError(f"pinned input SHA-256 mismatch: {path} {digest}")
        actual[str(path.relative_to(ROOT))] = digest
    return actual


def build_cohort(
    source_plan: Mapping[str, Any], state_cache: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], list[str]], dict[str, dict[str, Any]]]:
    record_meta: dict[str, dict[str, Any]] = {}
    animal_an_records: dict[tuple[str, int], list[str]] = defaultdict(list)
    for row in source_plan["records"]:
        rid = str(row["sample_id"])
        animal = str(row["animal"])
        an = int(row["anesthesia"])
        if rid in record_meta:
            raise RuntimeError(f"duplicate metadata record_id {rid}")
        record_meta[rid] = row
        animal_an_records[(animal, an)].append(rid)

    traces_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    state_seen: set[tuple[str, str, int]] = set()
    for item in state_cache["states"]:
        if item.get("status") != "ready":
            raise RuntimeError(f"unsupported cached state: {item.get('block_id')}")
        rid = str(item["record_id"])
        neuron = str(item["neuron"])
        animal = str(item["animal"])
        an = int(item["AN"])
        if rid not in record_meta:
            raise RuntimeError(f"state without pinned source-plan record: {rid}")
        meta = record_meta[rid]
        if animal != str(meta["animal"]) or an != int(meta["anesthesia"]):
            raise RuntimeError(f"state/metadata identity mismatch for {rid}/{neuron}")
        key = (rid, neuron)
        j = int(item["j"])
        triplet = (rid, neuron, j)
        if triplet in state_seen:
            raise RuntimeError(f"duplicate state index {triplet}")
        state_seen.add(triplet)
        raw = np.asarray(item["raw"], dtype=np.float64)
        if raw.shape != (3,) or not np.isfinite(raw).all():
            raise RuntimeError(f"invalid state vector for {triplet}")
        traces_by_key[key].append(
            {
                "state_id": state_id(rid, neuron, j),
                "record_id": rid,
                "animal": animal,
                "AN": an,
                "neuron": neuron,
                "j": j,
                "raw": raw,
                "status": item["status"],
            }
        )

    records: list[dict[str, Any]] = []
    for (rid, neuron), states in traces_by_key.items():
        states.sort(key=lambda state: state["j"])
        if [state["j"] for state in states] != list(range(len(states))):
            raise RuntimeError(f"noncontiguous state indexes (do not compress): {rid}/{neuron}")
        if len(states) < 2:
            raise RuntimeError(f"ineligible h1 trace in frozen cache: {rid}/{neuron}")
        meta = record_meta[rid]
        label = meta["labels"]["literal_primary_rows"][neuron]
        if label["status"] != "present":
            raise RuntimeError(f"cache state exists for non-present label: {rid}/{neuron}")
        records.append(
            {
                "record_id": rid,
                "animal": str(meta["animal"]),
                "AN": int(meta["anesthesia"]),
                "neuron": neuron,
                "trace_id": f"record={rid}|neuron={neuron}",
                "states": states,
            }
        )

    # Cross-check every label slot without creating rows for missing labels.
    for rid, meta in record_meta.items():
        for neuron in NEURONS:
            label_status = meta["labels"]["literal_primary_rows"][neuron]["status"]
            has_trace = (rid, neuron) in traces_by_key
            if (label_status == "present") != has_trace:
                raise RuntimeError(f"label/cache present mismatch: {rid}/{neuron}/{label_status}")

    records.sort(key=lambda rec: (int(rec["AN"]), NEURONS.index(rec["neuron"]), *record_sort(rec)))
    units: list[dict[str, Any]] = []
    for animal, an in sorted(animal_an_records, key=lambda pair: (animal_sort(pair[0]), pair[1])):
        expected_ids = sorted(set(animal_an_records[(animal, an)]), key=lambda x: (int(x), x))
        for neuron in NEURONS:
            present_ids = [
                rid for rid in expected_ids if (rid, neuron) in traces_by_key
            ]
            units.append(
                {
                    "animal": animal,
                    "AN": an,
                    "neuron": neuron,
                    "target_unit_id": unit_id(animal, an, neuron),
                    "expected_record_ids": expected_ids,
                    "present_record_ids": present_ids,
                    "status": "scored" if present_ids else "unsupported_no_present_record",
                }
            )

    if len(records) != 65 or len(units) != 76:
        raise RuntimeError(f"unexpected coverage: {len(records)} traces, {len(units)} units")
    if sum(unit["status"] == "scored" for unit in units) != 63:
        raise RuntimeError("expected 63 present-record units from metadata")
    return records, {(u["animal"], u["AN"], u["neuron"]): u["present_record_ids"] for u in units}, {u["target_unit_id"]: u for u in units}


def group_records(records: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str], list[dict[str, Any]]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(int(record["AN"]), str(record["neuron"]))].append(dict(record))
    for items in grouped.values():
        items.sort(key=record_sort)
    return grouped


def source_moments(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Source-only distinct-block moments; D/R count eligible present records."""
    if not records:
        raise RuntimeError("no eligible source records for normalization")
    donor_records: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        donor_records[str(record["animal"])].append(record)
    donors = sorted(donor_records, key=animal_sort)
    D = len(donors)
    R = {animal: len(donor_records[animal]) for animal in donors}
    if any(value <= 0 for value in R.values()):
        raise RuntimeError("empty donor R after eligibility")

    weighted_sum = np.zeros(3, dtype=np.float64)
    weight_sum = Fraction(0, 1)
    block_count = 0
    record_weights: dict[str, str] = {}
    block_weights: list[float] = []
    block_values: list[np.ndarray] = []
    for record in records:
        animal = str(record["animal"])
        states = record["states"]
        L = len(states)
        record_weight = Fraction(1, D * R[animal])
        record_weights[str(record["record_id"])] = ftext(record_weight)
        per_block = record_weight / L
        for state in states:
            weight_sum += per_block
            block_count += 1
            block_weights.append(float(per_block))
            block_values.append(state["raw"])
            weighted_sum += float(per_block) * state["raw"]
    if weight_sum != Fraction(1, 1):
        raise RuntimeError(f"distinct-block weights do not sum to 1: {weight_sum}")
    mean = weighted_sum
    weights = np.asarray(block_weights, dtype=np.float64)
    values = np.asarray(block_values, dtype=np.float64)
    variance = np.sum(weights[:, None] * (values - mean) ** 2, axis=0) / float(weight_sum)
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise RuntimeError("invalid source-only state scale")
    scale = np.sqrt(variance)
    return {
        "D_s": D,
        "donors": donors,
        "R_a": R,
        "record_weights_fraction": record_weights,
        "block_count": block_count,
        "weight_sum_fraction": ftext(weight_sum),
        "mean": mean,
        "scale": scale,
    }


def pair_catalog(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for record in records:
        states = record["states"]
        L = len(states)
        within = Fraction(1, L * (L - 1))
        for i in range(L):
            for k in range(L):
                if i == k:
                    continue
                catalog.append(
                    {
                        "trace_id": record["trace_id"],
                        "record_id": record["record_id"],
                        "animal": record["animal"],
                        "AN": record["AN"],
                        "neuron": record["neuron"],
                        "L": L,
                        "i": i,
                        "k": k,
                        "input_state": states[i]["state_id"],
                        "target_state": states[k]["state_id"],
                        "within_record_pair_weight_fraction": ftext(within),
                    }
                )
    if len(catalog) != 618:
        raise RuntimeError(f"all-pair catalog count mismatch: {len(catalog)}")
    return catalog


def make_pair_arrays(
    records: Sequence[Mapping[str, Any]], moments: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    donors = list(moments["donors"])
    D = int(moments["D_s"])
    R = dict(moments["R_a"])
    mean = np.asarray(moments["mean"], dtype=np.float64)
    scale = np.asarray(moments["scale"], dtype=np.float64)
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    weights: list[float] = []
    row_meta: list[dict[str, Any]] = []
    record_audit: list[dict[str, Any]] = []
    if set(str(rec["animal"]) for rec in records) != set(donors):
        raise RuntimeError("source moment donor set differs from source pair rows")
    for record in records:
        animal = str(record["animal"])
        states = record["states"]
        L = len(states)
        record_weight = Fraction(1, D * int(R[animal]))
        pair_weight = record_weight / (L * (L - 1))
        row_count = 0
        for i in range(L):
            x = (states[i]["raw"] - mean) / scale
            for k in range(L):
                if i == k:
                    continue
                y = (states[k]["raw"] - mean) / scale
                x_rows.append(x)
                y_rows.append(y)
                weights.append(float(pair_weight))
                row_meta.append(
                    {
                        "trace_id": record["trace_id"],
                        "record_id": record["record_id"],
                        "animal": animal,
                        "i": i,
                        "k": k,
                        "pair_weight_fraction": ftext(pair_weight),
                    }
                )
                row_count += 1
        if Fraction(row_count, 1) * pair_weight != record_weight:
            raise RuntimeError(f"record pair weights fail to sum for {record['trace_id']}")
        record_audit.append(
            {
                "trace_id": record["trace_id"],
                "record_id": record["record_id"],
                "animal": animal,
                "L": L,
                "R_a": int(R[animal]),
                "pair_rows": row_count,
                "record_weight_fraction": ftext(record_weight),
                "per_pair_weight_fraction": ftext(pair_weight),
            }
        )
    X = np.asarray(x_rows, dtype=np.float64)
    Y = np.asarray(y_rows, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if X.shape != Y.shape or X.shape[1:] != (3,) or len(row_meta) != len(w):
        raise RuntimeError("invalid all-pair design arrays")
    if abs(float(w.sum()) - 1.0) > 2e-14:
        raise RuntimeError(f"pair source weights do not sum to one: {w.sum()}")
    return X, Y, w, record_audit


def fit_affine_ridge(
    X: Sequence[Sequence[float]],
    Y: Sequence[Sequence[float]],
    weights: Sequence[float],
    lam: float,
) -> dict[str, Any]:
    """Generic affine ridge via weighted centering and QR.

    Supports arbitrary input dimension p and output dimension q. The intercept
    is unpenalized; the objective is sum_i w_i ||y_i-b-B^T x_i||^2 +
    lambda ||B||_F^2 in the supplied coordinates.
    """
    x = np.asarray(X, dtype=np.float64)
    y = np.asarray(Y, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or w.shape != (x.shape[0],):
        raise ValueError("incompatible ridge arrays")
    if x.shape[0] == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("empty or non-finite ridge arrays")
    if not np.isfinite(w).all() or np.any(w <= 0) or lam <= 0:
        raise ValueError("weights and lambda must be finite and positive")
    total = float(w.sum())
    xbar = np.sum(w[:, None] * x, axis=0) / total
    ybar = np.sum(w[:, None] * y, axis=0) / total
    xc = x - xbar
    yc = y - ybar
    sqrt_w = np.sqrt(w)
    p = x.shape[1]
    design = np.vstack((xc * sqrt_w[:, None], np.sqrt(lam) * np.eye(p)))
    response = np.vstack((yc * sqrt_w[:, None], np.zeros((p, y.shape[1]), dtype=np.float64)))
    qmat, rmat = np.linalg.qr(design, mode="reduced")
    coeff_input_output = np.linalg.solve(rmat, qmat.T @ response)
    intercept = ybar - xbar @ coeff_input_output
    residual = y - (intercept + x @ coeff_input_output)
    return {
        "status": "ok",
        "lambda": float(lam),
        "intercept": intercept,
        "slope_output_input": coeff_input_output.T,
        "rank": int(np.linalg.matrix_rank(design)),
        "weighted_sse": float(np.sum(w[:, None] * residual**2)),
        "penalty": float(lam * np.sum(coeff_input_output**2)),
    }


def predict(fit: Mapping[str, Any], x: Sequence[float]) -> np.ndarray:
    return np.asarray(fit["intercept"]) + np.asarray(fit["slope_output_input"]) @ np.asarray(x, dtype=np.float64)


def mseeq(y: Sequence[float], pred: Sequence[float]) -> float:
    return float(np.mean((np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)) ** 2))


def h1_record_score(
    fit: Mapping[str, Any], record: Mapping[str, Any], moments: Mapping[str, Any]
) -> tuple[float, list[dict[str, Any]]]:
    mean = np.asarray(moments["mean"], dtype=np.float64)
    scale = np.asarray(moments["scale"], dtype=np.float64)
    states = record["states"]
    standardized = [(state["raw"] - mean) / scale for state in states]
    losses: list[float] = []
    rows: list[dict[str, Any]] = []
    for j in range(len(states) - 1):
        x = standardized[j]
        y = standardized[j + 1]
        pred = predict(fit, x)
        loss = mseeq(y, pred)
        losses.append(loss)
        rows.append(
            {
                "record_id": record["record_id"],
                "trace_id": record["trace_id"],
                "animal": record["animal"],
                "AN": int(record["AN"]),
                "neuron": record["neuron"],
                "j": j,
                "input_state": states[j]["state_id"],
                "target_state": states[j + 1]["state_id"],
                "input_z": x.tolist(),
                "target_z": y.tolist(),
                "prediction_E": pred.tolist(),
                "mse3_E": loss,
            }
        )
    return float(np.mean(losses)), rows


def choose_lambda(
    source_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    donors = sorted({str(record["animal"]) for record in source_records}, key=animal_sort)
    if len(donors) < 2:
        raise RuntimeError("source LOAO requires at least two eligible donors")
    by_donor: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in source_records:
        by_donor[str(record["animal"])].append(record)
    candidates: dict[str, Any] = {}
    for lam in LAMBDA_GRID:
        per_validation_animal: dict[str, float] = {}
        for validation_animal in donors:
            training_records = [r for r in source_records if str(r["animal"]) != validation_animal]
            validation_records = by_donor[validation_animal]
            moments = source_moments(training_records)
            X, Y, w, _ = make_pair_arrays(training_records, moments)
            fit = fit_affine_ridge(X, Y, w, lam)
            record_losses = [h1_record_score(fit, r, moments)[0] for r in validation_records]
            per_validation_animal[validation_animal] = float(np.mean(record_losses))
        mean_loss = float(np.mean(list(per_validation_animal.values())))
        candidates[repr(float(lam))] = {
            "validation_animal_losses": per_validation_animal,
            "animal_equal_mean_loss": mean_loss,
        }
    best = min(item["animal_equal_mean_loss"] for item in candidates.values())
    tied = [float(key) for key, item in candidates.items() if item["animal_equal_mean_loss"] == best]
    selected = max(tied)
    return {
        "status": "selected",
        "donors": donors,
        "grid": candidates,
        "selected_lambda": selected,
        "selected_cv_loss": best,
        "tie_rule": "largest exact-tied lambda",
    }


def exhaustive_l3_permutation_identity() -> dict[str, Any]:
    """Exhaustive deterministic algebra check; no data outcome or p-value."""
    states = (0, 1, 2)
    losses = {(i, k): float(1 + 3 * i + 7 * k + i * k) for i in states for k in states if i != k}
    permuted_means = []
    for permutation in itertools.permutations(states):
        permuted_means.append((losses[(permutation[0], permutation[1])] + losses[(permutation[1], permutation[2])]) / 2.0)
    pair_mean = float(np.mean(list(losses.values())))
    permutation_mean = float(np.mean(permuted_means))
    return {
        "kind": "deterministic objective identity check, not a permutation test",
        "L": 3,
        "permutations_enumerated": 6,
        "directed_distinct_pairs": 6,
        "permutation_mean_adjacent_loss": permutation_mean,
        "all_ordered_distinct_pair_mean": pair_mean,
        "absolute_difference": abs(permutation_mean - pair_mean),
    }


def aggregate_units(
    units: Sequence[Mapping[str, Any]], values: Mapping[str, float | None]
) -> tuple[dict[str, float], dict[str, int]]:
    by_animal_an: dict[tuple[str, int], list[float]] = defaultdict(list)
    for unit in units:
        unit_key = str(unit["target_unit_id"])
        value = values.get(unit_key)
        if value is None:
            continue
        by_animal_an[(str(unit["animal"]), int(unit["AN"]))].append(float(value))
    by_animal_an_mean = {key: float(np.mean(items)) for key, items in by_animal_an.items()}
    animals = sorted({str(unit["animal"]) for unit in units}, key=animal_sort)
    animal_values: dict[str, float] = {}
    scored_units: dict[str, int] = Counter()
    for animal in animals:
        ans = sorted({an for a, an in by_animal_an_mean if a == animal})
        if ans:
            animal_values[animal] = float(np.mean([by_animal_an_mean[(animal, an)] for an in ans]))
            scored_units[animal] = sum(
                values.get(str(unit["target_unit_id"])) is not None
                for unit in units if str(unit["animal"]) == animal
            )
    return animal_values, dict(scored_units)


def near(a: Sequence[float] | float, b: Sequence[float] | float, tol: float = 3e-10) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        return float("inf")
    if aa.size == 0:
        return 0.0
    return float(np.max(np.abs(aa - bb)))


def verify_old_references(
    records: Sequence[Mapping[str, Any]],
    groups: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    units: Sequence[Mapping[str, Any]],
    units_by_id: Mapping[str, Mapping[str, Any]],
    old_results: Mapping[str, Any],
) -> dict[str, Any]:
    old_folds = {str(fold["target_unit_id"]): fold for fold in old_results["folds"]}
    if set(old_folds) != set(units_by_id):
        raise RuntimeError("old Card 3 and metadata unit slots differ")
    trace_lookup = {(str(r["record_id"]), str(r["neuron"])): r for r in records}
    unit_records: dict[str, list[Mapping[str, Any]]] = {}
    for unit in units:
        key = str(unit["target_unit_id"])
        unit_records[key] = [trace_lookup[(rid, str(unit["neuron"]))] for rid in unit["present_record_ids"]]

    pair_mask_count = 0
    scored_units = 0
    unsupported_units = 0
    normalizer_max = 0.0
    source_mean_max = 0.0
    old_t1_prediction_max = 0.0
    input_z_max = 0.0
    target_z_max = 0.0
    row_loss_max = 0.0
    unit_loss_max = 0.0
    target_reference_keys_equal = True
    old_unit_fields: dict[str, dict[str, float | None]] = {}

    for unit in units:
        key = str(unit["target_unit_id"])
        old = old_folds[key]
        if old["present_record_ids"] != unit["present_record_ids"]:
            raise RuntimeError(f"old present record mask differs for {key}")
        status = unit["status"]
        if status == "unsupported_no_present_record":
            unsupported_units += 1
            if old.get("h1_status") != "unsupported_no_present_record":
                raise RuntimeError(f"old h1 unknown/status mismatch for {key}")
            old_unit_fields[key] = {"h1_T1": None, "h1_persistence": None, "h1_source_mean": None}
            continue

        scored_units += 1
        source_records = [
            r for r in groups[(int(unit["AN"]), str(unit["neuron"]))]
            if str(r["animal"]) != str(unit["animal"])
        ]
        moments = source_moments(source_records)
        old_mom = old["source"]["moments"]
        normalizer_max = max(
            normalizer_max,
            near(moments["mean"], old_mom["mean"]),
            near(moments["scale"], old_mom["scale"]),
        )
        if int(old_mom["n_blocks"]) != moments["block_count"]:
            raise RuntimeError(f"normalizer distinct-block count differs for {key}")

        old_rows = [row for row in old["target_pairs"] if int(row["horizon"]) == 1]
        old_keys = {(str(row["record_id"]), int(row["j"])) for row in old_rows}
        expected_keys = {
            (str(record["record_id"]), j)
            for record in unit_records[key]
            for j in range(len(record["states"]) - 1)
        }
        if old_keys != expected_keys or len(old_keys) != sum(len(r["states"]) - 1 for r in unit_records[key]):
            raise RuntimeError(f"old h1 target pair mask differs for {key}")
        pair_mask_count += len(old_rows)

        # Source-only forward target mean under donor -> available record -> h1 row weights.
        by_donor: dict[str, list[np.ndarray]] = defaultdict(list)
        mean = np.asarray(moments["mean"], dtype=np.float64)
        scale = np.asarray(moments["scale"], dtype=np.float64)
        for record in source_records:
            z = [(state["raw"] - mean) / scale for state in record["states"]]
            by_donor[str(record["animal"])].append(np.mean(np.asarray(z[1:]), axis=0))
        donor_means = [np.mean(np.asarray(by_donor[d]), axis=0) for d in sorted(by_donor, key=animal_sort)]
        source_mean = np.mean(np.asarray(donor_means), axis=0)
        stored_mean = old["source"]["source_target_mean"]["h1"]
        source_mean_max = max(source_mean_max, near(source_mean, stored_mean))

        old_fit = old["source"]["fits"]["h1_T1"]
        b = np.asarray(old_fit["b"], dtype=np.float64)
        A = np.asarray(old_fit["A"], dtype=np.float64)
        per_record_losses: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in old_rows:
            record = trace_lookup[(str(row["record_id"]), str(unit["neuron"]))]
            j = int(row["j"])
            input_raw = record["states"][j]["raw"]
            target_raw = record["states"][j + 1]["raw"]
            x = (input_raw - mean) / scale
            y = (target_raw - mean) / scale
            input_z_max = max(input_z_max, near(x, row["input_z"]))
            target_z_max = max(target_z_max, near(y, row["target_z"]))
            t1 = b + A @ x
            old_t1_prediction_max = max(old_t1_prediction_max, near(t1, row["predictions"]["T1"]))
            stored_t1_loss = mseeq(y, row["predictions"]["T1"])
            stored_persistence_loss = mseeq(y, x)
            stored_mean_vec = np.asarray(row["predictions"]["source_mean"], dtype=np.float64)
            source_mean_max = max(source_mean_max, near(stored_mean_vec, source_mean))
            stored_source_mean_loss = mseeq(y, source_mean)
            row_loss_max = max(
                row_loss_max,
                abs(stored_t1_loss - float(row["losses"]["T1"])),
                abs(stored_persistence_loss - float(row["losses"]["persistence"])),
                abs(stored_source_mean_loss - float(row["losses"]["source_mean"])),
            )
            per_record_losses[str(row["record_id"])]["h1_T1"].append(stored_t1_loss)
            per_record_losses[str(row["record_id"])]["h1_persistence"].append(stored_persistence_loss)
            per_record_losses[str(row["record_id"])]["h1_source_mean"].append(stored_source_mean_loss)

        unit_values = {
            model: float(np.mean([np.mean(per_record_losses[rid][model]) for rid in unit["present_record_ids"]]))
            for model in ("h1_T1", "h1_persistence", "h1_source_mean")
        }
        for model, value in unit_values.items():
            unit_loss_max = max(unit_loss_max, abs(value - float(old["h1_unit"][model])))
        if old.get("h1_status") != "scored":
            raise RuntimeError(f"old h1 status mismatch for scored target {key}")
        old_unit_fields[key] = unit_values

    if (scored_units, unsupported_units, pair_mask_count) != (63, 13, 165):
        raise RuntimeError(f"old Card 3 reference coverage unexpected: {(scored_units, unsupported_units, pair_mask_count)}")

    animal_losses_by_field: dict[str, dict[str, float]] = {}
    scored_counts: dict[str, int] = {}
    for field in ("h1_T1", "h1_persistence", "h1_source_mean"):
        values = {key: row[field] for key, row in old_unit_fields.items()}
        animal_losses_by_field[field], counts = aggregate_units(units, values)
        scored_counts = counts
    old_animals = {str(row["animal"]): row for row in old_results["animal_rows"]}
    animal_diff_max = 0.0
    per_animal_reference_losses: dict[str, dict[str, float]] = {}
    for animal, old_row in old_animals.items():
        if animal not in animal_losses_by_field["h1_T1"]:
            raise RuntimeError(f"metadata aggregation has no scored animal {animal}")
        values = {field: animal_losses_by_field[field][animal] for field in ("h1_T1", "h1_persistence", "h1_source_mean")}
        per_animal_reference_losses[animal] = values
        for field in ("h1_T1", "h1_persistence", "h1_source_mean"):
            animal_diff_max = max(animal_diff_max, abs(values[field] - float(old_row[field])))
        if int(scored_counts.get(animal, 0)) != int(old_row["h1_scored_units"]):
            raise RuntimeError(f"old per-animal scored unit count differs for {animal}")

    metric_diff_max = 0.0
    for field in ("h1_T1", "h1_persistence", "h1_source_mean"):
        group_values = [animal_losses_by_field[field][a] for a in sorted(animal_losses_by_field[field], key=animal_sort)]
        old_metric = old_results["summary"]["metrics"][field]
        metric_diff_max = max(metric_diff_max, abs(float(np.mean(group_values)) - float(old_metric["mean"])))
        metric_diff_max = max(metric_diff_max, abs(float(np.median(group_values)) - float(old_metric["median"])))
    return {
        "status": "consistent_with_frozen_card3_h1_reference",
        "unit_slots_match": len(units) == 76,
        "scored_units": scored_units,
        "unsupported_no_present_record_units": unsupported_units,
        "forward_h1_target_rows": pair_mask_count,
        "normalizer_max_abs_diff_mean_or_scale": normalizer_max,
        "source_target_mean_max_abs_diff": source_mean_max,
        "stored_T1_fit_prediction_max_abs_diff": old_t1_prediction_max,
        "target_input_Z_max_abs_diff": input_z_max,
        "target_y_Z_max_abs_diff": target_z_max,
        "stored_loss_reconstruction_max_abs_diff": row_loss_max,
        "old_h1_unit_aggregation_max_abs_diff": unit_loss_max,
        "old_animal_aggregation_max_abs_diff": animal_diff_max,
        "old_group_mean_or_median_max_abs_diff": metric_diff_max,
        "same_forward_mask_for_T1_persistence_sourceTargetMean": target_reference_keys_equal,
        "per_unit_reference_fields": old_unit_fields,
        "per_animal_reference_losses": per_animal_reference_losses,
        "checks": {
            "all_76_unit_slots_match_metadata": True,
            "63_scored_plus_13_unknown": True,
            "all_165_h1_target_keys_match_state_cache": True,
            "all_references_use_reconstructed_outer_mu_sigma": normalizer_max < 3e-10,
            "source_target_mean_reconstructed_from_source_h1_targets": source_mean_max < 3e-10,
            "T1_from_stored_b_A_matches_stored_prediction": old_t1_prediction_max < 3e-10,
            "persistence_is_input_state_and_all_three_losses_share_rows": target_reference_keys_equal and row_loss_max < 3e-10,
            "unit_and_animal_hierarchy_reconstructs": unit_loss_max < 3e-10 and animal_diff_max < 3e-10,
            "group_metrics_reconstruct": metric_diff_max < 3e-10,
        },
    }


def run_reference() -> dict[str, Any]:
    pins = verify_pins()
    source_plan = read_json(SOURCE_PLAN_PATH)
    state_cache = read_json(STATE_CACHE_PATH)
    old_results = read_json(OLD_CARD3_PATH)
    records, present_ids_by_unit, units_by_id = build_cohort(source_plan, state_cache)
    units = [units_by_id[key] for key in sorted(units_by_id, key=lambda value: (
        animal_sort(units_by_id[value]["animal"]), int(units_by_id[value]["AN"]), NEURONS.index(units_by_id[value]["neuron"])
    ))]
    groups = group_records(records)
    catalog = pair_catalog(records)
    if Counter(len(r["states"]) for r in records) != {3: 36, 4: 26, 6: 3}:
        raise RuntimeError("cached trace-length distribution changed")

    E_folds: list[dict[str, Any]] = []
    E_unit_losses: dict[str, float | None] = {}
    E_target_rows: list[dict[str, Any]] = []
    E_source_pair_rows = 0
    E_outer_fits = 0
    total_outer_pair_weight_rows = 0
    total_b_abs = 0.0
    max_b_abs = 0.0
    outer_pair_weight_checks: list[dict[str, Any]] = []

    for unit in units:
        key = str(unit["target_unit_id"])
        target_records = [
            record for record in records
            if str(record["animal"]) == str(unit["animal"])
            and int(record["AN"]) == int(unit["AN"])
            and str(record["neuron"]) == str(unit["neuron"])
            and str(record["record_id"]) in set(unit["present_record_ids"])
        ]
        if not target_records:
            E_unit_losses[key] = None
            E_folds.append(
                {
                    "target_unit_id": key,
                    "animal": unit["animal"],
                    "AN": int(unit["AN"]),
                    "neuron": unit["neuron"],
                    "status": "unsupported_no_present_record",
                    "expected_record_ids": unit["expected_record_ids"],
                    "present_record_ids": [],
                    "selected_lambda": None,
                    "predictions": [],
                }
            )
            continue

        source_records = [
            record for record in groups[(int(unit["AN"]), str(unit["neuron"]))]
            if str(record["animal"]) != str(unit["animal"])
        ]
        outer_moments = source_moments(source_records)
        selection = choose_lambda(source_records)
        X, Y, w, record_audit = make_pair_arrays(source_records, outer_moments)
        fit = fit_affine_ridge(X, Y, w, float(selection["selected_lambda"]))
        E_outer_fits += 1
        source_pair_count = int(X.shape[0])
        E_source_pair_rows += source_pair_count
        total_outer_pair_weight_rows += source_pair_count
        b_abs = float(np.max(np.abs(fit["intercept"])))
        max_b_abs = max(max_b_abs, b_abs)
        total_b_abs += b_abs
        outer_pair_weight_checks.append(
            {
                "target_unit_id": key,
                "D_s": int(outer_moments["D_s"]),
                "donors": outer_moments["donors"],
                "R_a": outer_moments["R_a"],
                "source_records": record_audit,
                "source_pair_rows": source_pair_count,
                "source_pair_weight_sum": float(w.sum()),
            }
        )

        fold_target_rows: list[dict[str, Any]] = []
        record_losses: list[float] = []
        for record in target_records:
            loss, rows = h1_record_score(fit, record, outer_moments)
            record_losses.append(loss)
            fold_target_rows.extend(rows)
        unit_loss = float(np.mean(record_losses))
        E_unit_losses[key] = unit_loss
        E_target_rows.extend(fold_target_rows)
        E_folds.append(
            {
                "target_unit_id": key,
                "animal": unit["animal"],
                "AN": int(unit["AN"]),
                "neuron": unit["neuron"],
                "status": "ok",
                "expected_record_ids": unit["expected_record_ids"],
                "present_record_ids": unit["present_record_ids"],
                "D_s": int(outer_moments["D_s"]),
                "donors": outer_moments["donors"],
                "R_a": outer_moments["R_a"],
                "normalizer": {
                    "mean": outer_moments["mean"].tolist(),
                    "scale": outer_moments["scale"].tolist(),
                    "distinct_source_blocks": int(outer_moments["block_count"]),
                    "weight_sum_fraction": outer_moments["weight_sum_fraction"],
                },
                "source_pair_rows": source_pair_count,
                "source_record_pair_weight_audit": record_audit,
                "lambda_selection": selection,
                "fit": {
                    "lambda": float(fit["lambda"]),
                    "b": fit["intercept"].tolist(),
                    "A_output_input": fit["slope_output_input"].tolist(),
                    "rank": int(fit["rank"]),
                    "weighted_sse": float(fit["weighted_sse"]),
                    "penalty": float(fit["penalty"]),
                },
                "record_losses_E": {
                    str(record["record_id"]): loss
                    for record, loss in zip(target_records, record_losses)
                },
                "unit_loss_E": unit_loss,
                "predictions": fold_target_rows,
            }
        )

    if (E_outer_fits, len(E_target_rows), len(E_unit_losses)) != (63, 165, 76):
        raise RuntimeError(f"Card 1 reference coverage mismatch: fits={E_outer_fits}, target_rows={len(E_target_rows)}, units={len(E_unit_losses)}")
    if sum(value is None for value in E_unit_losses.values()) != 13:
        raise RuntimeError("Card 1 reference should retain 13 no-present-record units")

    E_animal, E_animal_unit_counts = aggregate_units(units, E_unit_losses)
    reference_checks = verify_old_references(records, groups, units, units_by_id, old_results)
    if not all(reference_checks["checks"].values()):
        failed = [name for name, ok in reference_checks["checks"].items() if not ok]
        raise RuntimeError(f"accepted Card 3 h1 reference consistency check failed: {failed}")

    per_animal_comparisons: dict[str, dict[str, float]] = {}
    for animal in sorted(E_animal, key=animal_sort):
        reference_row = reference_checks["per_animal_reference_losses"][animal]
        per_animal_comparisons[animal] = {
            "E_minus_T1": E_animal[animal] - reference_row["h1_T1"],
            "E_minus_persistence": E_animal[animal] - reference_row["h1_persistence"],
            "E_minus_sourceTargetMean": E_animal[animal] - reference_row["h1_source_mean"],
        }

    pair_lens = Counter(row["L"] for row in catalog)
    return {
        "schema": "toyoshima_temporal_order_card1_independent_reference_v1",
        "status": "reference_ready_formal_review_waits_for_producer_full",
        "inputs": pins,
        "method": {
            "independent_implementation": "This script imports no producer modules/source. It reconstructs state groups from the pinned card3 state cache and source-plan label/animal/AN metadata, fits with weighted centering and QR, and selects own lambda using inner source-animal LOAO scored on forward h1 rows.",
            "D_R_definition": "D_s is eligible donor animals per fold/stratum; R_a is donor a's eligible available present record-neuron traces. Missing expected repeat labels are excluded; donors without any eligible record are excluded.",
            "normalizer": "Distinct source blocks weighted donor -> available present record -> blocks; population variance ddof=0; source-only per outer and inner split.",
            "fit_objective": "sum_i w_i ||y_i-(b+A x_i)||^2 + lambda ||A||_F^2; b unpenalized; lambda grid fixed; exact ties choose larger lambda.",
            "source_rows": "All ordered-distinct within-record pairs, per record total 1/(D_s*R_a), pair weight 1/[L(L-1)].",
            "lambda_validation": "For each candidate lambda, inner fit uses all ordered-distinct source pairs; validation risk uses each held source animal's actual forward h1 transitions, record-equal then animal-equal.",
            "target_loss": "Mean squared error over the three source-standardized components; transition equal within record, available records equal within unit, units equal within AN, ANs equal within animal.",
            "exhaustive_L3_objective_check": exhaustive_l3_permutation_identity(),
        },
        "coverage": {
            "trace_count": len(records),
            "all_pair_rows_once": len(catalog),
            "pair_length_counts": {str(k): int(v) for k, v in sorted(pair_lens.items())},
            "h1_forward_target_rows": len(E_target_rows),
            "unit_slots": len(units),
            "outer_E_fits": E_outer_fits,
            "scored_units": sum(value is not None for value in E_unit_losses.values()),
            "unsupported_no_present_record": sum(value is None for value in E_unit_losses.values()),
            "animal_slots_scored": len(E_animal),
        },
        "pair_catalog": catalog,
        "outer_source_pair_weight_audit": outer_pair_weight_checks,
        "outer_source_pair_rows_total_across_fits": total_outer_pair_weight_rows,
        "b_E_invariant": {
            "interpretation": "Throwaway numerical invariant only; not a scientific PASS and not used for tuning.",
            "max_abs_component_across_63_outer_fits": max_b_abs,
            "mean_of_63_fold_max_abs_components": total_b_abs / E_outer_fits,
        },
        "E_folds": E_folds,
        "E_target_predictions": E_target_rows,
        "E_unit_losses": [
            {"target_unit_id": key, "loss_E": E_unit_losses[key]}
            for key in sorted(E_unit_losses, key=lambda value: (
                animal_sort(units_by_id[value]["animal"]), int(units_by_id[value]["AN"]), NEURONS.index(units_by_id[value]["neuron"])
            ))
        ],
        "E_animal_equal_mean": float(np.mean(list(E_animal.values()))),
        "E_animal_losses": E_animal,
        "per_animal_paired_differences_vs_reused_h1_references": per_animal_comparisons,
        "accepted_card3_h1_reference_reconstruction": reference_checks,
        "formal_review": {
            "producer_card1_full_not_compared_yet": True,
            "formal_review_trigger": "Parent releases after producer full receipt/result is complete.",
            "producer_numeric_imports": False,
            "producer_source_read_for_oracle": False,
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
        "reference_checks": result["accepted_card3_h1_reference_reconstruction"]["checks"],
        "b_E_max_abs": result["b_E_invariant"]["max_abs_component_across_63_outer_fits"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Independent exact consumer audit for source-animal sensitivity outputs.

Real-input work is behind an explicit phase/GO gate.  The only ungated mode is
--toy-contract, which uses synthetic records and the producer's pure APIs while
reconstructing every expected value with the independent LCM core.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.toyoshima_source_sensitivity.audit import (  # noqa: E402
    toyoshima_source_sensitivity_audit_core as core,
    toyoshima_source_sensitivity_frozen_inputs as frozen_inputs,
)

HERE = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiments/toyoshima_source_sensitivity"
PROTOCOL_PATH = EXPERIMENT / "protocol.json"
SCHEMA_PATH = EXPERIMENT / "result_schema.json"
CARD_PATH = EXPERIMENT / "CARD.zh-CN.md"
PRODUCER_PATH = EXPERIMENT / "run_experiment.py"
TEST_PATH = EXPERIMENT / "test_source_sensitivity.py"
INPUT_RECEIPT_PATH = EXPERIMENT / "input_receipt.json"
FROZEN_INPUT_RECEIPT_SHA256 = "63ac173ae6da56712de51aa259bdf920dd330c9442fc14559207e629a90d8559"  # Parent-authorized metadata-freeze receipt.
BUNDLE_PINS_PATH = HERE / "producer_bundle_pins_corrected.json"
SMOKE_AUDIT_PATH = HERE / "smoke_independent_receipt_corrected.json"
FULL_AUDIT_PATH = HERE / "full_independent_receipt.json"
TOY_LOG_PATH = HERE / "synthetic_consumer_contract.json"
PRODUCER_MODULE_NAME = "experiments.toyoshima_source_sensitivity.audit.consumer_source_sensitivity_producer"
MODELS = ("history", "current", "future_prior")
MODEL_CORE_NAMES = {"history": "history", "current": "current", "future_prior": "prior"}
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_producer_fully_qualified(path=PRODUCER_PATH):
    """Load the producer under a unique fully qualified module name."""
    spec = importlib.util.spec_from_file_location(PRODUCER_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load producer module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if spec.name != PRODUCER_MODULE_NAME or Path(module.__file__).resolve() != Path(path).resolve():
        raise ImportError("producer was not loaded from the fully qualified pinned path")
    return module


def local_json_pointer(document, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("#/"):
        raise ValueError(f"not a local JSON Pointer: {pointer!r}")
    target = document
    for token in pointer[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        target = target[int(token)] if isinstance(target, list) else target[token]
    return target


def local_refs(document):
    if isinstance(document, dict):
        if "$ref" in document:
            yield document["$ref"]
        for value in document.values():
            yield from local_refs(value)
    elif isinstance(document, list):
        for value in document:
            yield from local_refs(value)


def validate_local_schema_pointers(schema):
    refs = list(local_refs(schema))
    for pointer in refs:
        local_json_pointer(schema, pointer)
    return {"local_ref_count": len(refs), "all_resolved": True,
            "standard_json_schema_validation": "NOT_CLAIMED"}


def _canonical(value):
    if isinstance(value, Fraction):
        return ("fraction", value.numerator, value.denominator)
    if isinstance(value, dict) and isinstance(value.get("exact"), str) and "value" in value:
        try:
            fraction = Fraction(value["exact"])
            return ("fraction", fraction.numerator, fraction.denominator)
        except (ValueError, ZeroDivisionError):
            return ("invalid_exact", value.get("exact"))
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, set):
        return sorted((_canonical(item) for item in value), key=repr)
    return value


def _jsonable(value):
    if isinstance(value, Fraction):
        return {"exact": str(value), "value": float(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted((_jsonable(item) for item in value), key=repr)
    return value


class Comparison:
    def __init__(self):
        self.counts = Counter()
        self.differences = []

    def equal(self, category, path, expected, observed):
        self.counts[category] += 1
        if _canonical(expected) != _canonical(observed):
            self.differences.append({
                "category": category,
                "path": path,
                "expected": _jsonable(expected),
                "observed": _jsonable(observed),
            })

    def unordered_unique_string_ids(self, category, path, expected, observed):
        self.counts[category] += 1

        def valid_ids(value):
            return (type(value) is list
                    and all(type(item) is str for item in value)
                    and len(value) == len(set(value)))

        if (not valid_ids(expected) or not valid_ids(observed)
                or set(expected) != set(observed)):
            self.differences.append({
                "category": category,
                "path": path,
                "expected": _jsonable(expected),
                "observed": _jsonable(observed),
            })


    def fraction(self, category, path, expected, observed):
        self.counts[category] += 1
        if expected is None:
            if observed is not None:
                self.differences.append({"category": category, "path": path,
                                         "expected": None, "observed": _jsonable(observed)})
            return
        try:
            exact = Fraction(observed["exact"])
        except (TypeError, KeyError, ValueError, ZeroDivisionError):
            self.differences.append({"category": category, "path": path,
                                     "expected": _jsonable(Fraction(expected)),
                                     "observed": _jsonable(observed)})
            return
        expected = Fraction(expected)
        if exact != expected:
            self.differences.append({"category": category, "path": path,
                                     "expected": _jsonable(expected),
                                     "observed": _jsonable(exact)})
        self.counts[f"{category}_float_display"] += 1
        try:
            display = float(observed["value"])
            if not math.isfinite(display) or not math.isclose(
                display, float(expected), rel_tol=1e-15, abs_tol=1e-15
            ):
                self.differences.append({"category": f"{category}_float_display",
                                         "path": f"{path}.value",
                                         "expected": float(expected), "observed": display})
        except (TypeError, KeyError, ValueError):
            self.differences.append({"category": f"{category}_float_display",
                                     "path": f"{path}.value",
                                     "expected": float(expected),
                                     "observed": _jsonable(observed)})

    def vector(self, category, path, expected, observed):
        if expected is None:
            self.equal(category, path, None, observed)
            return
        if not isinstance(observed, dict):
            self.equal(category, path, "three-class vector", observed)
            return
        for state, probability in zip(core.CLASSES, expected):
            self.fraction(category, f"{path}.{state}", probability, observed.get(str(state)))


def _rational(value):
    return None if value is None else Fraction(value["exact"])


def _vector(value):
    if value is None:
        return None
    return tuple(Fraction(value[str(state)]["exact"]) for state in core.CLASSES)


def _rational_json(value):
    return None if value is None else {"exact": str(Fraction(value)), "value": float(Fraction(value))}


def _probability_json(vector):
    if vector is None:
        return None
    return {str(state): _rational_json(probability)
            for state, probability in zip(core.CLASSES, vector)}


def _triple_key(states):
    return tuple(states[name] for name in ("S0", "S1", "S2"))


def _joint_from_pair_rows(rows, comparison, path):
    joint = {triple: Fraction() for triple in (
        (s0, s1, s2) for s0 in core.CLASSES for s1 in core.CLASSES for s2 in core.CLASSES
    )}
    seen = set()
    if not isinstance(rows, list):
        comparison.equal("joint_cells", path, "nine query-pair rows", rows)
        return joint
    comparison.equal("pair_rows", f"{path}.length", 9, len(rows))
    for row in rows:
        try:
            pair = (int(row["S0"]), int(row["S1"]))
            mass = _rational(row.get("pair_mass", row.get("original_pair_mass")))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            comparison.equal("joint_cells", path, "valid pair row", row)
            continue
        if pair in seen or pair[0] not in core.CLASSES or pair[1] not in core.CLASSES:
            comparison.equal("joint_cells", f"{path}.{pair}", "unique valid pair", row)
            continue
        seen.add(pair)
        probabilities = row.get("probabilities")
        if mass == 0:
            if probabilities is not None:
                comparison.equal("joint_cells", f"{path}.{pair}.probabilities", None, probabilities)
            continue
        try:
            vector = _vector(probabilities)
        except (TypeError, KeyError, ValueError, ZeroDivisionError):
            comparison.equal("joint_cells", f"{path}.{pair}.probabilities", "defined vector", probabilities)
            continue
        if vector is None or sum(vector, Fraction()) != 1:
            comparison.equal("joint_cells", f"{path}.{pair}.probabilities", "normalized vector", probabilities)
            continue
        for state, probability in zip(core.CLASSES, vector):
            joint[(pair[0], pair[1], state)] = mass * probability
    if len(seen) != 9:
        comparison.equal("pair_rows", f"{path}.unique_pairs", 9, len(seen))
    return joint


def _expected_matches(donors, weights, pair):
    s0, s1 = pair
    matches = []
    for animal, records in donors.items():
        for record in records:
            states = record.get("states", record)
            if (states["S0"], states["S1"]) == pair:
                record_id = str(record["record_id"])
                matches.append({
                    "record_id": record_id,
                    "animal": str(animal),
                    "contribution_mass": Fraction(weights[record_id]),
                })
    return sorted(matches, key=lambda row: int(row["record_id"]))


def _pair_statuses(conditionals, pair):
    if conditionals["source_status"] == "no_source":
        return "undefined_source_prior", "undefined_source_prior", "undefined_source_prior"
    history = conditionals["history"][pair]
    current = conditionals["current"][pair[1]]
    history_status = "defined" if history is not None else "undefined_source_pair"
    current_status = "defined" if current is not None else "undefined_source_current"
    if history is None:
        tv_status = "undefined_source_pair"
    elif current is None:
        tv_status = "undefined_source_current"
    else:
        tv_status = "defined"
    return history_status, current_status, tv_status


def _check_pair_coverage(comparison, category, path, rows, donors, rebuilt, conditionals):
    by_pair = {}
    if isinstance(rows, list):
        for row in rows:
            try:
                pair = (int(row["S0"]), int(row["S1"]))
                if pair in by_pair:
                    comparison.equal("pair_coverage", f"{path}.{pair}", "one row", "duplicate")
                by_pair[pair] = row
            except (KeyError, TypeError, ValueError):
                comparison.equal("pair_coverage", path, "query-pair row", row)
    comparison.equal("pair_coverage", f"{path}.row_count", 9, len(by_pair))
    weights = rebuilt["record_weights"]
    for s0 in core.CLASSES:
        for s1 in core.CLASSES:
            pair = (s0, s1)
            row = by_pair.get(pair)
            if row is None:
                comparison.equal("pair_coverage", f"{path}.{pair}", "present", None)
                continue
            mass = conditionals["pair_mass"][pair]
            history = conditionals["history"][pair]
            current = conditionals["current"][s1]
            h_status, c_status, tv_status = _pair_statuses(conditionals, pair)
            expected_tv = (core.distribution_tv(history, current)
                           if history is not None and current is not None else None)
            matches = _expected_matches(donors, weights, pair)
            comparison.fraction(category, f"{path}.{pair}.pair_mass", mass, row.get("pair_mass"))
            comparison.equal(category, f"{path}.{pair}.history_status", h_status, row.get("history_status"))
            comparison.vector(category, f"{path}.{pair}.probabilities", history, row.get("probabilities"))
            comparison.equal(category, f"{path}.{pair}.current_status", c_status, row.get("current_status"))
            comparison.vector(category, f"{path}.{pair}.current_probabilities", current, row.get("current_probabilities"))
            comparison.equal(category, f"{path}.{pair}.tv_status", tv_status, row.get("tv_status"))
            comparison.fraction(category, f"{path}.{pair}.tv", expected_tv, row.get("tv"))
            comparison.equal(category, f"{path}.{pair}.record_count", len(matches), row.get("source_matching_record_count"))
            comparison.equal(category, f"{path}.{pair}.animal_count",
                             len({entry["animal"] for entry in matches}),
                             row.get("source_matching_animal_count"))
            comparison.equal(category, f"{path}.{pair}.record_ids",
                             [entry["record_id"] for entry in matches],
                             row.get("source_matching_record_ids"))
            comparison.equal(category, f"{path}.{pair}.animal_ids",
                             sorted({entry["animal"] for entry in matches}, key=int),
                             row.get("source_matching_animal_ids"))
            comparison.fraction(category, f"{path}.{pair}.matching_mass",
                                 sum((entry["contribution_mass"] for entry in matches), Fraction()),
                                 row.get("source_matching_record_mass"))
            actual_matches = row.get("source_matching_records", [])
            comparison.equal(category, f"{path}.{pair}.matching_records.length", len(matches), len(actual_matches))
            actual_matches_by_id = {str(item.get("record_id")): item for item in actual_matches}
            for entry in matches:
                observed = actual_matches_by_id.get(entry["record_id"])
                if observed is None:
                    comparison.equal(category, f"{path}.{pair}.matching_record.{entry['record_id']}",
                                     "present", None)
                    continue
                comparison.equal(category, f"{path}.{pair}.matching_record.{entry['record_id']}.animal",
                                 entry["animal"], str(observed.get("animal")))
                comparison.fraction(category, f"{path}.{pair}.matching_record.{entry['record_id']}.mass",
                                     entry["contribution_mass"], observed.get("contribution_mass"))


def _check_joint(comparison, category, path, expected_joint, observed_joint):
    expected_joint = {triple: Fraction(expected_joint.get(triple, 0)) for triple in (
        (s0, s1, s2) for s0 in core.CLASSES for s1 in core.CLASSES for s2 in core.CLASSES
    )}
    observed_joint = {triple: Fraction(observed_joint.get(triple, 0)) for triple in expected_joint}
    for triple in expected_joint:
        comparison.fraction(category, f"{path}.{triple}", expected_joint[triple],
                            _rational_json(observed_joint[triple]))
    comparison.fraction(category, f"{path}.total_mass", Fraction(1) if any(expected_joint.values()) else Fraction(),
                         _rational_json(sum(observed_joint.values(), Fraction())))


def _check_pair_dependence(comparison, path, observed_rows, donors, rebuilt, conditionals,
                           scenario_animal=None, action="inventory"):
    if not isinstance(observed_rows, list):
        comparison.equal("rho", path, "pair row list", observed_rows)
        return
    by_pair = {}
    for row in observed_rows:
        try:
            pair = (int(row["S0"]), int(row["S1"]))
            if pair in by_pair:
                comparison.equal("rho", f"{path}.{pair}", "unique pair", "duplicate")
            by_pair[pair] = row
        except (KeyError, TypeError, ValueError):
            comparison.equal("rho", path, "valid pair row", row)
    comparison.equal("rho", f"{path}.row_count", 9, len(by_pair))
    for s0 in core.CLASSES:
        for s1 in core.CLASSES:
            pair = (s0, s1)
            row = by_pair.get(pair)
            if row is None:
                comparison.equal("rho", f"{path}.{pair}", "present", None)
                continue
            measure = core.pair_donor_contributions(
                donors, rebuilt["record_weights"], pair, rebuilt["joint"]
            )
            donor_count = len(donors)
            donor_mass = measure["donor_contributions"].get(str(scenario_animal), Fraction()) \
                if scenario_animal is not None else Fraction()
            if action == "deleted" and donor_count == 1:
                post_pair = Fraction()
            elif action == "deleted":
                post_pair = (measure["pair_mass"] - donor_mass) / (1 - Fraction(1, donor_count))
            else:
                post_pair = measure["pair_mass"]
            scenario_rho = (donor_mass / measure["pair_mass"]
                            if measure["pair_mass"] and scenario_animal is not None else None)
            comparison.fraction("rho", f"{path}.{pair}.original_pair_mass",
                                measure["pair_mass"], row.get("original_pair_mass"))
            comparison.fraction("rho", f"{path}.{pair}.removed_pair_mass", donor_mass,
                                row.get("removed_pair_mass"))
            comparison.fraction("rho", f"{path}.{pair}.scenario_rho_ijq", scenario_rho,
                                row.get("scenario_rho_ijq"))
            comparison.equal("rho", f"{path}.{pair}.supporting_ids",
                             sorted(measure["donor_contributions"], key=int),
                             row.get("supporting_source_animal_ids"))
            comparison.fraction("rho", f"{path}.{pair}.rho_max_iq", measure["max_rho"],
                                row.get("rho_max_iq"))
            comparison.unordered_unique_string_ids(
                "rho", f"{path}.{pair}.rho_max_source_animal_ids",
                measure["max_animal_ids"], row.get("rho_max_source_animal_ids")
            )
            comparison.fraction("rho", f"{path}.{pair}.post_delete_pair_mass", post_pair,
                                row.get("post_delete_pair_mass"))
            if scenario_animal is None:
                expected_donors = []
                if measure["pair_mass"]:
                    for animal in sorted(donors, key=int):
                        mass = measure["donor_contributions"].get(str(animal), Fraction())
                        expected_donors.append({
                            "source_animal_id": str(animal),
                            "contribution_mass": mass,
                            "rho_ijq": mass / measure["pair_mass"],
                        })
                actual_donors = row.get("rho_by_source_animal", [])
                comparison.equal("rho", f"{path}.{pair}.donor_breakdown.length",
                                 len(expected_donors), len(actual_donors))
                actual_by_animal = {str(item.get("source_animal_id")): item for item in actual_donors}
                for expected_donor in expected_donors:
                    actual_donor = actual_by_animal.get(expected_donor["source_animal_id"])
                    if actual_donor is None:
                        comparison.equal("rho", f"{path}.{pair}.donor.{expected_donor['source_animal_id']}",
                                         "present", None)
                        continue
                    comparison.fraction("rho", f"{path}.{pair}.donor.{expected_donor['source_animal_id']}.mass",
                                        expected_donor["contribution_mass"], actual_donor.get("contribution_mass"))
                    comparison.fraction("rho", f"{path}.{pair}.donor.{expected_donor['source_animal_id']}.rho",
                                        expected_donor["rho_ijq"], actual_donor.get("rho_ijq"))


def _forecast_status(model, states, conditionals):
    s0, s1 = states.get("S0"), states.get("S1")
    if model == "history":
        if s0 not in core.CLASSES or s1 not in core.CLASSES:
            return "unsupported_target_query"
        if conditionals["source_status"] == "no_source":
            return "undefined_source_prior"
        return "defined" if conditionals["history"][(s0, s1)] is not None else "undefined_source_pair"
    if model == "current":
        if s1 not in core.CLASSES:
            return "unsupported_target_query"
        if conditionals["source_status"] == "no_source":
            return "undefined_source_prior"
        return "defined" if conditionals["current"][s1] is not None else "undefined_source_current"
    return "defined" if conditionals["prior"] is not None else "undefined_source_prior"


def _expected_record(triple, conditionals, requested):
    states = triple["states"]
    raw = core.record_forecasts(states, conditionals)
    forecasts = {}
    for model in MODELS:
        core_name = MODEL_CORE_NAMES[model]
        if not requested:
            forecasts[model] = {"status": "not_requested_smoke", "score_status": "not_requested_smoke",
                                "probabilities": None, "target_s2": None, "brier": None}
            continue
        status = _forecast_status(model, states, conditionals)
        probabilities = raw[core_name]["probabilities"]
        brier = raw[core_name]["brier"]
        if status != "defined":
            score_status = "unsupported_target_query" if status == "unsupported_target_query" else "forecast_undefined"
            target_s2 = None if status == "unsupported_target_query" else states.get("S2")
            brier = None
            probabilities = None
        elif states.get("S2") not in core.CLASSES:
            score_status = "target_s2_unsupported"
            target_s2 = None
            brier = None
        else:
            score_status = "scored"
            target_s2 = states["S2"]
        forecasts[model] = {
            "status": status, "score_status": score_status,
            "probabilities": probabilities, "target_s2": target_s2, "brier": brier,
        }
    return {
        "record_id": str(triple["record_id"]), "animal": str(triple["animal"]),
        "anesthesia": int(triple["anesthesia"]), "neuron": triple["neuron"],
        "requested": requested, "target_status": triple["status"],
        "reasons": list(triple.get("reasons", [])), "states": dict(states),
        "forecasts": forecasts,
    }


def _expected_unit(unit, record_map, requested):
    record_ids = [str(record_id) for record_id in unit["expected_record_ids"]]
    records = [record_map[(record_id, unit["neuron"])] for record_id in record_ids]
    if not requested:
        model_rows = {model: {"status": "not_requested_smoke", "score_mean": None}
                      for model in MODELS}
        primary = {
            "status": "not_requested_smoke", "history_brier_mean": None,
            "current_brier_mean": None, "delta_brier_mean": None, "tv_mean": None,
            "missing_target_pair_repeat_count": 0, "missing_target_s2_repeat_count": 0,
            "undefined_source_pair_repeat_count": 0, "undefined_source_current_repeat_count": 0,
        }
        return {
            "unit_id": unit["unit_id"], "animal": str(unit["animal"]),
            "anesthesia": int(unit["anesthesia"]), "neuron": unit["neuron"],
            "requested": False, "expected_record_ids": record_ids,
            "n_expected_repeats": len(record_ids), "status": "not_requested_smoke",
            **model_rows, "primary": primary,
            "current_vs_prior": {"status": "not_requested_smoke", "left_brier_mean": None,
                                 "right_brier_mean": None, "delta_brier_mean": None},
            "history_vs_prior": {"status": "not_requested_smoke", "left_brier_mean": None,
                                 "right_brier_mean": None, "delta_brier_mean": None},
        }
    model_rows = {}
    for model in MODELS:
        item_rows = [record["forecasts"][model] for record in records]
        if item_rows and all(row["score_status"] == "scored" for row in item_rows):
            scores = [Fraction(row["brier"]) for row in item_rows]
            model_rows[model] = {"status": "defined", "score_mean": sum(scores, Fraction()) / len(scores)}
        else:
            score_statuses = {row["score_status"] for row in item_rows}
            forecast_statuses = {row["status"] for row in item_rows}
            if any(status in ("target_s2_unsupported", "unsupported_target_query") for status in score_statuses):
                status = "missing_expected_repeat"
            else:
                status = next((candidate for candidate in (
                    "undefined_source_pair", "undefined_source_current", "undefined_source_prior"
                ) if candidate in forecast_statuses), "missing_expected_repeat")
            model_rows[model] = {"status": status, "score_mean": None}

    h = model_rows["history"]
    c = model_rows["current"]
    p = model_rows["future_prior"]
    if h["status"] == "defined" and c["status"] == "defined":
        hmean, cmean = h["score_mean"], c["score_mean"]
        query_tvs = []
        for record in records:
            hp = record["forecasts"]["history"]["probabilities"]
            cp = record["forecasts"]["current"]["probabilities"]
            query_tvs.append(core.distribution_tv(hp, cp))
        primary = {
            "status": "paired", "history_brier_mean": hmean,
            "current_brier_mean": cmean, "delta_brier_mean": hmean - cmean,
            "tv_mean": sum(query_tvs, Fraction()) / len(query_tvs),
        }
    else:
        candidates = (h["status"], c["status"])
        status = next((candidate for candidate in (
            "missing_expected_repeat", "undefined_source_pair", "undefined_source_current",
            "undefined_source_prior"
        ) if candidate in candidates), "missing_expected_repeat")
        primary = {"status": status, "history_brier_mean": None,
                   "current_brier_mean": None, "delta_brier_mean": None, "tv_mean": None}
    primary.update({
        "missing_target_pair_repeat_count": sum(
            record["states"].get("S0") is None or record["states"].get("S1") is None
            for record in records
        ),
        "missing_target_s2_repeat_count": sum(record["states"].get("S2") is None for record in records),
        "undefined_source_pair_repeat_count": sum(
            record["forecasts"]["history"]["status"] == "undefined_source_pair" for record in records
        ),
        "undefined_source_current_repeat_count": sum(
            record["forecasts"]["current"]["status"] == "undefined_source_current" for record in records
        ),
    })

    def anchor(left, right):
        if left["status"] == "defined" and right["status"] == "defined":
            return {"status": "paired", "left_brier_mean": left["score_mean"],
                    "right_brier_mean": right["score_mean"],
                    "delta_brier_mean": left["score_mean"] - right["score_mean"]}
        statuses = (left["status"], right["status"])
        if "missing_expected_repeat" in statuses:
            status = "missing_expected_repeat"
        else:
            status = next((candidate for candidate in (
                "undefined_source_pair", "undefined_source_current", "undefined_source_prior"
            ) if candidate in statuses), "missing_expected_repeat")
        return {"status": status, "left_brier_mean": None,
                "right_brier_mean": None, "delta_brier_mean": None}

    return {
        "unit_id": unit["unit_id"], "animal": str(unit["animal"]),
        "anesthesia": int(unit["anesthesia"]), "neuron": unit["neuron"],
        "requested": True, "expected_record_ids": record_ids,
        "n_expected_repeats": len(record_ids),
        "status": "supported" if all(record["target_status"] == "supported" for record in records)
                  else "unsupported_expected_repeat",
        **model_rows, "primary": primary,
        "current_vs_prior": anchor(c, p), "history_vs_prior": anchor(h, p),
    }


def _check_record(comparison, path, expected, observed, include_source_pair=False):
    if not isinstance(observed, dict):
        comparison.equal("record_status", path, "record object", observed)
        return
    for key in ("record_id", "animal", "anesthesia", "neuron", "requested", "target_status", "reasons", "states"):
        if key in expected:
            comparison.equal("record_status", f"{path}.{key}", expected[key], observed.get(key))
    observed_forecasts = observed.get("forecasts", {})
    for model in MODELS:
        exp = expected["forecasts"][model]
        obs = observed_forecasts.get(model, {})
        comparison.equal("forecast_status", f"{path}.{model}.status", exp["status"], obs.get("status"))
        comparison.equal("forecast_status", f"{path}.{model}.score_status", exp["score_status"], obs.get("score_status"))
        comparison.vector("forecast_probability", f"{path}.{model}.probabilities",
                          exp["probabilities"], obs.get("probabilities"))
        comparison.equal("forecast_status", f"{path}.{model}.target_s2", exp["target_s2"], obs.get("target_s2"))
        comparison.fraction("record_brier", f"{path}.{model}.brier", exp["brier"], obs.get("brier"))
        if exp["brier"] is not None and not Fraction(0) <= Fraction(exp["brier"]) <= Fraction(2):
            comparison.equal("record_brier_bounds", f"{path}.{model}.brier", "in [0,2]", exp["brier"])


def _check_unit(comparison, path, expected, observed, include_tv=True):
    if not isinstance(observed, dict):
        comparison.equal("unit_status", path, "unit object", observed)
        return
    for key in ("unit_id", "animal", "anesthesia", "neuron", "requested", "expected_record_ids",
                "n_expected_repeats", "status"):
        comparison.equal("unit_status", f"{path}.{key}", expected[key], observed.get(key))
    for model in MODELS:
        exp, obs = expected[model], observed.get(model, {})
        comparison.equal("unit_status", f"{path}.{model}.status", exp["status"], obs.get("status"))
        comparison.fraction("unit_score", f"{path}.{model}.score_mean",
                            exp["score_mean"], obs.get("score_mean"))
    for field in ("primary", "current_vs_prior", "history_vs_prior"):
        exp, obs = expected[field], observed.get(field, {})
        for key, value in exp.items():
            if key.endswith("_mean"):
                comparison.fraction("unit_score", f"{path}.{field}.{key}", value, obs.get(key))
            else:
                comparison.equal("unit_status", f"{path}.{field}.{key}", value, obs.get(key))


def _expected_record_tv(base_record, scenario_record, requested):
    if not requested:
        return {model: {"status": "not_requested_smoke", "tv": None} for model in MODELS}
    result = {}
    for model in MODELS:
        left = base_record["forecasts"][model]
        right = scenario_record["forecasts"][model]
        if left["status"] != "defined":
            result[model] = {"status": "full_source_undefined", "tv": None}
        elif right["status"] != "defined":
            result[model] = {"status": "scenario_source_undefined", "tv": None}
        else:
            result[model] = {"status": "defined", "tv": core.distribution_tv(
                left["probabilities"], right["probabilities"]
            )}
    return result


def _expected_unit_tv(unit, base_records, scenario_records, requested):
    if not requested:
        return {model: {"status": "not_requested_smoke", "tv_mean": None} for model in MODELS}
    result = {}
    for model in MODELS:
        values = []
        complete = True
        for record_id in unit["expected_record_ids"]:
            item = _expected_record_tv(
                base_records[(str(record_id), unit["neuron"])],
                scenario_records[(str(record_id), unit["neuron"])], True
            )[model]
            if item["status"] != "defined":
                complete = False
                break
            values.append(Fraction(item["tv"]))
        result[model] = {
            "status": "defined" if complete and values else "undefined_expected_repeat",
            "tv_mean": sum(values, Fraction()) / len(values) if complete and values else None,
        }
    return result


def _check_tv(comparison, path, expected, observed, unit_level=False):
    for model in MODELS:
        exp = expected[model]
        obs = observed.get(model, {}) if isinstance(observed, dict) else {}
        metric = "tv_mean" if unit_level else "tv"
        comparison.equal("prediction_tv_status", f"{path}.{model}.status", exp["status"], obs.get("status"))
        comparison.fraction("prediction_tv", f"{path}.{model}.{metric}", exp[metric], obs.get(metric))


def _expected_risk(unit_map, unit_ids):
    unit_ids = list(unit_ids)
    model_values = {model: [] for model in MODELS}
    deltas = []
    for unit_id in unit_ids:
        unit = unit_map[unit_id]
        if any(unit[model]["status"] != "defined" for model in MODELS):
            raise ValueError(f"risk mask contains unsupported unit {unit_id}")
        for model in MODELS:
            model_values[model].append(Fraction(unit[model]["score_mean"]))
        deltas.append(Fraction(unit["history"]["score_mean"]) - Fraction(unit["current"]["score_mean"]))
    summaries = {}
    for model in MODELS:
        exact = core.exact_summary(model_values[model])
        summaries[model] = {key: exact[key] for key in ("n", "mean", "median", "min", "max")}
    delta = core.exact_summary(deltas)
    summaries["delta"] = {key: delta[key] for key in ("n", "mean", "median", "min", "max")}
    return {
        "unit_ids": unit_ids, **summaries,
        "delta_sign_counts": {key: delta[key] for key in ("negative", "zero", "positive")},
    }


def _check_risk(comparison, path, expected, observed):
    if not isinstance(observed, dict):
        comparison.equal("risk_summary", path, "risk summary object", observed)
        return
    comparison.equal("risk_summary", f"{path}.unit_ids", expected["unit_ids"], observed.get("unit_ids"))
    for metric in ("history", "current", "future_prior", "delta"):
        row = observed.get(metric, {})
        for field in ("n", "mean", "median", "min", "max"):
            value = expected[metric][field]
            if field == "n":
                comparison.equal("risk_summary", f"{path}.{metric}.{field}", value, row.get(field))
            else:
                comparison.fraction("risk_summary", f"{path}.{metric}.{field}", value, row.get(field))
    for field, value in expected["delta_sign_counts"].items():
        comparison.equal("risk_summary", f"{path}.delta_sign_counts.{field}",
                         value, observed.get("delta_sign_counts", {}).get(field))


def _expected_endpoint(domain_name, unit_ids, units, triple_map, unit_map):
    unit_ids = list(unit_ids)
    target_rows = []
    counts = {str(state): 0 for state in core.CLASSES}
    known_s2 = []
    for unit_id in unit_ids:
        unit = units[unit_id]
        for record_id in unit["expected_record_ids"]:
            triple = triple_map[(str(record_id), unit["neuron"])]
            target_rows.append(triple)
            value = triple["states"].get("S2")
            if value in core.CLASSES:
                counts[str(value)] += 1
                known_s2.append(value)
    expected_slots = sum(len(units[unit_id]["expected_record_ids"]) for unit_id in unit_ids)
    coverage = bool(unit_ids) and len(known_s2) == expected_slots
    constant = len(set(known_s2)) == 1 if coverage and known_s2 else None
    prior_defined = [unit_id for unit_id in unit_ids
                     if unit_map[unit_id]["future_prior"]["status"] == "defined"]
    prior_undefined = [unit_id for unit_id in unit_ids if unit_id not in set(prior_defined)]
    prior_losses = [Fraction(unit_map[unit_id]["future_prior"]["score_mean"])
                    for unit_id in prior_defined]
    if not unit_ids:
        guard = "unknown_empty_domain"
    elif not coverage:
        guard = "unknown_incomplete_target"
    elif prior_undefined:
        guard = "unknown_prior_loss_undefined"
    elif all(loss == 0 for loss in prior_losses):
        guard = "observed_zero_prior_loss_ceiling"
    else:
        guard = "not_zero_prior_loss"
    return {
        "domain_name": domain_name,
        "domain_unit_ids": unit_ids,
        "domain_record_ids": [str(row["record_id"]) for row in target_rows],
        "s2_class_counts": counts,
        "s2_record_n": len(known_s2),
        "expected_s2_record_n": expected_slots,
        "s2_coverage_complete": coverage,
        "s2_constant": constant,
        "future_prior_defined_unit_ids": prior_defined,
        "future_prior_undefined_unit_ids": prior_undefined,
        "zero_prior_loss_guard": {
            "status": guard,
            "observed_zero_prior_loss_ceiling": guard == "observed_zero_prior_loss_ceiling",
            "prior_unit_loss_ids": list(prior_defined),
            "interpretation": "Endpoint ceiling diagnostic only; empty, incomplete, or constant target domains are not mechanism evidence.",
        },
        "interpretation_boundary": "Descriptive target endpoint only; no mechanistic evidence.",
    }


def _check_endpoint(comparison, path, expected, observed):
    if not isinstance(observed, dict):
        comparison.equal("endpoint", path, "endpoint object", observed)
        return
    for field in ("domain_name", "domain_unit_ids", "domain_record_ids", "s2_class_counts",
                  "s2_record_n", "expected_s2_record_n", "s2_coverage_complete", "s2_constant",
                  "future_prior_defined_unit_ids", "future_prior_undefined_unit_ids",
                  "interpretation_boundary"):
        comparison.equal("endpoint", f"{path}.{field}", expected[field], observed.get(field))
    guard = expected["zero_prior_loss_guard"]
    actual_guard = observed.get("zero_prior_loss_guard", {})
    for field in ("status", "observed_zero_prior_loss_ceiling", "prior_unit_loss_ids", "interpretation"):
        comparison.equal("endpoint", f"{path}.zero_prior_loss_guard.{field}",
                         guard[field], actual_guard.get(field))


def _expected_m0_coverage(m0_ids, full_m0_ids, unit_map):
    models = {}
    for model in MODELS:
        defined = [unit_id for unit_id in m0_ids if unit_map[unit_id][model]["status"] == "defined"]
        undefined = [unit_id for unit_id in m0_ids if unit_map[unit_id][model]["status"] != "defined"]
        by_status = defaultdict(list)
        for unit_id in undefined:
            by_status[unit_map[unit_id][model]["status"]].append(unit_id)
        models[model] = {
            "defined_unit_ids": defined, "defined_n": len(defined),
            "undefined_unit_ids": undefined,
            "undefined_unit_ids_by_status": {status: ids for status, ids in sorted(by_status.items())},
        }
    return {
        "unit_ids": list(m0_ids), "fixed_full_M0_unit_ids": list(full_m0_ids),
        "requested_M0_unit_n": len(m0_ids), "full_M0_unit_n": len(full_m0_ids),
        "not_requested_M0_unit_ids": [unit_id for unit_id in full_m0_ids if unit_id not in set(m0_ids)],
        "models": models,
    }


def _check_m0_coverage(comparison, path, expected, observed):
    if not isinstance(observed, dict):
        comparison.equal("m0_coverage", path, "coverage object", observed)
        return
    for key in ("unit_ids", "fixed_full_M0_unit_ids", "requested_M0_unit_n", "full_M0_unit_n",
                "not_requested_M0_unit_ids"):
        comparison.equal("m0_coverage", f"{path}.{key}", expected[key], observed.get(key))
    actual_models = observed.get("models", {})
    for model in MODELS:
        exp, obs = expected["models"][model], actual_models.get(model, {})
        for key, value in exp.items():
            comparison.equal("m0_coverage", f"{path}.models.{model}.{key}", value, obs.get(key))


def _support_ids(requested_unit_ids, units, triple_map, baseline_units, scenario_units):
    output = {key: [] for key in (
        "data_missing", "original_history_undefined", "scenario_history_undefined",
        "scenario_current_undefined", "scenario_history_and_current_both_undefined",
    )}
    for unit_id in requested_unit_ids:
        unit = units[unit_id]
        records = [triple_map[(str(record_id), unit["neuron"])] for record_id in unit["expected_record_ids"]]
        if any(row["status"] != "supported" or any(row["states"].get(name) is None for name in ("S0", "S1", "S2"))
               for row in records):
            output["data_missing"].append(unit_id)
        if baseline_units[unit_id]["history"]["status"] != "defined":
            output["original_history_undefined"].append(unit_id)
        if scenario_units[unit_id]["history"]["status"] != "defined":
            output["scenario_history_undefined"].append(unit_id)
        if scenario_units[unit_id]["current"]["status"] != "defined":
            output["scenario_current_undefined"].append(unit_id)
        if (scenario_units[unit_id]["history"]["status"] != "defined"
                and scenario_units[unit_id]["current"]["status"] != "defined"):
            output["scenario_history_and_current_both_undefined"].append(unit_id)
    return output


def _check_source_row(comparison, path, actual, unit, fold, original_rebuild,
                      original_conditionals, scenario_animal, requested):
    if not isinstance(actual, dict):
        comparison.equal("source_fold", path, "source-fold object", actual)
        actual = {}
    eligible = sorted({str(animal) for animal in fold["eligible_source_animals"]}, key=int)
    donors = fold["_audit_donors"]
    if not requested:
        action = "not_requested_smoke"
        for key, value in {
            "fold_id": unit["unit_id"], "requested": False, "source_action": action,
            "eligible_source_animal_ids": eligible, "D_before": len(eligible), "D_after": None,
            "source_record_n_before": len(fold.get("source_contributions", [])),
            "source_record_n_after": None, "removed_source_record_n": 0,
            "removed_source_record_ids": [], "removed_source_records": [],
            "removed_contribution_mass": Fraction(),
            "source_joint_mass_before": Fraction(1) if eligible else Fraction(),
            "source_joint_mass_after": None, "source_status_after": "not_requested_smoke",
            "source_prior_probabilities": None, "pair_source_dependence": [], "pair_coverage_after": [],
        }.items():
            if key in ("removed_contribution_mass", "source_joint_mass_before", "source_joint_mass_after"):
                comparison.fraction("source_fold", f"{path}.{key}", value, actual.get(key))
            else:
                comparison.equal("source_fold", f"{path}.{key}", value, actual.get(key))
        return {"action": action, "joint": None, "conditionals": None, "donors": None}

    outcome, expected_donors = core.scenario_donors(
        scenario_animal, donors, heldout_animals=(unit["animal"],)
    )
    action = "deleted" if outcome == "affected" else outcome
    removed = [
        row for row in fold.get("source_contributions", [])
        if action == "deleted" and str(row["animal"]) == str(scenario_animal)
    ]
    removed = sorted(removed, key=lambda row: int(row["record_id"]))
    removed_mass = sum((Fraction(row["weight"]["exact"]) for row in removed), Fraction())
    after_rebuild = core.rebuild_joint_from_animal_repeats(expected_donors)
    after_conditionals = core.derive_conditionals(after_rebuild["joint"])
    expected_removed_ids = [str(row["record_id"]) for row in removed]
    expected_removed_records = [
        {"record_id": str(row["record_id"]), "animal": str(row["animal"]),
         "states": list(row["states"]), "weight": Fraction(row["weight"]["exact"])}
        for row in removed
    ]
    comparison.equal("source_fold", f"{path}.fold_id", unit["unit_id"], actual.get("fold_id"))
    comparison.equal("source_fold", f"{path}.requested", True, actual.get("requested"))
    comparison.equal("source_action", f"{path}.source_action", action, actual.get("source_action"))
    comparison.equal("source_fold", f"{path}.eligible_source_animal_ids", eligible,
                     actual.get("eligible_source_animal_ids"))
    comparison.equal("source_fold", f"{path}.D_before", len(eligible), actual.get("D_before"))
    comparison.equal("source_fold", f"{path}.D_after",
                     len(expected_donors), actual.get("D_after"))
    comparison.equal("source_fold", f"{path}.source_record_n_before",
                     len(fold.get("source_contributions", [])), actual.get("source_record_n_before"))
    comparison.equal("source_fold", f"{path}.source_record_n_after",
                     sum(map(len, expected_donors.values())), actual.get("source_record_n_after"))
    comparison.equal("source_fold", f"{path}.removed_source_record_n",
                     len(expected_removed_ids), actual.get("removed_source_record_n"))
    comparison.equal("source_fold", f"{path}.removed_source_record_ids",
                     expected_removed_ids, actual.get("removed_source_record_ids"))
    comparison.fraction("source_fold", f"{path}.removed_contribution_mass",
                        removed_mass, actual.get("removed_contribution_mass"))
    comparison.fraction("source_fold", f"{path}.source_joint_mass_before",
                        Fraction(1) if eligible else Fraction(), actual.get("source_joint_mass_before"))
    expected_mass_after = Fraction(1) if expected_donors else Fraction()
    comparison.fraction("source_fold", f"{path}.source_joint_mass_after",
                        expected_mass_after, actual.get("source_joint_mass_after"))
    comparison.equal("source_fold", f"{path}.source_status_after",
                     "computed" if expected_donors else "no_source", actual.get("source_status_after"))
    comparison.equal("source_fold", f"{path}.source_joint_cell_n_after",
                     27 if expected_donors else 0, actual.get("source_joint_cell_n_after"))
    comparison.vector("source_probability", f"{path}.source_prior_probabilities",
                      after_conditionals["prior"], actual.get("source_prior_probabilities"))
    actual_removed = actual.get("removed_source_records", [])
    comparison.equal("source_fold", f"{path}.removed_source_records.length",
                     len(expected_removed_records), len(actual_removed))
    actual_removed_by_id = {str(row.get("record_id")): row for row in actual_removed}
    for row in expected_removed_records:
        observed = actual_removed_by_id.get(row["record_id"])
        if observed is None:
            comparison.equal("source_fold", f"{path}.removed_source_record.{row['record_id']}", "present", None)
            continue
        comparison.equal("source_fold", f"{path}.removed_source_record.{row['record_id']}.animal",
                         row["animal"], str(observed.get("animal")))
        comparison.equal("source_fold", f"{path}.removed_source_record.{row['record_id']}.states",
                         row["states"], observed.get("states"))
        comparison.fraction("source_fold", f"{path}.removed_source_record.{row['record_id']}.weight",
                            row["weight"], observed.get("weight"))
    observed_pair_rows = actual.get("pair_source_dependence", [])
    _check_pair_dependence(comparison, f"{path}.pair_source_dependence", observed_pair_rows,
                           donors, original_rebuild, original_conditionals, scenario_animal, action)
    observed_pair_coverage = actual.get("pair_coverage_after", [])
    filtered_rebuild = after_rebuild
    _check_pair_coverage(comparison, "post_delete_pair_coverage", f"{path}.pair_coverage_after",
                         observed_pair_coverage, expected_donors, filtered_rebuild, after_conditionals)
    observed_joint = _joint_from_pair_rows(observed_pair_coverage, comparison,
                                           f"{path}.pair_coverage_after")
    _check_joint(comparison, "post_delete_joint_cells", f"{path}.J_after",
                 after_rebuild["joint"], observed_joint)
    # Confirm that the independently rebuilt survivor weights match every reported source repeat.
    for pair_row in observed_pair_coverage:
        pair = (int(pair_row["S0"]), int(pair_row["S1"]))
        expected_matches = _expected_matches(expected_donors, after_rebuild["record_weights"], pair)
        actual_matches = {str(row["record_id"]): row
                          for row in pair_row.get("source_matching_records", [])}
        for match in expected_matches:
            observed = actual_matches.get(match["record_id"])
            if observed is None:
                continue
            comparison.fraction("survivor_weights",
                                f"{path}.pair.{pair}.record.{match['record_id']}",
                                match["contribution_mass"], observed.get("contribution_mass"))
    return {"action": action, "joint": after_rebuild["joint"],
            "conditionals": after_conditionals, "donors": expected_donors,
            "rebuild": after_rebuild, "removed_mass": removed_mass}


def _record_pair_expected(triple, source_expected, original_rebuild, original_conditionals,
                          scenario_animal, requested):
    states = triple["states"]
    if not requested:
        return {"status": "not_requested_smoke", "S0": None, "S1": None,
                "original_pair_mass": None, "removed_pair_mass": None,
                "scenario_rho_ijq": None, "rho_max_iq": None,
                "rho_max_source_animal_ids": [], "supporting_source_animal_ids": []}
    s0, s1 = states.get("S0"), states.get("S1")
    if s0 not in core.CLASSES or s1 not in core.CLASSES:
        return {"status": "unsupported_target_query", "S0": s0, "S1": s1,
                "original_pair_mass": None, "removed_pair_mass": None,
                "scenario_rho_ijq": None, "rho_max_iq": None,
                "rho_max_source_animal_ids": [], "supporting_source_animal_ids": []}
    pair = (s0, s1)
    measure = core.pair_donor_contributions(
        source_expected["donors"], original_rebuild["record_weights"], pair, original_rebuild["joint"]
    )
    removed_mass = measure["donor_contributions"].get(str(scenario_animal), Fraction())
    return {
        "status": "defined" if measure["pair_mass"] else "zero_source_pair_mass",
        "S0": s0, "S1": s1, "original_pair_mass": measure["pair_mass"],
        "removed_pair_mass": removed_mass,
        "scenario_rho_ijq": (removed_mass / measure["pair_mass"] if measure["pair_mass"] else None),
        "rho_max_iq": measure["max_rho"],
        "rho_max_source_animal_ids": measure["max_animal_ids"],
        "supporting_source_animal_ids": sorted(measure["donor_contributions"], key=int),
    }


def _check_record_pair(comparison, path, expected, observed):
    if not isinstance(observed, dict):
        comparison.equal("record_rho", path, "record pair object", observed)
        return
    for key in ("status", "S0", "S1", "supporting_source_animal_ids"):
        comparison.equal("record_rho", f"{path}.{key}", expected[key], observed.get(key))
    comparison.unordered_unique_string_ids(
        "record_rho", f"{path}.rho_max_source_animal_ids",
        expected["rho_max_source_animal_ids"], observed.get("rho_max_source_animal_ids")
    )
    for key in ("original_pair_mass", "removed_pair_mass", "scenario_rho_ijq", "rho_max_iq"):
        comparison.fraction("record_rho", f"{path}.{key}", expected[key], observed.get(key))


def _check_scenario_action_counts(comparison, path, scenario, expected_actions):
    counts = Counter(expected_actions)
    expected = {
        "deleted": counts["deleted"], "already_target_held_out": counts["already_target_held_out"],
        "not_eligible": counts["not_eligible"], "not_requested_smoke": counts["not_requested_smoke"],
        "affected_applicable_target_unit_n": counts["deleted"],
        "no_op_target_unit_n": counts["already_target_held_out"] + counts["not_eligible"],
        "not_requested_target_unit_n": counts["not_requested_smoke"],
        "applicability_basis": "Original eligible donor with positive removed mass; never forecast or score change.",
    }
    for key, value in expected.items():
        comparison.equal("scenario_action_counts", f"{path}.{key}", value,
                         scenario.get("source_action_counts", {}).get(key))


def _bundle_digests():
    return {
        "run_experiment.py": sha256_file(PRODUCER_PATH),
        "result_schema.json": sha256_file(SCHEMA_PATH),
        "CARD.zh-CN.md": sha256_file(CARD_PATH),
        "test_source_sensitivity.py": sha256_file(TEST_PATH),
    }


def _verify_bundle_pins(comparison):
    pins = load_json(BUNDLE_PINS_PATH)
    observed_files = pins.get("files", {})
    expected_paths = sorted((
        "experiments/toyoshima_source_sensitivity/run_experiment.py",
        "experiments/toyoshima_source_sensitivity/result_schema.json",
        "experiments/toyoshima_source_sensitivity/CARD.zh-CN.md",
        "experiments/toyoshima_source_sensitivity/protocol.json",
        "experiments/toyoshima_source_sensitivity/test_source_sensitivity.py",
    ))
    comparison.equal("producer_bundle_pin_set", "files", expected_paths, sorted(observed_files))
    for path in expected_paths:
        expected = observed_files.get(path)
        actual = sha256_file(ROOT / path)
        comparison.equal("producer_bundle_hash", path, expected, actual)
    return pins


def _verify_receipt_provenance(comparison, protocol, receipt, result):
    receipt_sha = sha256_file(INPUT_RECEIPT_PATH)
    comparison.equal("receipt_binding", "input_receipt.sha256",
                     FROZEN_INPUT_RECEIPT_SHA256, receipt_sha)
    comparison.equal("receipt", "result.provenance.input_receipt_path",
                     "experiments/toyoshima_source_sensitivity/input_receipt.json",
                     result.get("provenance", {}).get("input_receipt_path"))
    comparison.equal("receipt", "result.provenance.input_receipt_sha256",
                     receipt_sha, result.get("provenance", {}).get("input_receipt_sha256"))
    comparison.equal("receipt", "receipt.schema", "toyoshima_source_sensitivity_input_receipt_v1",
                     receipt.get("schema"))
    comparison.equal("receipt", "receipt.status", "FINAL_CODE_BOUND_INPUTS_FROZEN", receipt.get("status"))
    comparison.equal("receipt", "receipt.independent_review_attested", True,
                     receipt.get("independent_review_attested"))
    comparison.equal("receipt", "receipt.director_metadata_freeze_authorized", True,
                     receipt.get("director_metadata_freeze_authorized"))
    comparison.equal("receipt", "receipt.protocol_path",
                     "experiments/toyoshima_source_sensitivity/protocol.json", receipt.get("protocol_path"))
    comparison.equal("receipt", "receipt.protocol_sha256", sha256_file(PROTOCOL_PATH),
                     receipt.get("protocol_sha256"))
    expected_bundle = _bundle_digests()
    comparison.equal("receipt", "receipt.code_bundle_sha256", expected_bundle,
                     receipt.get("code_bundle_sha256"))
    comparison.equal("receipt", "receipt.shared_helper_dependency",
                     protocol["shared_helper_dependency"], receipt.get("shared_helper_dependency"))
    expected_inputs = {
        name: {"path": item["path"], "sha256": sha256_file(ROOT / item["path"])}
        for name, item in protocol["input_artifacts"].items()
    }
    comparison.equal("receipt", "receipt.input_artifacts", expected_inputs,
                     receipt.get("input_artifacts"))
    provenance = result.get("provenance", {})
    for key, path in (("protocol_sha256", PROTOCOL_PATH), ("schema_sha256", SCHEMA_PATH),
                      ("card_sha256", CARD_PATH), ("code_sha256", PRODUCER_PATH),
                      ("tests_sha256", TEST_PATH)):
        comparison.equal("result_provenance", f"result.provenance.{key}",
                         sha256_file(path), provenance.get(key))
    comparison.equal("result_provenance", "result.provenance.shared_helper_dependency",
                     protocol["shared_helper_dependency"], provenance.get("shared_helper_dependency"))
    comparison.equal("result_provenance", "result.provenance.input_artifacts",
                     [{"name": name, "path": item["path"], "sha256": item["sha256"]}
                      for name, item in protocol["input_artifacts"].items()],
                     provenance.get("input_artifacts"))
    comparison.equal("result_provenance", "result.provenance.shared_helper_calls",
                     protocol["shared_helper_dependency"]["allowed_pure_functions"],
                     provenance.get("shared_helper_calls"))
    return receipt_sha


def _requested_animals(phase, protocol, units):
    if phase == "smoke":
        return list(protocol["scenario_design"]["smoke_target_animals"])
    return sorted({str(unit["animal"]) for unit in units}, key=int)


def run_full_independent_audit(phase, go):
    if phase not in ("smoke", "full") or not go:
        raise ValueError("real audit requires a selected phase and explicit --go after parent authorization")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1" or sys.dont_write_bytecode is not True:
        raise ValueError("real audit requires PYTHONDONTWRITEBYTECODE=1 and sys.dont_write_bytecode=True")
    if any(os.environ.get(name) != "1" for name in THREAD_ENV):
        raise ValueError("real audit requires each BLAS/OpenMP thread variable to equal 1")
    audit_path = SMOKE_AUDIT_PATH if phase == "smoke" else FULL_AUDIT_PATH
    if audit_path.exists():
        raise FileExistsError(f"refusing to overwrite independent receipt {audit_path}")
    if not INPUT_RECEIPT_PATH.is_file():
        raise FileNotFoundError("real audit requires parent-frozen input receipt")
    if FROZEN_INPUT_RECEIPT_SHA256 is None:
        raise ValueError("bind FROZEN_INPUT_RECEIPT_SHA256 after parent metadata freeze before real auditing")
    protocol = load_json(PROTOCOL_PATH)
    schema = load_json(SCHEMA_PATH)
    schema_refs = validate_local_schema_pointers(schema)
    receipt = load_json(INPUT_RECEIPT_PATH)
    result_path = ROOT / protocol["execution"]["outputs"][phase]
    if not result_path.is_file():
        raise FileNotFoundError(f"producer {phase} result is not present: {result_path}")
    result_sha = sha256_file(result_path)
    result = load_json(result_path)
    frozen = frozen_inputs.load_frozen_metadata()
    comparison = Comparison()
    # Recheck pins into the actual receipt rather than relying on the pre-freeze note.
    _verify_bundle_pins(comparison)
    receipt_sha = _verify_receipt_provenance(comparison, protocol, receipt, result)
    scenarios_ids = list(frozen["eligible_animal_ids"])
    protocol_scenario_ids = [
        str(value) for value in protocol["scenario_design"]["source_animal_ids"]
    ]
    comparison.equal("scenario_domain", "protocol_vs_frozen_source_union",
                     scenarios_ids, protocol_scenario_ids)
    requested_animals = _requested_animals(phase, protocol, frozen["source"]["unit_rows"])
    comparison.equal("top_level", "schema", "toyoshima_source_sensitivity_results_v1", result.get("schema"))
    comparison.equal("top_level", "phase", phase, result.get("phase"))
    comparison.equal("top_level", "status", "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
                     result.get("status"))
    comparison.equal("top_level", "explicit_go", True, result.get("explicit_go"))
    comparison.equal("top_level", "requested_target_animals", requested_animals,
                     result.get("requested_target_animals"))
    comparison.equal("top_level", "source_scenario_ids", scenarios_ids,
                     result.get("source_scenario_ids"))
    comparison.equal("top_level", "fixed_slots", {
        "record_rows": 80, "unit_rows": 76, "stratum_rows": 8, "source_scenario_n": 17
    }, result.get("fixed_slots"))
    frozen_m0_by_stratum = {
        f"AN{anesthesia}:{neuron}": list(unit_ids)
        for (anesthesia, neuron), unit_ids in frozen["m0_by_stratum"].items()
    }
    comparison.equal("top_level", "fixed_M0_by_stratum", frozen_m0_by_stratum,
                     result.get("fixed_M0_by_stratum"))
    comparison.equal("fixed_M0", "protocol_vs_frozen_revision_2_M0",
                     frozen_m0_by_stratum, protocol["fixed_analysis"]["M0_by_stratum"])
    comparison.equal("fixed_M0", "result_vs_frozen_revision_2_M0",
                     frozen_m0_by_stratum, result.get("fixed_M0_by_stratum"))

    units = {row["unit_id"]: row for row in frozen["source"]["unit_rows"]}
    baseline_units_meta = {row["unit_id"]: row for row in frozen["baseline"]["unit_rows"]}
    fold_map = frozen["source_fold_map"]
    triple_map = frozen["triple_map"]
    # Verify target states and expected-repeat metadata against the pinned revision_2 result.
    baseline_record_meta = {(str(row["record_id"]), row["neuron"]): row
                            for row in frozen["baseline"]["record_rows"]}
    comparison.equal("fixed_slots", "cached.triple_rows", 80, len(triple_map))
    comparison.equal("fixed_slots", "cached.source_folds", 76, len(fold_map))
    for key, triple in triple_map.items():
        baseline_record = baseline_record_meta.get(key)
        if baseline_record is None:
            comparison.equal("target_parity", f"baseline_record.{key}", "present", None)
            continue
        comparison.equal("target_parity", f"baseline_record.{key}.states",
                         triple["states"], baseline_record.get("states"))
    for unit_id, unit in units.items():
        baseline_unit = baseline_units_meta.get(unit_id)
        if baseline_unit is None:
            comparison.equal("repeat_metadata", f"baseline_unit.{unit_id}", "present", None)
            continue
        comparison.equal("repeat_metadata", f"baseline_unit.{unit_id}.expected_record_ids",
                         unit["expected_record_ids"], baseline_unit.get("expected_record_ids"))

    original_rebuilds = {}
    original_conditionals = {}
    source_donors = frozen["fold_donors"]
    source_inventory_rows = result.get("source_inventory", [])
    comparison.equal("fixed_slots", "result.source_inventory.length", 76, len(source_inventory_rows))
    source_inventory_by_id = {
        str(row["fold_id"]): row for row in source_inventory_rows
        if isinstance(row, dict) and row.get("fold_id") is not None
    }
    comparison.equal("fixed_slots", "result.source_inventory.unique_fold_ids", 76,
                     len(source_inventory_by_id))
    concentration_report = []
    for unit_id in sorted(units, key=lambda value: (
        int(units[value]["animal"]), int(units[value]["anesthesia"]), units[value]["neuron"]
    )):
        unit = units[unit_id]
        fold = fold_map[unit_id]
        donors = source_donors[unit_id]
        rebuilt = core.rebuild_joint_from_animal_repeats(donors)
        conditionals = core.derive_conditionals(rebuilt["joint"])
        original_rebuilds[unit_id] = rebuilt
        original_conditionals[unit_id] = conditionals
        cached_contributions = fold.get("source_contributions", [])
        cached_weights = {str(row["record_id"]): Fraction(row["weight"]["exact"])
                          for row in cached_contributions}
        comparison.equal("source_rebuild", f"{unit_id}.D", len(donors), len(fold["eligible_source_animals"]))
        comparison.equal("source_rebuild", f"{unit_id}.D_range", True,
                         protocol["cohort_and_fixed_slots"]["eligible_source_D_range"]["min"]
                         <= len(donors) <= protocol["cohort_and_fixed_slots"]["eligible_source_D_range"]["max"])
        comparison.equal("source_rebuild", f"{unit_id}.record_n", len(rebuilt["record_weights"]),
                         len(cached_contributions))
        for record_id, expected_weight in rebuilt["record_weights"].items():
            comparison.fraction("source_rebuild", f"{unit_id}.record_weight.{record_id}",
                                expected_weight, _rational_json(cached_weights.get(record_id)))
        cached_joint = {}
        for cell in fold.get("source_joint_cells", []):
            cached_joint[(cell["S0"], cell["S1"], cell["S2"])] = Fraction(cell["mass"]["exact"])
        _check_joint(comparison, "source_rebuild", f"{unit_id}.cached_J",
                     rebuilt["joint"], cached_joint)
        inventory = source_inventory_by_id.get(unit_id)
        if inventory is None:
            comparison.equal("source_inventory", unit_id, "present", None)
            inventory = {}
        for key, expected_value in {
            "fold_id": unit_id, "animal": str(unit["animal"]),
            "anesthesia": int(unit["anesthesia"]), "neuron": unit["neuron"],
            "eligible_source_animal_ids": sorted(donors, key=int),
            "D_before": len(donors), "source_record_n_before": len(rebuilt["record_weights"]),
            "source_joint_cell_n": 27 if donors else 0,
            "source_status_before": "computed" if donors else "no_source",
        }.items():
            comparison.equal("source_inventory", f"{unit_id}.{key}", expected_value, inventory.get(key))
        comparison.fraction("source_inventory", f"{unit_id}.source_joint_mass_before",
                            Fraction(1) if donors else Fraction(), inventory.get("source_joint_mass_before"))
        _check_pair_coverage(comparison, "source_pair_coverage", f"{unit_id}.pair_coverage",
                             inventory.get("pair_coverage"), donors, rebuilt, conditionals)
        observed_joint = _joint_from_pair_rows(inventory.get("pair_coverage"), comparison,
                                               f"{unit_id}.pair_coverage")
        _check_joint(comparison, "source_inventory_J", f"{unit_id}.J_inventory",
                     rebuilt["joint"], observed_joint)
        _check_pair_dependence(comparison, f"{unit_id}.pair_source_dependence",
                               inventory.get("pair_source_dependence"), donors, rebuilt,
                               conditionals, scenario_animal=None, action="inventory")
        pair_report = []
        for s0 in core.CLASSES:
            for s1 in core.CLASSES:
                measure = core.pair_donor_contributions(
                    donors, rebuilt["record_weights"], (s0, s1), rebuilt["joint"]
                )
                donor_rows = []
                if measure["pair_mass"]:
                    for animal in sorted(donors, key=int):
                        mass = measure["donor_contributions"].get(str(animal), Fraction())
                        donor_rows.append({
                            "source_animal_id": str(animal),
                            "contribution_mass": _rational_json(mass),
                            "rho_ijq": _rational_json(mass / measure["pair_mass"]),
                        })
                pair_report.append({
                    "S0": s0, "S1": s1,
                    "original_pair_mass": _rational_json(measure["pair_mass"]),
                    "supporting_source_animal_ids": sorted(measure["donor_contributions"], key=int),
                    "rho_by_source_animal": donor_rows,
                    "rho_max_iq": _rational_json(measure["max_rho"]),
                    "rho_max_source_animal_ids": measure["max_animal_ids"],
                })
        concentration_report.append({
            "fold_id": unit_id, "target_animal_id": str(unit["animal"]),
            "anesthesia": int(unit["anesthesia"]), "neuron": unit["neuron"],
            "D": len(donors), "query_pairs": pair_report,
        })

    # Reconstruct the frozen baseline forecasts and unit losses independently.
    baseline_rows = {"records": {}, "units": {}}
    baseline_unit_map = {}
    baseline_record_map = {}
    baseline_output = result.get("full_source_baseline", {})
    baseline_record_rows = baseline_output.get("record_rows", [])
    baseline_unit_rows = baseline_output.get("unit_rows", [])
    baseline_output_records = {(str(row["record_id"]), row["neuron"]): row
                               for row in baseline_record_rows}
    baseline_output_units = {row["unit_id"]: row for row in baseline_unit_rows}
    comparison.equal("fixed_slots", "full_source_baseline.record_rows.length", 80,
                     len(baseline_record_rows))
    comparison.equal("fixed_slots", "full_source_baseline.unit_rows.length", 76,
                     len(baseline_unit_rows))
    comparison.equal("fixed_slots", "full_source_baseline.record_rows.unique", 80,
                     len(baseline_output_records))
    comparison.equal("fixed_slots", "full_source_baseline.unit_rows.unique", 76,
                     len(baseline_output_units))
    requested_set = set(requested_animals)
    for triple_key, triple in triple_map.items():
        unit_id = f"{triple['animal']}:AN{int(triple['anesthesia'])}:{triple['neuron']}"
        requested = str(triple["animal"]) in requested_set
        expected = _expected_record(triple, original_conditionals[unit_id], requested)
        baseline_rows["records"][triple_key] = expected
        observed = baseline_output_records.get(triple_key)
        _check_record(comparison, f"baseline.record.{triple_key}", expected, observed)
        baseline_record_map[triple_key] = expected
        if observed is not None:
            comparison.equal("baseline_tv", f"baseline.record.{triple_key}.tv_reference",
                             {model: {"status": "full_source_reference", "tv": None} for model in MODELS},
                             observed.get("source_scenario_vs_full_source_tv"))
    for unit_id, unit in units.items():
        record_map_for_unit = baseline_record_map
        expected = _expected_unit(unit, record_map_for_unit, str(unit["animal"]) in requested_set)
        baseline_rows["units"][unit_id] = expected
        baseline_unit_map[unit_id] = expected
        observed = baseline_output_units.get(unit_id)
        _check_unit(comparison, f"baseline.unit.{unit_id}", expected, observed)
        if observed is not None:
            expected_tv_ref = {model: {"status": "full_source_reference", "tv_mean": None} for model in MODELS}
            comparison.equal("baseline_tv", f"baseline.unit.{unit_id}.tv_reference",
                             expected_tv_ref, observed.get("source_scenario_vs_full_source_tv"))

    m0_by_stratum = frozen_m0_by_stratum
    scenario_result_rows = result.get("scenario_results", [])
    comparison.equal("scenario_slots", "scenario_results.length", 17, len(scenario_result_rows))
    scenario_results = {
        str(row["source_animal_id"]): row for row in scenario_result_rows
        if isinstance(row, dict) and row.get("source_animal_id") is not None
    }
    comparison.equal("scenario_slots", "scenario_results.unique_ids", 17, len(scenario_results))
    comparison.equal("scenario_slots", "scenario_result_ids", scenarios_ids,
                     sorted(scenario_results, key=int))
    scenario_unit_maps = {}
    scenario_source_maps = {}
    scenario_conditionals = {}
    source_scenario_audit_counts = Counter()
    scenario_action_counts_by_animal = {}
    mstar_exit_report = []
    for scenario_animal in scenarios_ids:
        scenario = scenario_results.get(scenario_animal)
        if scenario is None:
            comparison.equal("scenario_slots", f"scenario.{scenario_animal}", "present", None)
            scenario = {}
        source_fold_rows = scenario.get("source_folds", [])
        comparison.equal("scenario_slots", f"scenario.{scenario_animal}.source_folds.length",
                         76, len(source_fold_rows))
        rows_by_fold = {row["fold_id"]: row for row in source_fold_rows}
        comparison.equal("scenario_slots", f"scenario.{scenario_animal}.source_folds.unique_ids",
                         76, len(rows_by_fold))
        expected_source_rows = {}
        post_conditionals_by_fold = {}
        expected_actions = []
        for unit_id, unit in units.items():
            fold = dict(fold_map[unit_id])
            fold["_audit_donors"] = source_donors[unit_id]
            requested = str(unit["animal"]) in requested_set
            source_row = rows_by_fold.get(unit_id)
            if source_row is None:
                comparison.equal("scenario_slots", f"scenario.{scenario_animal}.fold.{unit_id}", "present", None)
            outcome = _check_source_row(
                comparison, f"scenario.{scenario_animal}.fold.{unit_id}", source_row,
                unit, fold, original_rebuilds[unit_id], original_conditionals[unit_id],
                scenario_animal, requested,
            )
            expected_source_rows[unit_id] = {"source_action": outcome["action"]}
            expected_actions.append(outcome["action"])
            source_scenario_audit_counts[outcome["action"]] += 1
            if requested:
                post_conditionals_by_fold[unit_id] = outcome["conditionals"]
            else:
                post_conditionals_by_fold[unit_id] = original_conditionals[unit_id]
        _check_scenario_action_counts(comparison, f"scenario.{scenario_animal}", scenario,
                                     expected_actions)
        action_counts = Counter(expected_actions)
        scenario_action_counts_by_animal[scenario_animal] = {
            "affected_applicable_target_fold_n": action_counts["deleted"],
            "no_op_target_fold_n": (
                action_counts["already_target_held_out"] + action_counts["not_eligible"]
            ),
            "already_target_held_out_fold_n": action_counts["already_target_held_out"],
            "not_eligible_fold_n": action_counts["not_eligible"],
            "not_requested_smoke_fold_n": action_counts["not_requested_smoke"],
            "applicability_basis": "originally eligible donor removed with positive mass; not numeric change",
        }
        scenario_record_rows = scenario.get("record_rows", [])
        scenario_unit_rows = scenario.get("unit_rows", [])
        scenario_records = {(str(row["record_id"]), row["neuron"]): row
                            for row in scenario_record_rows}
        scenario_units_actual = {row["unit_id"]: row for row in scenario_unit_rows}
        comparison.equal("fixed_slots", f"scenario.{scenario_animal}.record_rows.length",
                         80, len(scenario_record_rows))
        comparison.equal("fixed_slots", f"scenario.{scenario_animal}.unit_rows.length",
                         76, len(scenario_unit_rows))
        comparison.equal("fixed_slots", f"scenario.{scenario_animal}.record_rows.unique",
                         80, len(scenario_records))
        comparison.equal("fixed_slots", f"scenario.{scenario_animal}.unit_rows.unique",
                         76, len(scenario_units_actual))
        expected_records = {}
        for triple_key, triple in triple_map.items():
            unit_id = f"{triple['animal']}:AN{int(triple['anesthesia'])}:{triple['neuron']}"
            expected = _expected_record(triple, post_conditionals_by_fold[unit_id],
                                        str(triple["animal"]) in requested_set)
            expected_records[triple_key] = expected
            observed = scenario_records.get(triple_key)
            record_path = f"scenario.{scenario_animal}.record.{triple_key}"
            _check_record(comparison, record_path, expected, observed)
            _check_record_pair(
                comparison, f"{record_path}.source_pair_dependence",
                _record_pair_expected(triple, {
                    "donors": source_donors[unit_id]
                }, original_rebuilds[unit_id], original_conditionals[unit_id],
                 scenario_animal, str(triple["animal"]) in requested_set),
                (observed or {}).get("source_pair_dependence"),
            )
            base_record = baseline_rows["records"][triple_key]
            expected_tv = _expected_record_tv(base_record, expected,
                                              str(triple["animal"]) in requested_set)
            if observed is not None:
                _check_tv(comparison, f"{record_path}.source_scenario_vs_full_source_tv",
                          expected_tv, observed.get("source_scenario_vs_full_source_tv", {}))
                if (expected_tv["history"]["status"] == "defined"
                        and expected_tv["current"]["status"] == "defined"
                        and expected["forecasts"]["history"]["brier"] is not None
                        and expected["forecasts"]["current"]["brier"] is not None
                        and base_record["forecasts"]["history"]["brier"] is not None
                        and base_record["forecasts"]["current"]["brier"] is not None):
                    scenario_delta = expected["forecasts"]["history"]["brier"] - expected["forecasts"]["current"]["brier"]
                    baseline_delta = base_record["forecasts"]["history"]["brier"] - base_record["forecasts"]["current"]["brier"]
                    source_action = expected_source_rows[unit_id]["source_action"]
                    if source_action in ("already_target_held_out", "not_eligible"):
                        comparison.equal("no_op_raw_delta", f"{record_path}.raw_delta",
                                         baseline_delta, scenario_delta)
                        if baseline_delta != 0:
                            source_scenario_audit_counts["no_op_nonzero_record_delta_preserved"] += 1
                        comparison.equal("no_op_tv", f"{record_path}.history_tv",
                                         Fraction(), expected_tv["history"]["tv"])
                        comparison.equal("no_op_tv", f"{record_path}.current_tv",
                                         Fraction(), expected_tv["current"]["tv"])
        expected_units = {}
        for unit_id, unit in units.items():
            expected = _expected_unit(unit, expected_records,
                                      str(unit["animal"]) in requested_set)
            expected["source_scenario_vs_full_source_tv"] = _expected_unit_tv(
                unit, baseline_rows["records"], expected_records,
                str(unit["animal"]) in requested_set
            )
            expected_units[unit_id] = expected
            observed = scenario_units_actual.get(unit_id)
            unit_path = f"scenario.{scenario_animal}.unit.{unit_id}"
            _check_unit(comparison, unit_path, expected, observed)
            if observed is not None:
                _check_tv(comparison, f"{unit_path}.source_scenario_vs_full_source_tv",
                          expected["source_scenario_vs_full_source_tv"],
                          observed.get("source_scenario_vs_full_source_tv", {}), unit_level=True)
                action = expected_source_rows[unit_id]["source_action"]
                if action in ("already_target_held_out", "not_eligible"):
                    baseline_delta = baseline_unit_map[unit_id]["primary"].get("delta_brier_mean")
                    scenario_delta = expected["primary"].get("delta_brier_mean")
                    comparison.equal("no_op_raw_delta", f"{unit_path}.raw_delta",
                                     baseline_delta, scenario_delta)
                    if baseline_delta is not None and Fraction(baseline_delta) != 0:
                        source_scenario_audit_counts["no_op_nonzero_unit_delta_preserved"] += 1
        scenario_unit_maps[scenario_animal] = expected_units
        scenario_source_maps[scenario_animal] = expected_source_rows
        scenario_conditionals[scenario_animal] = post_conditionals_by_fold

    # Independent M0/M* support, endpoint, risk, and active/no-op reconstruction.
    mstar_by_stratum = {}
    expected_m0_by_stratum = {}
    for anesthesia in (0, 1):
        for neuron in ("ASEL", "ASER", "BAGL", "BAGR"):
            stratum_key = f"AN{anesthesia}:{neuron}"
            full_m0 = list(m0_by_stratum[stratum_key])
            requested_m0 = [unit_id for unit_id in full_m0
                            if unit_id in units and str(units[unit_id]["animal"]) in requested_set]
            expected_m0_by_stratum[stratum_key] = requested_m0
            mstar = []
            for unit_id in requested_m0:
                all_unit_versions = [baseline_unit_map[unit_id]] + [
                    scenario_unit_maps[scenario_id][unit_id] for scenario_id in scenarios_ids
                    if scenario_id in scenario_unit_maps
                    and scenario_source_maps[scenario_id][unit_id].get("source_action") == "deleted"
                ]
                if all(
                    all(version[model]["status"] == "defined" for model in MODELS)
                    for version in all_unit_versions
                ):
                    mstar.append(unit_id)
            mstar_by_stratum[stratum_key] = mstar

            baseline_m0_risk = _expected_risk(baseline_unit_map, requested_m0)
            baseline_mstar_risk = _expected_risk(baseline_unit_map, mstar)
            base_m0_endpoint = _expected_endpoint(
                "M0", requested_m0, units, triple_map, baseline_unit_map
            )
            base_mstar_endpoint = _expected_endpoint(
                "Mstar", mstar, units, triple_map, baseline_unit_map
            )
            top = next((row for row in result.get("stratum_summaries", [])
                        if int(row["anesthesia"]) == anesthesia and row["neuron"] == neuron), None)
            if top is None:
                comparison.equal("stratum_slots", f"stratum.{stratum_key}", "present", None)
                top = {}
            comparison.equal("stratum_slots", f"stratum.{stratum_key}.M0_unit_ids",
                             requested_m0, top.get("M0_unit_ids"))
            comparison.equal("stratum_slots", f"stratum.{stratum_key}.Mstar_unit_ids",
                             mstar, top.get("Mstar_unit_ids"))
            _check_risk(comparison, f"stratum.{stratum_key}.baseline_M0_risk",
                        baseline_m0_risk, top.get("baseline_M0_risk"))
            _check_risk(comparison, f"stratum.{stratum_key}.baseline_Mstar_risk",
                        baseline_mstar_risk, top.get("baseline_Mstar_risk"))
            _check_endpoint(comparison, f"stratum.{stratum_key}.baseline_M0_endpoint",
                            base_m0_endpoint, top.get("baseline_M0_endpoint"))
            _check_endpoint(comparison, f"stratum.{stratum_key}.baseline_Mstar_endpoint",
                            base_mstar_endpoint, top.get("baseline_Mstar_endpoint"))
            m0_mean = baseline_m0_risk["delta"]["mean"]
            mstar_mean = baseline_mstar_risk["delta"]["mean"]
            mask_changed = requested_m0 != mstar
            domain_effect = (m0_mean is not None and mstar_mean is not None
                             and Fraction(m0_mean) < 0 and Fraction(mstar_mean) >= 0 and mask_changed)
            if mstar_mean is None:
                expected_status = "empty_domain"
            elif Fraction(mstar_mean) < 0:
                expected_status = "baseline_negative_on_Mstar"
            else:
                expected_status = "baseline_nonnegative_on_Mstar_not_deletion_induced_flip"
            comparison.equal("baseline_sign_context", f"stratum.{stratum_key}.baseline_Mstar_delta_status",
                             expected_status, top.get("baseline_Mstar_delta_status"))
            envelope = top.get("scenario_envelope", {})
            active_ids = []
            no_op_ids = []
            raw_expected = []
            scenario_risks = {}
            for scenario_id in scenarios_ids:
                if scenario_id not in scenario_unit_maps:
                    continue
                scenario_units_map = scenario_unit_maps[scenario_id]
                scenario_risk = _expected_risk(scenario_units_map, mstar)
                scenario_risks[scenario_id] = scenario_risk
                active = any(
                    scenario_source_maps[scenario_id][unit_id]["source_action"] == "deleted"
                    for unit_id in mstar
                )
                (active_ids if active else no_op_ids).append(scenario_id)
                raw_expected.append({
                    "source_animal_id": scenario_id,
                    "status": "active_applicable_deletion" if active else "no_op_on_Mstar",
                    "risk": scenario_risk,
                })
                scenario_result = scenario_results.get(scenario_id, {})
                scenario_rows = scenario_result.get("stratum_rows", [])
                scenario_row = next((row for row in scenario_rows
                                     if int(row["anesthesia"]) == anesthesia and row["neuron"] == neuron), None)
                path = f"scenario.{scenario_id}.stratum.{stratum_key}"
                if scenario_row is None:
                    comparison.equal("stratum_slots", path, "present", None)
                    continue
                comparison.equal("mstar_support", f"{path}.Mstar_unit_ids", mstar,
                                 scenario_row.get("Mstar_unit_ids"))
                comparison.equal("mstar_active", f"{path}.Mstar_source_scenario_active", active,
                                 scenario_row.get("Mstar_source_scenario_active"))
                comparison.equal("mstar_active", f"{path}.Mstar_source_scenario_status",
                                 "active_applicable_deletion" if active else "no_op_on_Mstar",
                                 scenario_row.get("Mstar_source_scenario_status"))
                _check_risk(comparison, f"{path}.Mstar_scenario_risk", scenario_risk,
                            scenario_row.get("Mstar_scenario_risk"))
                m0_coverage = _expected_m0_coverage(requested_m0, full_m0,
                                                   scenario_units_map)
                _check_m0_coverage(comparison, f"{path}.M0_coverage", m0_coverage,
                                   scenario_row.get("M0_coverage"))
                endpoint_m0 = _expected_endpoint("M0", requested_m0, units, triple_map,
                                                 scenario_units_map)
                endpoint_mstar = _expected_endpoint("Mstar", mstar, units, triple_map,
                                                    scenario_units_map)
                _check_endpoint(comparison, f"{path}.M0_endpoint", endpoint_m0,
                                scenario_row.get("M0_endpoint"))
                _check_endpoint(comparison, f"{path}.Mstar_endpoint", endpoint_mstar,
                                scenario_row.get("Mstar_endpoint"))
                requested_stratum_units = [unit_id for unit_id, metadata in units.items()
                                           if int(metadata["anesthesia"]) == anesthesia
                                           and metadata["neuron"] == neuron
                                           and str(metadata["animal"]) in requested_set]
                expected_support = _support_ids(requested_stratum_units, units, triple_map,
                                                baseline_unit_map, scenario_units_map)
                comparison.equal("support_ids", f"{path}.support_ids", expected_support,
                                 scenario_row.get("support_ids"))
                # A no-op preserves raw H-C; separate scenario-vs-baseline TV remains zero when defined.
                for unit_id in requested_m0:
                    source_row = scenario_source_maps[scenario_id][unit_id]
                    if source_row["source_action"] in ("already_target_held_out", "not_eligible"):
                        before = baseline_unit_map[unit_id]["primary"].get("delta_brier_mean")
                        after = scenario_units_map[unit_id]["primary"].get("delta_brier_mean")
                        comparison.equal("no_op_raw_delta", f"{path}.{unit_id}.raw_delta", before, after)
            comparison.equal("risk_envelope", f"stratum.{stratum_key}.active_ids",
                             active_ids, envelope.get("active_source_scenario_ids"))
            comparison.equal("risk_envelope", f"stratum.{stratum_key}.no_op_ids",
                             no_op_ids, envelope.get("no_op_source_scenario_ids"))
            comparison.equal("risk_envelope", f"stratum.{stratum_key}.all_raw_values",
                             raw_expected, envelope.get("all_raw_scenario_risk_values"))
            comparison.equal("risk_envelope", f"stratum.{stratum_key}.is_confidence_interval",
                             False, envelope.get("is_confidence_interval"))
            for metric in ("history", "current", "future_prior", "delta"):
                values = [Fraction(scenario_risks[scenario_id][metric]["mean"])
                          for scenario_id in active_ids
                          if scenario_risks[scenario_id][metric]["n"] > 0]
                expected_range = {
                    "n_active_scenario_means": len(values),
                    "min": min(values) if values else None,
                    "max": max(values) if values else None,
                }
                actual_range = envelope.get("finite_active_range", {}).get(metric, {})
                comparison.equal("risk_envelope", f"stratum.{stratum_key}.finite_active_range.{metric}.n",
                                 expected_range["n_active_scenario_means"],
                                 actual_range.get("n_active_scenario_means"))
                comparison.fraction("risk_envelope", f"stratum.{stratum_key}.finite_active_range.{metric}.min",
                                    expected_range["min"], actual_range.get("min"))
                comparison.fraction("risk_envelope", f"stratum.{stratum_key}.finite_active_range.{metric}.max",
                                    expected_range["max"], actual_range.get("max"))
            if not active_ids:
                comparison.equal("risk_envelope", f"stratum.{stratum_key}.no_active_status",
                                 "no_effective_perturbation_on_Mstar",
                                 envelope.get("no_active_scenario_status"))
            # Contextual sign note: only a negative M0 -> nonnegative M* shift with a changed mask
            # is a mask-composition effect. A nonnegative M* alone is not a deletion flip.
            source_scenario_audit_counts["strata_domain_composition_effect"] += int(domain_effect)

            # Mstar exclusions must have an independent sole-donor query explanation.
            excluded = [unit_id for unit_id in requested_m0 if unit_id not in set(mstar)]
            for unit_id in excluded:
                explanations = []
                unit = units[unit_id]
                for scenario_id in scenarios_ids:
                    if scenario_id not in scenario_unit_maps:
                        continue
                    source_row = scenario_source_maps[scenario_id][unit_id]
                    if source_row["source_action"] != "deleted":
                        continue
                    scenario_unit = scenario_unit_maps[scenario_id][unit_id]
                    if all(scenario_unit[model]["status"] == "defined" for model in MODELS):
                        continue
                    fold_donors = source_donors[unit_id]
                    for record_id in unit["expected_record_ids"]:
                        triple = triple_map[(str(record_id), unit["neuron"])]
                        s0, s1 = triple["states"].get("S0"), triple["states"].get("S1")
                        if s0 not in core.CLASSES or s1 not in core.CLASSES:
                            continue
                        measure = core.pair_donor_contributions(
                            fold_donors, original_rebuilds[unit_id]["record_weights"],
                            (s0, s1), original_rebuilds[unit_id]["joint"]
                        )
                        if (measure["max_rho"] == 1
                                and scenario_id in measure["max_animal_ids"]
                                and measure["rho"].get(scenario_id) == 1):
                            post_cond = scenario_conditionals[scenario_id][unit_id]
                            if post_cond["history"][(s0, s1)] is None:
                                explanations.append({
                                    "scenario_animal_id": scenario_id,
                                    "record_id": str(record_id), "S0": s0, "S1": s1,
                                    "rho_ijq": _rational_json(Fraction(1)),
                                    "rho_max_iq": _rational_json(Fraction(1)),
                                    "sole_donor_ids": measure["max_animal_ids"],
                                    "post_delete_pair_mass": _rational_json(Fraction()),
                                })
                if not explanations:
                    comparison.equal("sole_donor_support_explanation", f"{unit_id}",
                                     "at least one expected repeat with rho=1 causing H undefined",
                                     "no sole-donor explanation")
                mstar_exit_report.append({"unit_id": unit_id, "sole_donor_queries": explanations})

    # Verify scenario action slots and completeness without collapsing strata or scenarios.
    comparison.equal("fixed_slots", "stratum_summaries.length", 8,
                     len(result.get("stratum_summaries", [])))
    requested_fold_n = sum(str(unit["animal"]) in requested_set for unit in units.values())
    expected_action_total = 17 * 76
    comparison.equal("scenario_slots", "all_scenario_fold_statuses", expected_action_total,
                     sum(source_scenario_audit_counts[action] for action in (
                         "deleted", "already_target_held_out", "not_eligible", "not_requested_smoke")))

    # Local JSON Pointer resolution is checked; no standard jsonschema package is installed or claimed.
    schema_refs = validate_local_schema_pointers(schema)
    counts = {
        "source_scenarios": len(scenarios_ids), "source_folds": len(units),
        "requested_target_animals": len(requested_animals), "requested_target_folds": requested_fold_n,
        "scenario_fold_slots": len(scenarios_ids) * len(units),
        "source_inventory_query_pairs": len(units) * 9,
        "scenario_query_pair_slots": len(scenarios_ids) * requested_fold_n * 9,
        "record_slots_per_scenario": 80, "unit_slots_per_scenario": 76,
        "strata_per_scenario": 8, "M0_units_total_full": frozen["m0_total"],
        "M0_units_total_requested": sum(map(len, expected_m0_by_stratum.values())),
        "Mstar_units_total_requested": sum(map(len, mstar_by_stratum.values())),
        "source_concentration_folds": len(concentration_report),
        "source_concentration_query_pairs": sum(len(row["query_pairs"]) for row in concentration_report),
        "mstar_excluded_units_with_sole_donor_explanation": sum(bool(row["sole_donor_queries"]) for row in mstar_exit_report),
        "mstar_excluded_units": len(mstar_exit_report),
    }
    result_receipt = {
        "schema": "toyoshima_source_sensitivity_independent_audit_v1",
        "status": "PASSED_TECHNICAL_AUDIT" if not comparison.differences else "FAILED_TECHNICAL_AUDIT",
        "phase": phase, "explicit_go": True,
        "producer_result_path": str(result_path.relative_to(ROOT)),
        "producer_result_sha256": result_sha,
        "producer_input_receipt_path": str(INPUT_RECEIPT_PATH.relative_to(ROOT)),
        "producer_input_receipt_sha256": receipt_sha,
        "producer_bundle_pins_path": str(BUNDLE_PINS_PATH.relative_to(ROOT)),
        "producer_bundle_pins_sha256": sha256_file(BUNDLE_PINS_PATH),
        "audit_code_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "audit_code_sha256": sha256_file(__file__),
        "frozen_input_hashes": frozen["hash_check"]["checked"],
        "corrects_prior_smoke_receipt": {
            "path": "experiments/toyoshima_source_sensitivity/audit/smoke_independent_receipt.json",
            "sha256": "1f55afbf8474cbeb4c01b2e6de5cf533eab52a708ec720f76f3a9820d057e135",
        },
        "correction_reason": (
            "rho_max_source_animal_ids are unordered tie sets: require each side to be a unique "
            "list of strings and require exact member-set equality. No scientific calculations changed."
        ),
        "baseline_revision_2_source_producer_sha256": sha256_file(
            ROOT / "experiments/toyoshima_conditional_history/revision_2/run_experiment.py"
        ),
        "shared_helper_dependency_sha256": protocol["shared_helper_dependency"]["sha256"],
        "schema_local_pointer_check": schema_refs,
        "standard_json_schema_validation": "NOT_CLAIMED",
        "counts": counts,
        "comparison_counts": dict(sorted(comparison.counts.items())),
        "scenario_action_counts_by_source_animal": scenario_action_counts_by_animal,
        "source_concentration_by_fold": concentration_report,
        "mstar_excluded_unit_support_explanations": mstar_exit_report,
        "stratum_sign_context": [
            {
                "stratum": key,
                "M0_delta_mean": _rational_json(
                    _expected_risk(baseline_unit_map, expected_m0_by_stratum[key])["delta"]["mean"]
                ),
                "Mstar_full_source_delta_mean": _rational_json(
                    _expected_risk(baseline_unit_map, mstar_by_stratum[key])["delta"]["mean"]
                ),
                "M0_Mstar_mask_changed": expected_m0_by_stratum[key] != mstar_by_stratum[key],
                "domain_composition_effect": (
                    _expected_risk(baseline_unit_map, expected_m0_by_stratum[key])["delta"]["mean"] is not None
                    and _expected_risk(baseline_unit_map, mstar_by_stratum[key])["delta"]["mean"] is not None
                    and Fraction(_expected_risk(baseline_unit_map, expected_m0_by_stratum[key])["delta"]["mean"]) < 0
                    and Fraction(_expected_risk(baseline_unit_map, mstar_by_stratum[key])["delta"]["mean"]) >= 0
                    and expected_m0_by_stratum[key] != mstar_by_stratum[key]
                ),
            }
            for key in sorted(expected_m0_by_stratum)
        ],
        "checks": "Every expected source J, probability vector, record score/status, unit loss/status, fixed M0/Mstar mask, endpoint, rho/rho_max, pair mass, source action, risk summary, TV, hash and slot was compared; see comparison_counts and differences.",
        "differences": comparison.differences,
    }
    with audit_path.open("x", encoding="utf-8") as handle:
        json.dump(result_receipt, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return {
        "status": result_receipt["status"], "phase": phase,
        "audit_receipt_path": str(audit_path.relative_to(ROOT)),
        "producer_result_sha256": result_sha, "input_receipt_sha256": receipt_sha,
        "counts": counts, "difference_n": len(comparison.differences),
    }


def _toy_row(record_id, animal, states, weight):
    return {
        "record_id": str(record_id), "animal": str(animal),
        "states": list(states), "weight": {"exact": str(Fraction(weight)), "value": float(Fraction(weight))},
    }


def run_synthetic_consumer_contract():
    """Exercise final producer APIs only on toys; no frozen real outcomes are read."""
    producer = load_producer_fully_qualified()
    protocol = producer.load_protocol()
    helpers = producer.load_helpers(protocol)
    # Variable repeat counts force an LCM rebuild distinct from movie deletion.
    source_rows = [
        _toy_row("101", "1", (-1, -1, -1), Fraction(1, 6)),
        _toy_row("102", "1", (1, 1, 1), Fraction(1, 6)),
        _toy_row("103", "2", (-1, -1, 0), Fraction(1, 3)),
        _toy_row("104", "3", (1, 1, 0), Fraction(1, 3)),
    ]
    donors = {
        "1": [{"record_id": "101", "states": {"S0": -1, "S1": -1, "S2": -1}},
              {"record_id": "102", "states": {"S0": 1, "S1": 1, "S2": 1}}],
        "2": [{"record_id": "103", "states": {"S0": -1, "S1": -1, "S2": 0}}],
        "3": [{"record_id": "104", "states": {"S0": 1, "S1": 1, "S2": 0}}],
    }
    independent_original = core.rebuild_joint_from_animal_repeats(donors)
    producer_original = {triple: independent_original["joint"][triple]
                         for triple in independent_original["joint"]}
    deleted_donors = {animal: records for animal, records in donors.items() if animal != "1"}
    independent_deleted = core.rebuild_joint_from_animal_repeats(deleted_donors)
    independent_deleted_conditionals = core.derive_conditionals(independent_deleted["joint"])
    producer_deleted, removed_rows, removed_mass = producer.delete_source_animal(
        producer_original, source_rows, "1", 3
    )
    if producer_deleted != independent_deleted["joint"] or removed_mass != Fraction(1, 3):
        raise AssertionError("producer deletion API differs from independent whole-animal LCM result")
    if {row["record_id"] for row in removed_rows} != {"101", "102"}:
        raise AssertionError("producer deletion did not remove every repeat of the source animal")
    reversed_deleted, _, _ = producer.delete_source_animal(
        producer_original, list(reversed(source_rows)), "1", 3
    )
    if reversed_deleted != producer_deleted:
        raise AssertionError("producer deletion depends on source contribution order")

    toy_fold = {
        "fold_id": "T:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL",
        "status": "computed", "n_eligible_source_animals": 3,
        "eligible_source_animals": ["1", "2", "3"],
        "source_contributions": source_rows,
    }
    original_conditionals_shared = helpers.derive_conditionals(producer_original)
    toy_unit = {"unit_id": "T:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL"}
    scenario_row, _ = producer.source_scenario_row(
        helpers, toy_unit, toy_fold, producer_original, original_conditionals_shared, "1", True
    )
    scenario_pairs = {(row["S0"], row["S1"]): row for row in scenario_row["pair_source_dependence"]}
    independent_pairs = {
        pair: core.pair_donor_contributions(donors, independent_original["record_weights"],
                                            pair, independent_original["joint"])
        for pair in ((s0, s1) for s0 in core.CLASSES for s1 in core.CLASSES)
    }
    for pair, expected_pair in independent_pairs.items():
        observed = scenario_pairs[pair]
        expected_mass = expected_pair["donor_contributions"].get("1", Fraction())
        expected_rho = (
            expected_mass / expected_pair["pair_mass"] if expected_pair["pair_mass"] else None
        )
        observed_max = _rational(observed["rho_max_iq"])
        if observed_max != expected_pair["max_rho"]:
            raise AssertionError(f"per-query rho_max mismatch for {pair}")
        if observed["rho_max_source_animal_ids"] != expected_pair["max_animal_ids"]:
            raise AssertionError(f"per-query rho tie IDs mismatch for {pair}")
        if _rational(observed["scenario_rho_ijq"]) != expected_rho:
            raise AssertionError(f"scenario-specific rho mismatch for {pair}")
        if _rational(observed["original_pair_mass"]) != expected_pair["pair_mass"]:
            raise AssertionError(f"original pair mass mismatch for {pair}")
        if _rational(observed["removed_pair_mass"]) != expected_mass:
            raise AssertionError(f"removed pair mass mismatch for {pair}")
        if _rational(observed["post_delete_pair_mass"]) != independent_deleted_conditionals["pair_mass"][pair]:
            raise AssertionError(f"post-delete pair mass mismatch for {pair}")
    if "rho_max" in scenario_row:
        raise AssertionError("producer emits a misleading cross-query rho_max alias")
    # Deleting an eligible donor is active even when every donor has the same distribution.
    stable_rows = [
        _toy_row(str(910 + index), str(1 + index), (-1, 0, 1), Fraction(1, 3))
        for index in range(3)
    ]
    stable_donors = {
        row["animal"]: [{"record_id": row["record_id"],
                         "states": dict(zip(("S0", "S1", "S2"), row["states"]))}]
        for row in stable_rows
    }
    stable_original = core.rebuild_joint_from_animal_repeats(stable_donors)
    stable_survivors = {
        animal: records for animal, records in stable_donors.items() if animal != "1"
    }
    stable_expected_after = core.rebuild_joint_from_animal_repeats(stable_survivors)
    stable_fold = {
        "fold_id": "STABLE:AN0:ASEL", "animal": "T", "anesthesia": 0,
        "neuron": "ASEL", "status": "computed", "n_eligible_source_animals": 3,
        "eligible_source_animals": ["1", "2", "3"], "source_contributions": stable_rows,
    }
    stable_unit = {
        "unit_id": "STABLE:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL"
    }
    stable_conditionals = helpers.derive_conditionals(stable_original["joint"])
    stable_applied = producer.apply_scenario_source(
        helpers, stable_fold, stable_original["joint"], stable_conditionals, "1", True
    )
    stable_row, _ = producer.source_scenario_row(
        helpers, stable_unit, stable_fold, stable_original["joint"], stable_conditionals, "1", True
    )
    if stable_applied["action"] != "deleted" or stable_row["source_action"] != "deleted":
        raise AssertionError("eligible unchanged-distribution deletion was mislabeled as a no-op")
    if stable_applied["joint"] != stable_original["joint"] or stable_applied["joint"] != stable_expected_after["joint"]:
        raise AssertionError("identical-donor deletion unexpectedly changed J")
    if stable_applied["removed_mass"] != Fraction(1, 3):
        raise AssertionError("eligible unchanged-distribution deletion lost its positive donor mass")


    # A one-donor fold must become an empty J with undefined prior, never a zero vector.
    singleton_states = (-1, 0, 1)
    singleton_row = _toy_row("901", "9", singleton_states, Fraction(1))
    singleton_donors = {
        "9": [{"record_id": "901", "states": dict(zip(("S0", "S1", "S2"), singleton_states))}]
    }
    singleton_joint = core.rebuild_joint_from_animal_repeats(singleton_donors)["joint"]
    singleton_conditionals = helpers.derive_conditionals(singleton_joint)
    singleton_fold = {
        "fold_id": "D1:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL",
        "status": "computed", "n_eligible_source_animals": 1,
        "eligible_source_animals": ["9"], "source_contributions": [singleton_row],
    }
    singleton_unit = {
        "unit_id": "D1:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL"
    }
    empty_joint, singleton_removed, singleton_removed_mass = producer.delete_source_animal(
        singleton_joint, [singleton_row], "9", 1
    )
    d1_row, d1_conditionals = producer.source_scenario_row(
        helpers, singleton_unit, singleton_fold, singleton_joint, singleton_conditionals, "9", True
    )
    if empty_joint or singleton_removed_mass != 1 or [row["record_id"] for row in singleton_removed] != ["901"]:
        raise AssertionError("producer D=1 deletion did not yield an empty source and full removal")
    if d1_row["source_status_after"] != "no_source" or d1_row["source_joint_mass_after"]["exact"] != "0":
        raise AssertionError("producer D=1 deletion did not report an empty no_source J")
    if d1_row["source_prior_probabilities"] is not None or d1_conditionals["prior"] is not None:
        raise AssertionError("producer D=1 deletion replaced undefined prior with a vector")

    # End-to-end two-fold toy: one deletion removes a sole-donor H query, the other stays supported.
    fold_rows = {
        "T0:AN0:ASEL": [
            _toy_row("201", "A", (-1, 0, 1), Fraction(1, 2)),
            _toy_row("202", "B", (1, 0, -1), Fraction(1, 2)),
        ],
        "T1:AN0:ASEL": [
            _toy_row("203", "A", (1, 1, -1), Fraction(1, 2)),
            _toy_row("204", "B", (-1, 0, 1), Fraction(1, 2)),
        ],
    }
    target_triples = [
        {"triple_id": "300:ASEL", "record_id": "300", "animal": "T0", "anesthesia": 0,
         "neuron": "ASEL", "status": "supported", "reasons": [],
         "states": {"S0": -1, "S1": 0, "S2": 1}},
        {"triple_id": "301:ASEL", "record_id": "301", "animal": "T1", "anesthesia": 0,
         "neuron": "ASEL", "status": "supported", "reasons": [],
         "states": {"S0": -1, "S1": 0, "S2": 1}},
    ]
    toy_units = [
        {"unit_id": "T0:AN0:ASEL", "animal": "T0", "anesthesia": 0, "neuron": "ASEL",
         "expected_record_ids": ["300"]},
        {"unit_id": "T1:AN0:ASEL", "animal": "T1", "anesthesia": 0, "neuron": "ASEL",
         "expected_record_ids": ["301"]},
    ]
    # Preserve the producer's fixed 80-record/76-unit API shape on synthetic-only rows.
    for index in range(74):
        target_animal = f"X{index:02d}"
        unit_id = f"{target_animal}:AN0:ASEL"
        source_base = 10000 + 2 * index
        fold_rows[unit_id] = [
            _toy_row(str(source_base), "A", (0, 0, -1), Fraction(1, 2)),
            _toy_row(str(source_base + 1), "B", (1, 1, 0), Fraction(1, 2)),
        ]
        record_ids = []
        repeat_n = 2 if index >= 70 else 1
        for repeat_index in range(repeat_n):
            record_id = str(400 + index * 2 + repeat_index)
            record_ids.append(record_id)
            target_triples.append({
                "triple_id": f"{record_id}:ASEL", "record_id": record_id,
                "animal": target_animal, "anesthesia": 0, "neuron": "ASEL",
                "status": "supported", "reasons": [],
                "states": {"S0": 0, "S1": 0, "S2": -1},
            })
        toy_units.append({
            "unit_id": unit_id, "animal": target_animal, "anesthesia": 0,
            "neuron": "ASEL", "expected_record_ids": record_ids,
        })
    if len(toy_units) != 76 or len(target_triples) != 80:
        raise AssertionError("synthetic fixture does not preserve the fixed producer row slots")

    toy_unit_by_id = {row["unit_id"]: row for row in toy_units}
    fold_by_id = {}
    core_originals = {}
    shared_originals = {}
    for unit in toy_units:
        rows = fold_rows[unit["unit_id"]]
        fold = {
            "fold_id": unit["unit_id"], "animal": unit["animal"], "anesthesia": 0,
            "neuron": "ASEL", "status": "computed", "n_eligible_source_animals": 2,
            "eligible_source_animals": ["A", "B"],
            "source_contributions": rows,
        }
        # Core donor keys are numeric strings for deterministic order in the real protocol.
        donor_map = {
            animal: [{"record_id": row["record_id"],
                      "states": {"S0": row["states"][0], "S1": row["states"][1], "S2": row["states"][2]}}
                     for row in rows if row["animal"] == animal]
            for animal in ("A", "B")
        }
        # The producer's tie ordering expects numeric animal IDs; map this toy donor key to 1/2.
        producer_rows = [
            {**row, "animal": "1" if row["animal"] == "A" else "2"}
            for row in rows
        ]
        producer_donors = {
            animal: [record for record in donor_map[letter]]
            for animal, letter in (("1", "A"), ("2", "B"))
        }
        rebuilt = core.rebuild_joint_from_animal_repeats(producer_donors)
        joint = rebuilt["joint"]
        fold["eligible_source_animals"] = ["1", "2"]
        fold["source_contributions"] = producer_rows
        fold["n_eligible_source_animals"] = 2
        fold_by_id[unit["unit_id"]] = fold
        core_originals[unit["unit_id"]] = (producer_donors, rebuilt, core.derive_conditionals(joint))
        shared_originals[unit["unit_id"]] = helpers.derive_conditionals(joint)
    triple_map = {(row["record_id"], row["neuron"]): row for row in target_triples}
    cached = {"triple_rows": target_triples}
    baseline_records, baseline_units = producer.build_record_and_unit_rows(
        helpers, cached, toy_units, triple_map, fold_by_id, shared_originals, ["T0", "T1"]
    )
    _, baseline_units_ref = producer.add_full_source_reference_fields(
        baseline_records, baseline_units
    )
    baseline_unit_map = {row["unit_id"]: row for row in baseline_units_ref}

    active_source_rows = {}
    scenario_conditionals = {}
    for unit in toy_units:
        unit_id = unit["unit_id"]
        fold = fold_by_id[unit_id]
        orig_joint = core_originals[unit_id][1]["joint"]
        source_row, conditionals = producer.source_scenario_row(
            helpers, unit, fold, orig_joint, shared_originals[unit_id], "1", True
        )
        active_source_rows[unit_id] = source_row
        scenario_conditionals[unit_id] = conditionals
    active_records, active_units = producer.build_record_and_unit_rows(
        helpers, cached, toy_units, triple_map, fold_by_id, scenario_conditionals, ["T0", "T1"]
    )
    active_records = producer.add_scenario_record_diagnostics(
        helpers, active_records, baseline_records, active_source_rows
    )
    active_units = producer.add_unit_tv(helpers, active_units, active_records)
    active_unit_map = {row["unit_id"]: row for row in active_units}
    m0 = ["T0:AN0:ASEL", "T1:AN0:ASEL"]
    mstar = producer.fixed_common_domain(m0, baseline_unit_map, [active_unit_map])
    if mstar != ["T1:AN0:ASEL"]:
        raise AssertionError(f"producer Mstar support mismatch: {mstar}")
    baseline_mstar_risk = producer.risk_summary(helpers, mstar, baseline_unit_map)
    active_mstar_risk = producer.risk_summary(helpers, mstar, active_unit_map)
    independent_baseline_units = {}
    independent_active_units = {}
    for unit_id in m0:
        unit = toy_unit_by_id[unit_id]
        donor_map, rebuilt, cond = core_originals[unit_id]
        target_record_rows = {
            record_id: {"states": triple_map[(record_id, unit["neuron"])]["states"]}
            for record_id in unit["expected_record_ids"]
        }
        baseline_unit_loss = core.unit_losses(
            target_record_rows, unit["expected_record_ids"], cond
        )
        deleted_donors = {animal: records for animal, records in donor_map.items() if animal != "1"}
        deleted_rebuild = core.rebuild_joint_from_animal_repeats(deleted_donors)
        deleted_cond = core.derive_conditionals(deleted_rebuild["joint"])
        scenario_unit_loss = core.unit_losses(
            target_record_rows, unit["expected_record_ids"], deleted_cond
        )
        independent_baseline_units[unit_id] = baseline_unit_loss
        independent_active_units[unit_id] = scenario_unit_loss
        for model, core_model in (("history", "history"), ("current", "current"), ("future_prior", "prior")):
            actual_mean = _rational(baseline_unit_map[unit_id][model]["score_mean"])
            if actual_mean != baseline_unit_loss[core_model]:
                raise AssertionError(f"producer baseline unit risk differs from independent core: {unit_id}/{model}")
    independent_mstar = set(mstar)
    independent_base_risk = core.same_mask_risk_summary(independent_baseline_units, independent_mstar)
    independent_after_risk = core.same_mask_risk_summary(independent_active_units, independent_mstar)
    if Fraction(baseline_mstar_risk["delta"]["mean"]["exact"]) != independent_base_risk["delta"]["mean"]:
        raise AssertionError("producer Mstar baseline risk differs from independent same-mask summary")
    if Fraction(active_mstar_risk["delta"]["mean"]["exact"]) != independent_after_risk["delta"]["mean"]:
        raise AssertionError("producer Mstar scenario risk differs from independent same-mask summary")
    independent_m0 = core.same_mask_risk_summary(independent_baseline_units, set(m0))
    if independent_m0["delta"]["mean"] >= 0 or independent_base_risk["delta"]["mean"] < 0:
        raise AssertionError("synthetic domain-composition fixture no longer spans negative M0 to nonnegative Mstar")

    # No-op on T0 preserves raw nonzero Delta; model TV is a separate exact zero contrast.
    noop_source_rows = {}
    noop_conditionals = {}
    for unit in toy_units:
        unit_id = unit["unit_id"]
        source_row, conditionals = producer.source_scenario_row(
            helpers, unit, fold_by_id[unit_id], core_originals[unit_id][1]["joint"],
            shared_originals[unit_id], "T0", True
        )
        noop_source_rows[unit_id] = source_row
        noop_conditionals[unit_id] = conditionals
    noop_records, noop_units = producer.build_record_and_unit_rows(
        helpers, cached, toy_units, triple_map, fold_by_id, noop_conditionals, ["T0", "T1"]
    )
    noop_records = producer.add_scenario_record_diagnostics(
        helpers, noop_records, baseline_records, noop_source_rows
    )
    noop_units = producer.add_unit_tv(helpers, noop_units, noop_records)
    noop_unit_map = {row["unit_id"]: row for row in noop_units}
    raw_delta_before = Fraction(baseline_unit_map["T0:AN0:ASEL"]["primary"]["delta_brier_mean"]["exact"])
    raw_delta_after = Fraction(noop_unit_map["T0:AN0:ASEL"]["primary"]["delta_brier_mean"]["exact"])
    if raw_delta_before == 0 or raw_delta_after != raw_delta_before:
        raise AssertionError("producer no-op did not preserve the raw nonzero H-C Delta")
    for model in MODELS:
        tv = noop_unit_map["T0:AN0:ASEL"]["source_scenario_vs_full_source_tv"][model]
        if tv["status"] != "defined" or Fraction(tv["tv_mean"]["exact"]) != 0:
            raise AssertionError(f"producer no-op should have defined zero source-change TV for {model}")

    return {
        "status": "PASSED_SYNTHETIC_CONSUMER_CONTRACT",
        "producer_module_name": producer.__name__,
        "producer_module_path": str(Path(producer.__file__).resolve().relative_to(ROOT)),
        "producer_sha256": sha256_file(PRODUCER_PATH),
        "expected_math_source": "toyoshima_source_sensitivity_audit_core.rebuild_joint_from_animal_repeats (integer LCM after whole-animal filtering)",
        "checks": {
            "fixed_record_slots": len(target_triples),
            "fixed_unit_slots": len(toy_units),
            "whole_animal_deleted_record_ids": [row["record_id"] for row in removed_rows],
            "removed_mass": str(removed_mass),
            "producer_deletion_source_order_independent": True,
            "per_query_rho_max_checked": 9,
            "per_query_tie_ids_checked": 9,
            "per_query_scenario_rho_checked": 9,
            "per_query_original_removed_post_delete_masses_checked": 27,
            "misleading_cross_query_rho_max_absent": True,
            "eligible_unchanged_J_source_action": stable_row["source_action"],
            "eligible_unchanged_J_deleted_mass": str(stable_applied["removed_mass"]),
            "M0_units": m0, "Mstar_units": mstar,
            "M0_baseline_delta_mean": str(independent_m0["delta"]["mean"]),
            "Mstar_baseline_delta_mean": str(independent_base_risk["delta"]["mean"]),
            "Mstar_scenario_delta_mean": str(independent_after_risk["delta"]["mean"]),
            "Mstar_same_mask_baseline_scenario": True,
            "D1_empty_source_no_source_status": d1_row["source_status_after"],
            "D1_prior_is_null": d1_row["source_prior_probabilities"] is None,
            "no_op_action_T0_fold": noop_source_rows["T0:AN0:ASEL"]["source_action"],
            "no_op_raw_delta_before_after": [str(raw_delta_before), str(raw_delta_after)],
            "no_op_source_change_tv": {
                model: str(Fraction(noop_unit_map["T0:AN0:ASEL"]["source_scenario_vs_full_source_tv"][model]["tv_mean"]["exact"]))
                for model in MODELS
            },
        },
        "scope": "Synthetic-only pure API probe; no cached real source folds or target outcomes read.",
    }


def write_toy_log(path=TOY_LOG_PATH):
    if Path(path).exists():
        raise FileExistsError(f"refusing to overwrite synthetic consumer log {path}")
    result = run_synthetic_consumer_contract()
    result["audit_code_path"] = str(Path(__file__).resolve().relative_to(ROOT))
    result["audit_code_sha256"] = sha256_file(__file__)
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independent source-animal sensitivity consumer audit")
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--toy-contract", action="store_true",
                        help="run synthetic-only producer API proof; no real inputs are opened")
    args = parser.parse_args(argv)
    if args.toy_contract:
        if args.phase is not None or args.go:
            parser.error("--toy-contract cannot be combined with a real phase or --go")
        result = write_toy_log()
    else:
        if args.phase is None:
            parser.error("choose --phase smoke/full --go or --toy-contract")
        result = run_full_independent_audit(args.phase, args.go)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["status"] in ("PASSED_SYNTHETIC_CONSUMER_CONTRACT", "PASSED_TECHNICAL_AUDIT") else 1


if __name__ == "__main__":
    raise SystemExit(main())

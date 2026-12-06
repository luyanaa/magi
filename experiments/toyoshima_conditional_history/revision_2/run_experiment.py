#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import itertools
import json
import math
import platform
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = "experiments/toyoshima_conditional_history/revision_2/protocol.json"
SCHEMA_PATH = "experiments/toyoshima_conditional_history/revision_2/result_schema.json"
CARD_PATH = "experiments/toyoshima_conditional_history/revision_2/CARD.zh-CN.md"
CODE_PATH = "experiments/toyoshima_conditional_history/revision_2/run_experiment.py"
TEST_PATH = "experiments/toyoshima_conditional_history/revision_2/test_conditional_history_revision_2.py"
RECEIPT_PATH = "experiments/toyoshima_conditional_history/revision_2/input_receipt.json"
CLASSES = (-1, 0, 1)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
SMOKE_ANIMALS = ("1", "15", "17", "23")
INPUT_NAMES = (
    "cached_consistency_results", "cached_consistency_schema",
    "cached_consistency_input_receipt", "cached_independent_full_audit",
    "cached_independent_full_receipt",
)
CODE_BUNDLE = {
    "run_experiment.py": CODE_PATH,
    "result_schema.json": SCHEMA_PATH,
    "CARD.zh-CN.md": CARD_PATH,
    "test_conditional_history_revision_2.py": TEST_PATH,
}
OUTPUT_PATHS = {
    "smoke": "experiments/toyoshima_conditional_history/revision_2/smoke_results.json",
    "full": "experiments/toyoshima_conditional_history/revision_2/results.json",
}


def read_json(path):
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rational(value):
    if value is None:
        return None
    value = Fraction(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite numeric cross-check")
    return {"exact": str(value), "value": number}


def class_map(values):
    if values is None:
        return None
    return {str(state): rational(values[state]) for state in CLASSES}


def probability_sum(probabilities):
    if probabilities is None:
        return None
    if set(probabilities) != set(CLASSES):
        raise ValueError("conditional probability vector must retain all three classes")
    if any(probability < 0 for probability in probabilities.values()):
        raise ValueError("conditional probability is negative")
    if sum(probabilities.values(), Fraction()) != 1:
        raise ValueError("conditional probability vector does not sum exactly to one")
    return probabilities


def brier(probabilities, target_state):
    probability_sum(probabilities)
    if target_state not in CLASSES:
        raise ValueError("target state is outside frozen classes")
    return sum(
        (probabilities[state] - int(state == target_state)) ** 2
        for state in CLASSES
    )


def total_variation(left, right):
    probability_sum(left)
    probability_sum(right)
    return sum((abs(left[state] - right[state]) for state in CLASSES), Fraction()) / 2


def joint_from_cached_fold(source_fold):
    """Read the already-computed J cells only; never reconstruct old kernels."""
    if source_fold["status"] == "no_source_donors":
        if source_fold.get("source_joint_cells") or source_fold.get("source_contributions"):
            raise ValueError("empty-source fold unexpectedly contains joint mass/contributions")
        return {}
    if source_fold["status"] != "computed":
        raise ValueError("requested cached source fold is not computed")
    joint = {}
    for cell in source_fold["source_joint_cells"]:
        key = (cell["S0"], cell["S1"], cell["S2"])
        if any(state not in CLASSES for state in key) or key in joint:
            raise ValueError("invalid or duplicate cached source-joint cell")
        joint[key] = Fraction(cell["mass"]["exact"])
    expected = set(itertools.product(CLASSES, repeat=3))
    if set(joint) != expected or any(mass < 0 for mass in joint.values()):
        raise ValueError("cached source joint must contain all 27 nonnegative cells")
    if sum(joint.values(), Fraction()) != 1:
        raise ValueError("cached source joint mass does not sum exactly to one")
    return joint


def derive_conditionals(joint):
    """Return history, current, and prior conditionals from a cached exact J."""
    mass = sum(joint.values(), Fraction())
    if mass == 0:
        if joint:
            raise ValueError("nonempty source joint has zero mass")
        return {
            "source_status": "no_source",
            "joint_mass": Fraction(),
            "history": {},
            "history_status": {},
            "pair_mass": {(a, b): Fraction() for a, b in itertools.product(CLASSES, repeat=2)},
            "current": {},
            "current_status": {},
            "prior": None,
        }
    if mass != 1:
        raise ValueError("cached source joint must be a normalized probability mass")

    pair_mass = {}
    history = {}
    history_status = {}
    current = {}
    current_status = {}
    for a, b in itertools.product(CLASSES, repeat=2):
        denominator = sum((joint[(a, b, c)] for c in CLASSES), Fraction())
        pair_mass[(a, b)] = denominator
        if denominator:
            history[(a, b)] = {
                c: joint[(a, b, c)] / denominator for c in CLASSES
            }
            history_status[(a, b)] = "defined"
        else:
            history[(a, b)] = None
            history_status[(a, b)] = "undefined_source_pair"

    for b in CLASSES:
        denominator = sum(
            (joint[(a, b, c)] for a in CLASSES for c in CLASSES), Fraction()
        )
        if denominator:
            current[b] = {
                c: sum((joint[(a, b, c)] for a in CLASSES), Fraction()) / denominator
                for c in CLASSES
            }
            current_status[b] = "defined"
        else:
            current[b] = None
            current_status[b] = "undefined_source_current"

    for a, b in itertools.product(CLASSES, repeat=2):
        if pair_mass[(a, b)] and current[b] is None:
            raise ValueError("positive history-pair mass does not imply a current row")

    prior = {
        c: sum((joint[(a, b, c)] for a in CLASSES for b in CLASSES), Fraction())
        for c in CLASSES
    }
    probability_sum(prior)
    return {
        "source_status": "computed",
        "joint_mass": mass,
        "history": history,
        "history_status": history_status,
        "pair_mass": pair_mass,
        "current": current,
        "current_status": current_status,
        "prior": prior,
    }


def matching_source_records(source_fold, s0, s1, expected_pair_mass):
    matches = []
    seen_record_ids = set()
    for contribution in source_fold.get("source_contributions", []):
        states = contribution["states"]
        if len(states) != 3 or any(state not in CLASSES for state in states):
            raise ValueError("cached source contribution has invalid triple states")
        if states[0] != s0 or states[1] != s1:
            continue
        record_id = contribution["record_id"]
        if record_id in seen_record_ids:
            raise ValueError("duplicate source record contribution in one fold")
        seen_record_ids.add(record_id)
        matches.append({
            "record_id": record_id,
            "animal": contribution["animal"],
            "contribution_mass": Fraction(contribution["weight"]["exact"]),
        })
    matches.sort(key=lambda row: int(row["record_id"]))
    matched_mass = sum((row["contribution_mass"] for row in matches), Fraction())
    if matched_mass != expected_pair_mass:
        raise ValueError("cached pair mass differs from exact source-contribution mass")
    return matches


def pair_coverage_rows(source_fold, conditionals):
    rows = []
    for s0, s1 in itertools.product(CLASSES, repeat=2):
        pair_mass = conditionals["pair_mass"][(s0, s1)]
        matches = matching_source_records(source_fold, s0, s1, pair_mass)
        animals = sorted({row["animal"] for row in matches}, key=int)
        history = conditionals["history"].get((s0, s1))
        current = conditionals["current"].get(s1)
        if conditionals["source_status"] == "no_source":
            history_status = "undefined_source_prior"
            current_status = "undefined_source_prior"
            tv_status = "undefined_source_prior"
            tv_value = None
        else:
            history_status = conditionals["history_status"][(s0, s1)]
            current_status = conditionals["current_status"][s1]
            if history is not None and current is not None:
                tv_status = "defined"
                tv_value = total_variation(history, current)
            elif history is None:
                tv_status = "undefined_source_pair"
                tv_value = None
            else:
                tv_status = "undefined_source_current"
                tv_value = None
        rows.append({
            "S0": s0,
            "S1": s1,
            "pair_mass": rational(pair_mass),
            "history_status": history_status,
            "probabilities": class_map(history),
            "current_status": current_status,
            "current_probabilities": class_map(current),
            "source_matching_record_count": len(matches),
            "source_matching_animal_count": len(animals),
            "source_matching_record_ids": [row["record_id"] for row in matches],
            "source_matching_animal_ids": animals,
            "source_matching_records": [
                {**row, "contribution_mass": rational(row["contribution_mass"])}
                for row in matches
            ],
            "source_matching_record_mass": rational(
                sum((row["contribution_mass"] for row in matches), Fraction())
            ),
            "tv_status": tv_status,
            "tv": rational(tv_value),
        })
    return rows


def make_forecast(status, probabilities, target_s2):
    if status == "not_requested_smoke":
        return {
            "status": status, "score_status": status, "probabilities": None,
            "target_s2": None, "brier": None,
        }
    if status not in {
        "defined", "undefined_source_pair", "undefined_source_current",
        "undefined_source_prior", "unsupported_target_query",
    }:
        raise ValueError(f"unexpected forecast status: {status}")
    if status != "defined" and probabilities is not None:
        raise ValueError("undefined forecast cannot carry fallback probabilities")
    if status == "defined":
        probability_sum(probabilities)
    if status == "unsupported_target_query":
        score_status = "unsupported_target_query"
        score = None
        recorded_target = None
    elif status != "defined":
        score_status = "forecast_undefined"
        score = None
        recorded_target = target_s2
    elif target_s2 is None:
        score_status = "target_s2_unsupported"
        score = None
        recorded_target = None
    else:
        score_status = "scored"
        score = brier(probabilities, target_s2)
        recorded_target = target_s2
    return {
        "status": status,
        "score_status": score_status,
        "probabilities": class_map(probabilities),
        "target_s2": recorded_target,
        "brier": rational(score),
    }


def make_target_query(states, conditionals):
    s0, s1 = states["S0"], states["S1"]
    if s1 is None:
        current_status = "unsupported_target_query"
        current = None
    elif conditionals["source_status"] == "no_source":
        current_status = "undefined_source_prior"
        current = None
    else:
        current_status = conditionals["current_status"][s1]
        current = conditionals["current"][s1]

    if s0 is None or s1 is None:
        history_status = "unsupported_target_query"
        history = None
        pair_mass = None
        tv_status = "unsupported_target_query"
        tv_value = None
    else:
        if conditionals["source_status"] == "no_source":
            history_status = "undefined_source_prior"
            history = None
            tv_status = "undefined_source_prior"
            tv_value = None
        else:
            history = conditionals["history"][(s0, s1)]
            history_status = conditionals["history_status"][(s0, s1)]
            if history is not None and current is not None:
                tv_status = "defined"
                tv_value = total_variation(history, current)
            elif history is None:
                tv_status = "undefined_source_pair"
                tv_value = None
            elif current_status == "undefined_source_current":
                tv_status = "undefined_source_current"
                tv_value = None
            else:
                raise ValueError("defined history/current mismatch has no TV status")
        pair_mass = conditionals["pair_mass"][(s0, s1)]
    return {
        "S0": s0,
        "S1": s1,
        "pair_mass": rational(pair_mass),
        "history_status": history_status,
        "current_status": current_status,
        "history_probabilities": class_map(history),
        "current_probabilities": class_map(current),
        "tv_status": tv_status,
        "tv": rational(tv_value),
    }


def make_record_row(triple, requested, conditionals):
    states = triple["states"]
    if not requested:
        forecasts = {
            name: make_forecast("not_requested_smoke", None, None)
            for name in ("history", "current", "future_prior")
        }
        query = None
    else:
        query = make_target_query(states, conditionals)
        forecasts = {
            "history": make_forecast(
                query["history_status"],
                None if query["history_probabilities"] is None else {
                    state: Fraction(query["history_probabilities"][str(state)]["exact"])
                    for state in CLASSES
                },
                states["S2"],
            ),
            "current": make_forecast(
                query["current_status"],
                None if query["current_probabilities"] is None else {
                    state: Fraction(query["current_probabilities"][str(state)]["exact"])
                    for state in CLASSES
                },
                states["S2"],
            ),
            "future_prior": make_forecast(
                "undefined_source_prior" if conditionals["prior"] is None else "defined",
                conditionals["prior"], states["S2"],
            ),
        }
    return {
        "triple_id": triple["triple_id"],
        "record_id": triple["record_id"],
        "animal": triple["animal"],
        "anesthesia": triple["anesthesia"],
        "neuron": triple["neuron"],
        "requested": requested,
        "target_status": triple["status"],
        "reasons": list(triple["reasons"]),
        "states": dict(states),
        "query": query,
        "forecasts": forecasts,
    }


def mean(values):
    if not values:
        return None
    return sum(values, Fraction()) / len(values)


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def metric_summary(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values), "mean": rational(mean(values)),
        "median": rational(median(values)),
        "min": rational(min(values)), "max": rational(max(values)),
    }


def sign_counts(values):
    return {
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
        "positive": sum(value > 0 for value in values),
    }


def score_set(records, model):
    forecasts = [row["forecasts"][model] for row in records]
    if forecasts and all(item["score_status"] == "scored" for item in forecasts):
        return {"status": "defined", "score_mean": rational(mean([
            Fraction(item["brier"]["exact"]) for item in forecasts
        ]))}
    if not forecasts or any(item["score_status"] == "not_requested_smoke" for item in forecasts):
        return {"status": "not_requested_smoke", "score_mean": None}
    missing = any(
        item["score_status"] in ("target_s2_unsupported", "unsupported_target_query")
        for item in forecasts
    )
    if missing:
        status = "missing_expected_repeat"
    else:
        statuses = {item["status"] for item in forecasts}
        status = next((candidate for candidate in (
            "undefined_source_pair", "undefined_source_current", "undefined_source_prior"
        ) if candidate in statuses), "missing_expected_repeat")
    return {"status": status, "score_mean": None}


def anchor_unit(left, right):
    if left["status"] == "defined" and right["status"] == "defined":
        left_score = Fraction(left["score_mean"]["exact"])
        right_score = Fraction(right["score_mean"]["exact"])
        return {
            "status": "paired",
            "left_brier_mean": rational(left_score),
            "right_brier_mean": rational(right_score),
            "delta_brier_mean": rational(left_score - right_score),
        }
    if "missing_expected_repeat" in (left["status"], right["status"]):
        status = "missing_expected_repeat"
    else:
        status = next((candidate for candidate in (
            "undefined_source_pair", "undefined_source_current", "undefined_source_prior"
        ) if candidate in (left["status"], right["status"])), "missing_expected_repeat")
    return {
        "status": status, "left_brier_mean": None,
        "right_brier_mean": None, "delta_brier_mean": None,
    }


def summarize_unit(unit, record_rows_by_key, requested):
    expected = list(unit["expected_record_ids"])
    records = [record_rows_by_key[(record_id, unit["neuron"])] for record_id in expected]
    if not requested:
        empty = {"status": "not_requested_smoke", "score_mean": None}
        return {
            "unit_id": unit["unit_id"], "animal": unit["animal"],
            "anesthesia": unit["anesthesia"], "neuron": unit["neuron"],
            "requested": False, "expected_record_ids": expected,
            "n_expected_repeats": len(expected), "status": "not_requested_smoke",
            "current": empty, "history": empty, "future_prior": empty,
            "primary": {
                "status": "not_requested_smoke", "history_brier_mean": None,
                "current_brier_mean": None, "delta_brier_mean": None, "tv_mean": None,
                "missing_target_pair_repeat_count": 0, "missing_target_s2_repeat_count": 0,
                "undefined_source_pair_repeat_count": 0, "undefined_source_current_repeat_count": 0,
            },
            "current_vs_prior": {"status": "not_requested_smoke", "left_brier_mean": None, "right_brier_mean": None, "delta_brier_mean": None},
            "history_vs_prior": {"status": "not_requested_smoke", "left_brier_mean": None, "right_brier_mean": None, "delta_brier_mean": None},
        }

    scores = {name: score_set(records, name) for name in ("history", "current", "future_prior")}
    current_complete = scores["current"]["status"] == "defined"
    history_complete = scores["history"]["status"] == "defined"
    paired = current_complete and history_complete
    missing_pair = sum(row["states"]["S0"] is None or row["states"]["S1"] is None for row in records)
    missing_s2 = sum(row["states"]["S2"] is None for row in records)
    undefined_pair = sum(
        row["forecasts"]["history"]["status"] == "undefined_source_pair" for row in records
    )
    undefined_current = sum(
        row["forecasts"]["current"]["status"] == "undefined_source_current" for row in records
    )
    if paired:
        history_score = Fraction(scores["history"]["score_mean"]["exact"])
        current_score = Fraction(scores["current"]["score_mean"]["exact"])
        tv_values = [Fraction(row["query"]["tv"]["exact"]) for row in records]
        if len(tv_values) != len(expected):
            raise ValueError("primary paired unit lacks a record-level query TV")
        primary = {
            "status": "paired", "history_brier_mean": rational(history_score),
            "current_brier_mean": rational(current_score),
            "delta_brier_mean": rational(history_score - current_score),
            "tv_mean": rational(mean(tv_values)),
        }
    else:
        primary_status = next((candidate for candidate in (
            "missing_expected_repeat", "undefined_source_pair", "undefined_source_current",
            "undefined_source_prior"
        ) if candidate in (scores["history"]["status"], scores["current"]["status"])), "missing_expected_repeat")
        primary = {
            "status": primary_status, "history_brier_mean": None,
            "current_brier_mean": None, "delta_brier_mean": None, "tv_mean": None,
        }
    primary.update({
        "missing_target_pair_repeat_count": missing_pair,
        "missing_target_s2_repeat_count": missing_s2,
        "undefined_source_pair_repeat_count": undefined_pair,
        "undefined_source_current_repeat_count": undefined_current,
    })
    return {
        "unit_id": unit["unit_id"], "animal": unit["animal"],
        "anesthesia": unit["anesthesia"], "neuron": unit["neuron"],
        "requested": True, "expected_record_ids": expected,
        "n_expected_repeats": len(expected),
        "status": "supported" if all(row["target_status"] == "supported" for row in records) else "unsupported_expected_repeat",
        "current": scores["current"], "history": scores["history"], "future_prior": scores["future_prior"],
        "primary": primary,
        "current_vs_prior": anchor_unit(scores["current"], scores["future_prior"]),
        "history_vs_prior": anchor_unit(scores["history"], scores["future_prior"]),
    }


def endpoint_domain(domain_status, domain_units, all_units, record_rows_by_key):
    domain_ids = [unit["unit_id"] for unit in domain_units]
    domain_id_set = set(domain_ids)
    domain_record_ids = [record_id for unit in domain_units for record_id in unit["expected_record_ids"]]
    records = [record_rows_by_key[(record_id, unit["neuron"])]
               for unit in domain_units for record_id in unit["expected_record_ids"]]
    counts = {str(state): 0 for state in CLASSES}
    known = [row["states"]["S2"] for row in records if row["states"]["S2"] is not None]
    for state in known:
        counts[str(state)] += 1
    coverage_complete = len(known) == len(records) and bool(records)
    s2_constant = (len(set(known)) == 1) if known else None
    by_id = {unit["unit_id"]: unit for unit in all_units}
    prior_defined = [unit_id for unit_id in domain_ids if by_id[unit_id]["future_prior"]["status"] == "defined"]
    prior_undefined = [unit_id for unit_id in domain_ids if by_id[unit_id]["future_prior"]["status"] != "defined"]
    all_prior_zero = bool(domain_ids) and not prior_undefined and all(
        Fraction(by_id[unit_id]["future_prior"]["score_mean"]["exact"]) == 0
        for unit_id in prior_defined
    )
    if not domain_ids:
        classification = "unknown_empty_domain"
    elif not coverage_complete:
        classification = "unknown_incomplete_target"
        all_prior_zero = False
    elif prior_undefined:
        classification = "unknown_prior_loss_undefined"
        all_prior_zero = False
    elif all_prior_zero:
        classification = "observed_zero_prior_loss_ceiling"
    else:
        classification = "not_zero_prior_loss"
    return {
        "domain_status": domain_status,
        "domain_unit_ids": domain_ids,
        "domain_record_ids": domain_record_ids,
        "unknown_or_missing_unit_ids": [unit["unit_id"] for unit in all_units if unit["requested"] and unit["unit_id"] not in domain_id_set],
        "not_requested_unit_ids": [unit["unit_id"] for unit in all_units if not unit["requested"]],
        "s2_class_counts": counts,
        "s2_record_n": len(known),
        "s2_coverage_complete": coverage_complete,
        "s2_constant": s2_constant,
        "future_prior_defined_unit_ids": prior_defined,
        "future_prior_undefined_unit_ids": prior_undefined,
        "observed_zero_prior_loss_ceiling": all_prior_zero,
        "classification_status": classification,
    }


def summarize_stratum(anesthesia, neuron, all_units, record_rows_by_key, expected_unit_n):
    units = [unit for unit in all_units if unit["anesthesia"] == anesthesia and unit["neuron"] == neuron]
    requested = [unit for unit in units if unit["requested"]]
    current_units = [unit for unit in requested if unit["current"]["status"] == "defined"]
    history_units = [unit for unit in requested if unit["history"]["status"] == "defined"]
    prior_units = [unit for unit in requested if unit["future_prior"]["status"] == "defined"]
    paired_units = [unit for unit in requested if unit["primary"]["status"] == "paired"]
    current_prior_units = [unit for unit in requested if unit["current_vs_prior"]["status"] == "paired"]
    history_prior_units = [unit for unit in requested if unit["history_vs_prior"]["status"] == "paired"]
    missing_expected = 0
    undefined_pairs = 0
    for unit in requested:
        for record_id in unit["expected_record_ids"]:
            row = record_rows_by_key[(record_id, neuron)]
            missing_expected += int(
                row["states"]["S0"] is None or row["states"]["S1"] is None or row["states"]["S2"] is None
            )
            undefined_pairs += int(row["forecasts"]["history"]["status"] == "undefined_source_pair")

    excluded = []
    for unit in current_units:
        if unit["primary"]["status"] == "paired":
            continue
        records = [record_rows_by_key[(record_id, neuron)] for record_id in unit["expected_record_ids"]]
        if unit["primary"]["status"] == "undefined_source_pair":
            reason = "undefined_source_pair"
        elif unit["primary"]["status"] == "undefined_source_prior":
            reason = "undefined_source_prior"
        elif any(row["states"]["S0"] is None or row["states"]["S1"] is None for row in records):
            reason = "unsupported_target_pair"
        else:
            reason = "unsupported_target_s2"
        excluded.append({
            "unit_id": unit["unit_id"],
            "baseline_loss": unit["current"]["score_mean"],
            "exclusion_reason": reason,
        })

    deltas = [Fraction(unit["primary"]["delta_brier_mean"]["exact"]) for unit in paired_units]
    history_scores = [Fraction(unit["history"]["score_mean"]["exact"]) for unit in paired_units]
    current_paired_scores = [Fraction(unit["current"]["score_mean"]["exact"]) for unit in paired_units]
    tv_values = [Fraction(unit["primary"]["tv_mean"]["exact"]) for unit in paired_units]
    current_only_scores = [Fraction(unit["current"]["score_mean"]["exact"]) for unit in current_units]
    history_only_scores = [Fraction(unit["history"]["score_mean"]["exact"]) for unit in history_units]
    prior_only_scores = [Fraction(unit["future_prior"]["score_mean"]["exact"]) for unit in prior_units]
    current_prior_delta = [Fraction(unit["current_vs_prior"]["delta_brier_mean"]["exact"]) for unit in current_prior_units]
    history_prior_delta = [Fraction(unit["history_vs_prior"]["delta_brier_mean"]["exact"]) for unit in history_prior_units]
    baseline_domain = endpoint_domain("current_baseline_complete", current_units, units, record_rows_by_key)
    pair_domain = endpoint_domain("history_pair_complete", paired_units, units, record_rows_by_key)
    return {
        "anesthesia": anesthesia,
        "neuron": neuron,
        "expected_unit_n": expected_unit_n,
        "requested_unit_n": len(requested),
        "baseline_defined_n": len(current_units),
        "history_defined_n": len(history_units),
        "future_prior_defined_n": len(prior_units),
        "primary_paired_n": len(paired_units),
        "missing_expected_repeat_n": missing_expected,
        "undefined_source_pair_repeat_n": undefined_pairs,
        "baseline_defined_excluded_from_pair": excluded,
        "current_alone": {
            "unit_ids": [unit["unit_id"] for unit in current_units],
            "score_summary": metric_summary(current_only_scores),
        },
        "history_alone": {
            "unit_ids": [unit["unit_id"] for unit in history_units],
            "score_summary": metric_summary(history_only_scores),
        },
        "future_prior_alone": {
            "unit_ids": [unit["unit_id"] for unit in prior_units],
            "score_summary": metric_summary(prior_only_scores),
        },
        "primary_paired": {
            "unit_ids": [unit["unit_id"] for unit in paired_units],
            "delta_summary": metric_summary(deltas),
            "history_score_summary": metric_summary(history_scores),
            "current_score_summary": metric_summary(current_paired_scores),
            "delta_sign_counts": sign_counts(deltas),
            "tv_summary": metric_summary(tv_values),
        },
        "secondary_current_vs_prior": {
            "unit_ids": [unit["unit_id"] for unit in current_prior_units],
            "delta_summary": metric_summary(current_prior_delta),
            "current_score_summary": metric_summary([
                Fraction(unit["current"]["score_mean"]["exact"]) for unit in current_prior_units
            ]),
            "future_prior_score_summary": metric_summary([
                Fraction(unit["future_prior"]["score_mean"]["exact"]) for unit in current_prior_units
            ]),
            "delta_sign_counts": sign_counts(current_prior_delta),
        },
        "secondary_history_vs_prior": {
            "unit_ids": [unit["unit_id"] for unit in history_prior_units],
            "delta_summary": metric_summary(history_prior_delta),
            "history_score_summary": metric_summary([
                Fraction(unit["history"]["score_mean"]["exact"]) for unit in history_prior_units
            ]),
            "future_prior_score_summary": metric_summary([
                Fraction(unit["future_prior"]["score_mean"]["exact"]) for unit in history_prior_units
            ]),
            "delta_sign_counts": sign_counts(history_prior_delta),
        },
        "endpoint_domains": {
            "current_baseline_complete": baseline_domain,
            "history_pair_complete": pair_domain,
        },
    }


def load_protocol():
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("schema") != "toyoshima_conditional_history_protocol_v1":
        raise ValueError("unexpected conditional-history protocol schema")
    return protocol


def checked_input_digests(protocol):
    actual = {}
    for name in INPUT_NAMES:
        spec = protocol["input_artifacts"][name]
        digest = sha256(spec["path"])
        if digest != spec["sha256"]:
            raise ValueError(f"pinned input digest mismatch: {name}")
        actual[name] = {"path": spec["path"], "sha256": digest}
    return actual


def current_code_bundle():
    return {name: sha256(path) for name, path in CODE_BUNDLE.items()}


def freeze_input_receipt(reviewed, director_metadata_freeze):
    if not reviewed:
        raise ValueError("input receipt freeze requires --reviewed after independent review")
    if not director_metadata_freeze:
        raise ValueError("input receipt freeze requires --director-metadata-freeze authorization")
    destination = ROOT / RECEIPT_PATH
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {RECEIPT_PATH}")
    protocol = load_protocol()
    inputs = checked_input_digests(protocol)
    receipt = {
        "schema": "toyoshima_conditional_history_input_receipt_v1",
        "status": "FINAL_CODE_BOUND_INPUTS_FROZEN",
        "independent_review_attested": True,
        "director_metadata_freeze_authorized": True,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "code_bundle_sha256": current_code_bundle(),
        "input_artifacts": inputs,
        "input_scope": "Pinned cached consistency result/schema/receipts only; no new pair conditional, query coverage, or score was generated during metadata freeze.",
    }
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return receipt


def check_scored_gate(protocol, phase, go):
    if not go:
        raise ValueError(f"{phase} requires explicit --go")
    receipt_path = ROOT / RECEIPT_PATH
    if not receipt_path.is_file():
        raise FileNotFoundError("final code-bound input receipt is required")
    receipt = read_json(RECEIPT_PATH)
    if receipt.get("schema") != "toyoshima_conditional_history_input_receipt_v1":
        raise ValueError("unexpected conditional-history receipt schema")
    if (receipt.get("status") != "FINAL_CODE_BOUND_INPUTS_FROZEN"
            or receipt.get("independent_review_attested") is not True
            or receipt.get("director_metadata_freeze_authorized") is not True):
        raise ValueError("reviewed and authorized final input receipt is required")
    if receipt.get("protocol_path") != PROTOCOL_PATH or receipt.get("protocol_sha256") != sha256(PROTOCOL_PATH):
        raise ValueError("protocol differs from final input receipt")
    if receipt.get("code_bundle_sha256") != current_code_bundle():
        raise ValueError("current code/schema/card/tests differ from final input receipt")
    actual = checked_input_digests(protocol)
    if receipt.get("input_artifacts") != actual or set(actual) != set(INPUT_NAMES):
        raise ValueError("actual input digests differ from final input receipt")
    return receipt, actual


def load_cached_consistency(protocol):
    cached = read_json(protocol["input_artifacts"]["cached_consistency_results"]["path"])
    if cached.get("schema") != "toyoshima_direction_consistency_results_v1":
        raise ValueError("unexpected cached consistency results schema")
    if cached.get("status") != "FULL_COMPLETED" or cached.get("phase") != "full" or cached.get("explicit_go") is not True:
        raise ValueError("cached source is not the pinned full consistency result")
    if len(cached.get("triple_rows", [])) != 80 or len(cached.get("source_folds", [])) != 76:
        raise ValueError("cached fixed target/source slot counts differ from protocol")
    if len(cached.get("record_rows", [])) != 80:
        raise ValueError("cached record forecast reference count differs from protocol")
    if len(cached.get("unit_rows", [])) != 76:
        raise ValueError("cached unit score reference count differs from protocol")
    return cached


def fold_id_for(animal, anesthesia, neuron):
    return f"{animal}:AN{anesthesia}:{neuron}"


def verify_cached_metadata(cached):
    triples = cached["triple_rows"]
    folds = cached["source_folds"]
    fold_map = {fold["fold_id"]: fold for fold in folds}
    if len(fold_map) != 76:
        raise ValueError("duplicate cached source fold ID")
    triple_map = {}
    for triple in triples:
        key = (triple["record_id"], triple["neuron"])
        if key in triple_map:
            raise ValueError("duplicate cached triple record-neuron ID")
        triple_map[key] = triple
    record_map = {}
    for row in cached["record_rows"]:
        key = (row["record_id"], row["neuron"])
        if key in record_map:
            raise ValueError("duplicate cached record forecast ID")
        record_map[key] = row
    if set(triple_map) != set(record_map):
        raise ValueError("cached triple and record forecast IDs differ")
    units = []
    for fold in folds:
        unit_id = fold["fold_id"]
        if unit_id != fold_id_for(fold["animal"], fold["anesthesia"], fold["neuron"]):
            raise ValueError("cached fold ID does not match target metadata")
        expected = list(fold["expected_record_ids"])
        if not expected:
            raise ValueError("cached fixed unit has no expected repeats")
        for record_id in expected:
            triple = triple_map.get((record_id, fold["neuron"]))
            if triple is None or triple["animal"] != fold["animal"] or triple["anesthesia"] != fold["anesthesia"]:
                raise ValueError("cached expected-repeat metadata does not match triple row")
        units.append({
            "unit_id": unit_id, "animal": fold["animal"],
            "anesthesia": fold["anesthesia"], "neuron": fold["neuron"],
            "expected_record_ids": expected,
        })
    if len({(unit["anesthesia"], unit["neuron"]) for unit in units}) != 8:
        raise ValueError("cached stratum count differs from protocol")
    for anesthesia in (0, 1):
        expected_count = 11 if anesthesia == 0 else 8
        for neuron in NEURONS:
            actual_count = sum(
                unit["anesthesia"] == anesthesia and unit["neuron"] == neuron
                for unit in units
            )
            if actual_count != expected_count:
                raise ValueError("cached stratum fixed denominator differs from protocol")
    return fold_map, triple_map, record_map, units


def exact_probability_map(probabilities):
    if probabilities is None:
        return None
    return {state: Fraction(probabilities[str(state)]["exact"]) for state in CLASSES}


def verify_direct_record_parity(new_record, old_record, counts):
    for model, old_name in (("current", "late_direct"), ("future_prior", "future_prior")):
        new_forecast = new_record["forecasts"][model]
        old_forecast = old_record["forecasts"][old_name]
        if exact_probability_map(new_forecast["probabilities"]) != exact_probability_map(old_forecast["probabilities"]):
            raise ValueError(f"exact inherited probability parity failed: {model}/{new_record['triple_id']}")
        counts[f"{model}_record_probability_n"] += 1
        new_defined = new_forecast["score_status"] == "scored"
        old_defined = old_forecast["status"] == "defined"
        if new_defined != old_defined:
            raise ValueError(f"inherited record score support differs: {model}/{new_record['triple_id']}")
        new_brier = new_forecast["brier"]
        old_brier = old_forecast["brier"]
        if new_defined:
            if new_brier is None or old_brier is None or Fraction(new_brier["exact"]) != Fraction(old_brier["exact"]):
                raise ValueError(f"exact inherited record Brier parity failed: {model}/{new_record['triple_id']}")
            counts[f"{model}_record_brier_n"] += 1
        elif new_brier is not None or old_brier is not None:
            raise ValueError(f"undefined inherited record score carries a Brier value: {model}/{new_record['triple_id']}")


def verify_direct_unit_loss_parity(new_units, old_units, triple_map, requested_animals, counts):
    old_unit_map = {unit["unit_id"]: unit for unit in old_units}
    requested = set(requested_animals)
    for unit in new_units:
        if unit["animal"] not in requested:
            continue
        triples = [triple_map[(record_id, unit["neuron"])] for record_id in unit["expected_record_ids"]]
        if not all(triple["status"] == "supported" for triple in triples):
            continue
        old_unit = old_unit_map[unit["unit_id"]]
        if old_unit["expected_record_ids"] != unit["expected_record_ids"]:
            raise ValueError("old/new unit loss support IDs differ")
        for model, old_name in (("current", "late_direct"), ("future_prior", "future_prior")):
            new_defined = unit[model]["status"] == "defined"
            old_summary = old_unit["forecast_scores"][old_name]
            old_defined = old_summary["status"] == "defined"
            if new_defined != old_defined:
                raise ValueError(f"inherited unit loss support differs: {model}/{unit['unit_id']}")
            if new_defined:
                new_loss = Fraction(unit[model]["score_mean"]["exact"])
                old_loss = Fraction(old_summary["score_mean"]["exact"])
                if new_loss != old_loss:
                    raise ValueError(f"exact inherited unit loss parity failed: {model}/{unit['unit_id']}")
                counts[f"{model}_unit_loss_n"] += 1


def source_fold_output(unit, old_fold, requested):
    if not requested:
        return {
            "fold_id": unit["unit_id"], "animal": unit["animal"],
            "anesthesia": unit["anesthesia"], "neuron": unit["neuron"],
            "requested": False, "status": "not_requested_smoke",
            "source_fold_id": old_fold["fold_id"], "source_result_status": old_fold["status"],
            "heldout_record_ids_across_AN": list(old_fold["heldout_record_ids_across_AN"]),
            "candidate_source_animals": list(old_fold["candidate_source_animals"]),
            "eligible_source_animals": list(old_fold["eligible_source_animals"]),
            "excluded_source_animals": list(old_fold["excluded_source_animals"]),
            "source_record_count": old_fold["n_source_records"],
            "source_animal_count": old_fold["n_eligible_source_animals"],
            "source_joint_mass": None,
            "pair_coverage": [],
        }, None
    joint = joint_from_cached_fold(old_fold)
    conditionals = derive_conditionals(joint)
    if old_fold["status"] == "computed" and old_fold["source_contributions"]:
        contribution_mass = sum((Fraction(row["weight"]["exact"]) for row in old_fold["source_contributions"]), Fraction())
        if contribution_mass != 1:
            raise ValueError("cached source contribution record weights do not sum exactly to one")
    if conditionals["source_status"] == "no_source":
        status = "no_source"
    else:
        status = "computed"
    output = {
        "fold_id": unit["unit_id"], "animal": unit["animal"],
        "anesthesia": unit["anesthesia"], "neuron": unit["neuron"],
        "requested": True, "status": status,
        "source_fold_id": old_fold["fold_id"], "source_result_status": old_fold["status"],
        "heldout_record_ids_across_AN": list(old_fold["heldout_record_ids_across_AN"]),
        "candidate_source_animals": list(old_fold["candidate_source_animals"]),
        "eligible_source_animals": list(old_fold["eligible_source_animals"]),
        "excluded_source_animals": list(old_fold["excluded_source_animals"]),
        "source_record_count": old_fold["n_source_records"],
        "source_animal_count": old_fold["n_eligible_source_animals"],
        "source_joint_mass": rational(conditionals["joint_mass"]),
        "pair_coverage": pair_coverage_rows(old_fold, conditionals),
    }
    return output, conditionals


def build_result(protocol, receipt, actual_inputs, phase):
    cached = load_cached_consistency(protocol)
    fold_map, triple_map, old_record_map, units = verify_cached_metadata(cached)
    requested_animals = list(SMOKE_ANIMALS) if phase == "smoke" else sorted({unit["animal"] for unit in units}, key=int)
    requested_set = set(requested_animals)
    source_rows = []
    conditionals_by_unit = {}
    for unit in units:
        requested = unit["animal"] in requested_set
        old_fold = fold_map[unit["unit_id"]]
        row, conditionals = source_fold_output(unit, old_fold, requested)
        source_rows.append(row)
        if requested:
            conditionals_by_unit[unit["unit_id"]] = conditionals

    record_rows = []
    parity_counts = {
        "current_record_probability_n": 0, "current_record_brier_n": 0, "current_unit_loss_n": 0,
        "future_prior_record_probability_n": 0, "future_prior_record_brier_n": 0, "future_prior_unit_loss_n": 0,
    }
    for triple in cached["triple_rows"]:
        unit_id = fold_id_for(triple["animal"], triple["anesthesia"], triple["neuron"])
        requested = triple["animal"] in requested_set
        conditionals = conditionals_by_unit.get(unit_id)
        if requested and conditionals is None:
            raise ValueError("requested target has no cached source fold")
        row = make_record_row(triple, requested, conditionals)
        if requested and triple["status"] == "supported":
            verify_direct_record_parity(
                row, old_record_map[(triple["record_id"], triple["neuron"])], parity_counts
            )
        record_rows.append(row)
    record_rows_by_key = {(row["record_id"], row["neuron"]): row for row in record_rows}
    unit_rows = [
        summarize_unit(unit, record_rows_by_key, unit["animal"] in requested_set)
        for unit in units
    ]
    verify_direct_unit_loss_parity(
        unit_rows, cached["unit_rows"], triple_map, requested_animals, parity_counts
    )
    summary_rows = []
    for anesthesia in (0, 1):
        expected_n = 11 if anesthesia == 0 else 8
        for neuron in NEURONS:
            summary_rows.append(summarize_stratum(
                anesthesia, neuron, unit_rows, record_rows_by_key, expected_n
            ))
    return {
        "schema": "toyoshima_conditional_history_results_v1",
        "status": "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
        "phase": phase,
        "explicit_go": True,
        "provenance": {
            "protocol_path": PROTOCOL_PATH, "protocol_sha256": sha256(PROTOCOL_PATH),
            "schema_path": SCHEMA_PATH, "schema_sha256": sha256(SCHEMA_PATH),
            "card_path": CARD_PATH, "card_sha256": sha256(CARD_PATH),
            "code_sha256": sha256(CODE_PATH), "tests_sha256": sha256(TEST_PATH),
            "input_receipt_path": RECEIPT_PATH, "input_receipt_sha256": sha256(RECEIPT_PATH),
            "input_artifacts": [
                {"name": name, "path": actual_inputs[name]["path"], "sha256": actual_inputs[name]["sha256"]}
                for name in INPUT_NAMES
            ],
            "source_reuse": "cached source_folds.source_joint_cells; source_contributions used only for exact matching-record/animal support and mass checks",
            "direct_probability_exact_parity": dict(parity_counts),
        },
        "execution": {
            "phase": phase,
            "explicit_go": True,
            "requested_target_animals": requested_animals,
            "fixed_record_slots": 80,
            "fixed_unit_slots": 76,
            "strata_count": 8,
            "python_version": platform.python_version(),
        },
        "source_folds": source_rows,
        "record_rows": record_rows,
        "unit_rows": unit_rows,
        "stratum_summaries": summary_rows,
    }


def write_result_create_only(path, result):
    destination = ROOT / path
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cached-J conditional-history analysis for existing S0/S1/S2 triples")
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--freeze-input-receipt", action="store_true")
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--director-metadata-freeze", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze_input_receipt:
        if args.phase is not None or args.go:
            parser.error("receipt freeze cannot be combined with a scored phase")
        receipt = freeze_input_receipt(args.reviewed, args.director_metadata_freeze)
        print(json.dumps({"status": receipt["status"], "receipt_path": RECEIPT_PATH}, ensure_ascii=False))
        return 0
    if args.reviewed or args.director_metadata_freeze:
        parser.error("review/freeze attestations are accepted only with --freeze-input-receipt")
    if args.phase is None:
        parser.error("--phase smoke|full is required")
    protocol = load_protocol()
    receipt, actual_inputs = check_scored_gate(protocol, args.phase, args.go)
    result = build_result(protocol, receipt, actual_inputs, args.phase)
    output_path = OUTPUT_PATHS[args.phase]
    write_result_create_only(output_path, result)
    print(json.dumps({
        "status": result["status"], "phase": result["phase"],
        "record_rows": len(result["record_rows"]), "unit_rows": len(result["unit_rows"]),
        "strata": len(result["stratum_summaries"]), "output": output_path,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

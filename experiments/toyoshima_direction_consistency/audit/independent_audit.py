#!/usr/bin/env python3
"""Independent exact reconstruction of the frozen direction-consistency run.

This module consumes only the pinned old JSON result artifact and the new
producer's JSON output. It never imports producer code or opens processed Y,
NumPy arrays, images, or movies. Scored phases require an explicit director GO.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = "experiments/toyoshima_direction_consistency"
OLD = "experiments/toyoshima_invariant_direction"
CLASSES = (-1, 0, 1)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
GAPS = (1, 5)
FORECASTS = (
    "early_direct", "middle_prior", "late_direct", "future_prior",
    "early_on_late", "long_direct", "stage_composed", "late_squared",
)
CONTRASTS = {
    "time_transport": ("early_on_late", "late_direct", "S2", True),
    "stage_composition": ("stage_composed", "long_direct", "S2", True),
    "late_square": ("late_squared", "long_direct", "S2", True),
    "early_anchor": ("early_direct", "middle_prior", "S1", False),
    "late_anchor": ("late_direct", "future_prior", "S2", False),
    "long_anchor": ("long_direct", "future_prior", "S2", False),
}
INPUT_NAMES = (
    "direction_results", "paired_direction_schema", "inherited_source_identity_receipt",
    "inherited_independent_audit_receipt", "historical_design_reference",
)
EXPECTED_OLD_HASHES = {
    "direction_results": "2fd81769f372efa6ed601f430103c5f2f00a1b71309d3bf92cdb732bb17ae220",
    "inherited_source_identity_receipt": "ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0",
    "inherited_independent_audit_receipt": "3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da",
}


def sha256(path):
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with (ROOT / path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def rational(value):
    if value is None:
        return None
    value = Fraction(value)
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("exact rational has a nonfinite float cross-check")
    return {"exact": str(value), "value": numeric}


def parse_rational(value):
    if value is None:
        return None
    if isinstance(value, dict):
        exact = Fraction(value["exact"])
        numeric = value["value"]
        if not math.isfinite(float(numeric)) or not math.isclose(
            float(exact), float(numeric), rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError("producer exact/numeric rational mismatch")
        return exact
    return Fraction(value)


def cindex(state):
    return CLASSES.index(state)


def class_map(values):
    if values is None:
        return None
    return {str(state): rational(values[cindex(state)]) for state in CLASSES}


def integer_lcm(values):
    result = 1
    for value in values:
        result = result // gcd(result, value) * value
    return result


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
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(values), "median": rational(median(values)),
            "min": rational(min(values)), "max": rational(max(values))}


def sign_counts(values):
    return {"negative": sum(x < 0 for x in values),
            "zero": sum(x == 0 for x in values),
            "positive": sum(x > 0 for x in values)}


def exact_sign_and_value(exact, numeric, sign, where):
    if exact is None:
        if numeric is not None or sign is not None:
            raise ValueError(f"{where}: null exact U must have null value/sign")
        return None
    if numeric is None or sign is None:
        raise ValueError(f"{where}: supported exact U lacks value/sign")
    value = Fraction(exact)
    if not math.isclose(float(value), float(numeric), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{where}: exact U and numeric cross-check differ")
    derived = (value > 0) - (value < 0)
    if sign != derived:
        raise ValueError(f"{where}: imported sign differs from exact U")
    return sign


def validate_inputs(protocol, receipt):
    if protocol.get("schema") != "toyoshima_direction_consistency_protocol_v1":
        raise ValueError("unexpected consistency protocol schema")
    artifacts = protocol["input_artifacts"]
    actual = {}
    for name in INPUT_NAMES:
        spec = artifacts[name]
        digest = sha256(spec["path"])
        if digest != spec["sha256"]:
            raise ValueError(f"actual input digest differs from protocol: {name}")
        if name in EXPECTED_OLD_HASHES and digest != EXPECTED_OLD_HASHES[name]:
            raise ValueError(f"old pinned artifact digest differs from assigned pin: {name}")
        actual[name] = {"path": spec["path"], "sha256": digest}
    if receipt.get("schema") != "toyoshima_direction_consistency_input_receipt_v1":
        raise ValueError("unexpected final input receipt schema")
    if receipt.get("status") != "FINAL_CODE_BOUND_INPUTS_FROZEN":
        raise ValueError("input receipt is not the final code-bound receipt")
    if receipt.get("independent_review_attested") is not True:
        raise ValueError("input receipt lacks independent review attestation")
    if receipt.get("protocol_path") != f"{BASE}/protocol.json":
        raise ValueError("input receipt protocol path differs")
    if receipt.get("protocol_sha256") != sha256(f"{BASE}/protocol.json"):
        raise ValueError("protocol bytes do not match final receipt")
    if receipt.get("input_artifacts") != actual:
        raise ValueError("actual input digests differ from final receipt")
    bundle = receipt.get("code_bundle_sha256", {})
    expected_bundle = {
        "run_experiment.py": f"{BASE}/run_experiment.py",
        "result_schema.json": f"{BASE}/result_schema.json",
        "CARD.zh-CN.md": f"{BASE}/CARD.zh-CN.md",
        "test_experiment.py": f"{BASE}/test_experiment.py",
    }
    for name, path in expected_bundle.items():
        if bundle.get(name) != sha256(path):
            raise ValueError(f"producer code bundle changed since final receipt: {name}")
    return actual


class Matrix:
    def __init__(self, rows, statuses=None, reasons=None):
        self.rows = rows
        self.statuses = statuses or ["defined" if row is not None else "undefined_zero_conditioning_mass" for row in rows]
        self.reasons = reasons or [[] if row is not None else ["zero conditioning mass"] for row in rows]


def undefined_matrix(status, reason):
    return Matrix([None] * 3, [status] * 3, [[reason] for _ in CLASSES])


def compose(first, second):
    rows, statuses, reasons = [], [], []
    for i, state in enumerate(CLASSES):
        left = first.rows[i]
        if left is None:
            rows.append(None)
            statuses.append("undefined_input_row")
            reasons.append([f"left_row_{state}_{first.statuses[i]}"])
            continue
        result = [Fraction(0) for _ in CLASSES]
        missing = []
        for j, mass in enumerate(left):
            if mass == 0:
                continue
            if second.rows[j] is None:
                missing.append(f"positive_path_{state}_to_{CLASSES[j]}_right_{second.statuses[j]}")
                continue
            for k, probability in enumerate(second.rows[j]):
                result[k] += mass * probability
        if missing:
            rows.append(None)
            statuses.append("undefined_path")
            reasons.append(missing)
        else:
            if sum(result) != 1:
                raise ValueError("defined composed row does not sum to one")
            rows.append(tuple(result))
            statuses.append("defined")
            reasons.append([])
    return Matrix(rows, statuses, reasons)


def joint_marginals(joint):
    q0 = tuple(sum(joint[i][j][k] for j in range(3) for k in range(3)) for i in range(3))
    q1 = tuple(sum(joint[i][j][k] for i in range(3) for k in range(3)) for j in range(3))
    q2 = tuple(sum(joint[i][j][k] for i in range(3) for j in range(3)) for k in range(3))
    return q0, q1, q2




def apply_distribution(distribution, matrix):
    result = [Fraction(0) for _ in CLASSES]
    for i, mass in enumerate(distribution):
        if mass == 0:
            continue
        row = matrix.rows[i]
        if row is None:
            raise ValueError("positive source marginal reaches undefined row")
        for k, probability in enumerate(row):
            result[k] += mass * probability
    return tuple(result)


def total_variation(left, right):
    if left is None or right is None:
        return None
    return sum(abs(a - b) for a, b in zip(left, right)) / 2


def brier(probabilities, target):
    target_index = cindex(target)
    return sum((p - int(i == target_index)) ** 2 for i, p in enumerate(probabilities))


def matrix_json(matrix):
    return [{"state": state, "status": matrix.statuses[i], "reasons": matrix.reasons[i],
             "probabilities": class_map(matrix.rows[i])} for i, state in enumerate(CLASSES)]


def source_tv(left, right, computed=True):
    output = []
    for i, state in enumerate(CLASSES):
        if not computed:
            output.append({"state": state, "status": "not_computed_smoke", "reasons": [], "tv": None})
        elif left.rows[i] is None or right.rows[i] is None:
            output.append({"state": state, "status": "undefined_row",
                           "reasons": [f"left:{left.statuses[i]}", f"right:{right.statuses[i]}"], "tv": None})
        else:
            output.append({"state": state, "status": "defined", "reasons": [],
                           "tv": rational(total_variation(left.rows[i], right.rows[i]))})
    return output


def source_query_tv(left, right, state):
    idx = cindex(state)
    if left.rows[idx] is None or right.rows[idx] is None:
        return {"query_state": state, "status": "undefined_forecast_row",
                "reasons": [f"left:{left.statuses[idx]}", f"right:{right.statuses[idx]}"], "tv": None}
    return {"query_state": state, "status": "defined", "reasons": [],
            "tv": rational(total_variation(left.rows[idx], right.rows[idx]))}


def check_source_result_marginals(q0, q2, k01, k12, k02):
    chained = apply_distribution(apply_distribution(q0, k01), k12)
    direct = apply_distribution(q0, k02)
    if chained != q2 or direct != q2:
        raise ValueError("automatic same-source-weight marginal identity failed")
    return chained, direct


def extract_triples(old_results, protocol):
    rows = old_results.get("feature_rows")
    expected_ids = protocol["cohort"]["record_ids_in_source_order"]
    if not isinstance(rows, list) or len(rows) != 160:
        raise ValueError("pinned inherited feature_rows count is not 160")
    feature_map, record_meta = {}, {}
    valid_statuses = {"ok", "missing_label", "nonfinite_past_support", "nonfinite_future_support", "nonfinite_past_and_future_support"}
    for row in rows:
        rid, gap, neuron = str(row["record_id"]), row["gap_cycles"], row["neuron"]
        if rid not in expected_ids or gap not in GAPS or neuron not in NEURONS:
            raise ValueError("unexpected feature row key")
        key = (rid, neuron, gap)
        if key in feature_map:
            raise ValueError(f"duplicate inherited feature row: {key}")
        feature_map[key] = row
        metadata = (str(row["animal"]), row["anesthesia"])
        if rid in record_meta and record_meta[rid] != metadata:
            raise ValueError(f"record metadata mismatch across rows: {rid}")
        record_meta[rid] = metadata
        status = row["status"]
        if status not in valid_statuses:
            raise ValueError(f"unexpected old feature status: {status}")
        exact_sign_and_value(row["past_U_exact"], row["past_U_value"], row["past_sign"], f"{key}/past")
        exact_sign_and_value(row["future_U_exact"], row["future_U_value"], row["future_sign"], f"{key}/future")
        past_supported = status in ("ok", "nonfinite_future_support")
        future_supported = status in ("ok", "nonfinite_past_support")
        if (row["past_sign"] is not None) != past_supported or (row["future_sign"] is not None) != future_supported:
            raise ValueError(f"old feature status/support mismatch: {key}")
    if len(feature_map) != len(expected_ids) * len(NEURONS) * len(GAPS):
        raise ValueError("old feature-row key grid is incomplete")
    if list(dict.fromkeys(str(row["record_id"]) for row in rows)) != expected_ids:
        raise ValueError("old feature rows do not retain pinned record order")
    triples = []
    for rid in expected_ids:
        for neuron in NEURONS:
            g1, g5 = feature_map[(rid, neuron, 1)], feature_map[(rid, neuron, 5)]
            for field in ("future_frame_bounds", "future_cycle_finite_counts", "future_U_exact", "future_sign"):
                if g1[field] != g5[field]:
                    raise ValueError(f"shared S2 mismatch: {rid}/{neuron}/{field}")
            states = {"S0": g5["past_sign"], "S1": g1["past_sign"], "S2": g5["future_sign"]}
            reasons = []
            if states["S0"] is None:
                reasons.append("S0_" + g5["status"])
            if states["S1"] is None:
                reasons.append("S1_" + g1["status"])
            if states["S2"] is None:
                reasons.append("S2_" + g5["status"])
            animal, anesthesia = record_meta[rid]
            triples.append({
                "triple_id": f"{rid}:{neuron}", "record_id": rid, "animal": animal,
                "anesthesia": anesthesia, "neuron": neuron,
                "feature_row_ids": {"S0": g5["feature_row_id"], "S1": g1["feature_row_id"],
                                    "S2_gap1": g1["feature_row_id"], "S2_gap5": g5["feature_row_id"]},
                "status": "supported" if not reasons else "unsupported", "reasons": reasons,
                "states": states,
                "exact_U": {"S0": g5["past_U_exact"], "S1": g1["past_U_exact"], "S2": g5["future_U_exact"]},
            })
    return triples, record_meta


def make_units(protocol, record_ids, record_meta):
    expected = protocol["cohort"]["fixed_animal_an_denominators"]
    records_by_unit, animals_by_an, all_records_by_animal = defaultdict(list), defaultdict(list), defaultdict(list)
    for rid in record_ids:
        animal, anesthesia = record_meta[rid]
        records_by_unit[(animal, anesthesia)].append(rid)
        if animal not in animals_by_an[anesthesia]:
            animals_by_an[anesthesia].append(animal)
        all_records_by_animal[animal].append(rid)
    for anesthesia, n in ((0, expected["AN0"]), (1, expected["AN1"])):
        if len(animals_by_an[anesthesia]) != n:
            raise ValueError(f"AN{anesthesia} fixed animal denominator differs")
    if len(records_by_unit) != 19 or len(all_records_by_animal) != 17:
        raise ValueError("pinned cohort no longer has 19 animal×AN / 17 animal units")
    units = []
    for anesthesia in (0, 1):
        for animal in animals_by_an[anesthesia]:
            for neuron in NEURONS:
                units.append({"unit_id": f"{animal}:AN{anesthesia}:{neuron}", "animal": animal,
                              "anesthesia": anesthesia, "neuron": neuron,
                              "expected_record_ids": list(records_by_unit[(animal, anesthesia)])})
    if len(units) != 76:
        raise ValueError("expected 76 fixed animal×AN×neuron units")
    return units, records_by_unit, animals_by_an, all_records_by_animal


def kernels_from_joint(joint):
    # Independently normalize the integer-LCM joint mass along each source axis.
    r01, r12, r02 = [], [], []
    for i in range(3):
        mass = sum(joint[i][j][k] for j in range(3) for k in range(3))
        r01.append(None if mass == 0 else tuple(sum(joint[i][j][k] for k in range(3)) / mass for j in range(3)))
        r02.append(None if mass == 0 else tuple(sum(joint[i][j][out] for j in range(3)) / mass for out in range(3)))
    for j in range(3):
        mass = sum(joint[i][j][k] for i in range(3) for k in range(3))
        r12.append(None if mass == 0 else tuple(sum(joint[i][j][out] for i in range(3)) / mass for out in range(3)))
    return Matrix(r01), Matrix(r12), Matrix(r02)


def build_fold(unit, requested, triples_by_key, records_by_unit, animals_by_an, all_records_by_animal):
    animal, anesthesia, neuron = unit["animal"], unit["anesthesia"], unit["neuron"]
    expected = unit["expected_record_ids"]
    heldout = all_records_by_animal[animal]
    empty = undefined_matrix("not_requested_smoke", "target unit not requested in smoke")
    if not requested:
        ks = {name: empty for name in ("K01", "K12", "K02")}
        comps = {name: empty for name in ("stage_composed", "late_squared")}
        named = {**ks, **comps}
        return ({"fold_id": unit["unit_id"], "animal": animal, "anesthesia": anesthesia, "neuron": neuron,
                 "requested": False, "status": "not_requested_smoke", "expected_record_ids": expected,
                 "heldout_record_ids_across_AN": heldout, "candidate_source_animals": [], "eligible_source_animals": [],
                 "excluded_source_animals": [], "source_contributions": [], "source_joint_cells": [],
                 "n_eligible_source_animals": 0, "n_source_records": 0,
                 "source_future_supported_class_count": None, "source_future_supported_classes": [],
                 "source_future_singleton": None,
                 "source_marginals": {"q0": None, "q1": None, "q2": None},
                 "kernels": {k: matrix_json(v) for k, v in ks.items()},
                 "composed_kernels": {k: matrix_json(v) for k, v in comps.items()},
                 "automatic_marginal_identity": {"status": "not_computed_smoke", "q0_K01_K12": None, "q0_K02": None,
                                                "q2": None, "first_exact_match": None, "second_exact_match": None,
                                                "interpretation": "Automatic same-source-weight marginal identity, not a Markov-consistency finding."},
                 "source_row_tv": {"time_transport": source_tv(ks["K01"], ks["K12"], False),
                                   "stage_composition": source_tv(comps["stage_composed"], ks["K02"], False),
                                   "late_square": source_tv(comps["late_squared"], ks["K02"], False)}}, named, (None, None, None))
    candidates = [x for x in animals_by_an[anesthesia] if x != animal]
    eligible, excluded = [], []
    for donor in candidates:
        failures = [{"record_id": rid, "reasons": list(triples_by_key[(rid, neuron)]["reasons"])}
                    for rid in records_by_unit[(donor, anesthesia)]
                    if triples_by_key[(rid, neuron)]["status"] != "supported"]
        if failures:
            excluded.append({"animal": donor, "failures": failures})
        else:
            eligible.append(donor)
    joint_counts = [[[0 for _ in CLASSES] for _ in CLASSES] for _ in CLASSES]
    contributions = []
    d = len(eligible)
    if d:
        fold_status = "computed"
        ksizes = [len(records_by_unit[(donor, anesthesia)]) for donor in eligible]
        scale = integer_lcm(ksizes)
        denominator = d * scale
        for donor, ksize in zip(eligible, ksizes):
            unit_weight = scale // ksize
            for rid in records_by_unit[(donor, anesthesia)]:
                triple = triples_by_key[(rid, neuron)]
                states = [triple["states"][name] for name in ("S0", "S1", "S2")]
                i, j, k = map(cindex, states)
                joint_counts[i][j][k] += unit_weight
                contributions.append({"record_id": rid, "animal": donor,
                                      "weight": rational(Fraction(unit_weight, denominator)), "states": states})
        total = sum(sum(sum(row) for row in plane) for plane in joint_counts)
        if total != denominator:
            raise ValueError("integer-LCM triple mass denominator mismatch")
        joint = [[[Fraction(joint_counts[i][j][k], denominator) for k in range(3)] for j in range(3)] for i in range(3)]
        q0, q1, q2 = joint_marginals(joint)
        k01, k12, k02 = kernels_from_joint(joint)
        stage, square = compose(k01, k12), compose(k12, k12)
        cell_rows = [{"S0": s0, "S1": s1, "S2": s2, "mass": rational(joint[i][j][k])}
                     for i, s0 in enumerate(CLASSES) for j, s1 in enumerate(CLASSES) for k, s2 in enumerate(CLASSES)]
        chained, direct = check_source_result_marginals(q0, q2, k01, k12, k02)
        identity = {"status": "verified_by_construction", "q0_K01_K12": class_map(chained),
                    "q0_K02": class_map(direct), "q2": class_map(q2), "first_exact_match": True,
                    "second_exact_match": True,
                    "interpretation": "Automatic same-source-weight marginal identity, not a Markov-consistency finding."}
        marginals = (q0, q1, q2)
        marg_json = {"q0": class_map(q0), "q1": class_map(q1), "q2": class_map(q2)}
        source_future_classes = [state for state, mass in zip(CLASSES, q2) if mass > 0]
    else:
        joint = None
        k01 = k12 = k02 = undefined_matrix("no_source_donors", "no eligible complete source animals")
        stage = square = undefined_matrix("no_source_donors", "no eligible complete source animals")
        cell_rows, marginals = [], (None, None, None)
        marg_json = {"q0": None, "q1": None, "q2": None}
        identity = {"status": "no_source_donors", "q0_K01_K12": None, "q0_K02": None, "q2": None,
                    "first_exact_match": None, "second_exact_match": None,
                    "interpretation": "Automatic same-source-weight marginal identity, not a Markov-consistency finding."}
        fold_status = "no_source_donors"
        source_future_classes = []
    named = {"K01": k01, "K12": k12, "K02": k02,
             "stage_composed": stage, "late_squared": square}
    result = {"fold_id": unit["unit_id"], "animal": animal, "anesthesia": anesthesia, "neuron": neuron,
              "requested": True, "status": fold_status, "expected_record_ids": expected,
              "heldout_record_ids_across_AN": heldout, "candidate_source_animals": candidates,
              "eligible_source_animals": eligible, "excluded_source_animals": excluded,
              "source_contributions": contributions, "source_joint_cells": cell_rows,
              "n_eligible_source_animals": d, "n_source_records": len(contributions),
              "source_future_supported_class_count": len(source_future_classes),
              "source_future_supported_classes": source_future_classes,
              "source_future_singleton": (len(source_future_classes) == 1 if d else None),
              "source_marginals": marg_json,
              "kernels": {"K01": matrix_json(k01), "K12": matrix_json(k12), "K02": matrix_json(k02)},
              "composed_kernels": {"stage_composed": matrix_json(stage), "late_squared": matrix_json(square)},
              "automatic_marginal_identity": identity,
              "source_row_tv": {"time_transport": source_tv(k01, k12),
                                "stage_composition": source_tv(stage, k02),
                                "late_square": source_tv(square, k02)}}
    return result, named, marginals


def matrix_distribution(matrix, state):
    if state is None:
        return "unsupported_target", None
    index = cindex(state)
    if matrix.rows[index] is None:
        status = matrix.statuses[index]
        if status == "undefined_path":
            return "undefined_path", None
        if status == "no_source_donors":
            return "undefined_source_prior", None
        return "undefined_source_category", None
    return "defined", matrix.rows[index]


def build_forecasts(triple, matrices, marginals, requested):
    if not requested:
        return {name: {"status": "not_requested_smoke", "probabilities": None, "target_state": None, "brier": None}
                for name in FORECASTS}
    if triple["status"] != "supported":
        return {name: {"status": "unsupported_target", "probabilities": None,
                       "target_state": triple["states"]["S1" if name in ("early_direct", "middle_prior") else "S2"],
                       "brier": None} for name in FORECASTS}
    states = triple["states"]
    definitions = {
        "early_direct": (matrices["K01"], states["S0"], None, "S1"),
        "middle_prior": (None, None, marginals[1], "S1"),
        "late_direct": (matrices["K12"], states["S1"], None, "S2"),
        "future_prior": (None, None, marginals[2], "S2"),
        "early_on_late": (matrices["K01"], states["S1"], None, "S2"),
        "long_direct": (matrices["K02"], states["S0"], None, "S2"),
        "stage_composed": (matrices["stage_composed"], states["S0"], None, "S2"),
        "late_squared": (matrices["late_squared"], states["S0"], None, "S2"),
    }
    output = {}
    for name, (matrix, query, prior, target_name) in definitions.items():
        target = states[target_name]
        if prior is not None:
            status, distribution = "defined", prior
        elif matrix is None:
            status, distribution = "undefined_source_prior", None
        else:
            status, distribution = matrix_distribution(matrix, query)
        output[name] = {"status": status, "probabilities": class_map(distribution), "target_state": target,
                        "brier": rational(brier(distribution, target)) if status == "defined" else None}
    return output


def build_target_tv(triple, matrices, requested):
    names = ("time_transport", "stage_composition", "late_square")
    if not requested:
        return {name: {"query_state": None, "status": "not_requested_smoke", "reasons": [], "tv": None} for name in names}
    if triple["status"] != "supported":
        return {name: {"query_state": None, "status": "unsupported_target", "reasons": list(triple["reasons"]), "tv": None} for name in names}
    states = triple["states"]
    return {"time_transport": source_query_tv(matrices["K01"], matrices["K12"], states["S1"]),
            "stage_composition": source_query_tv(matrices["stage_composed"], matrices["K02"], states["S0"]),
            "late_square": source_query_tv(matrices["late_squared"], matrices["K02"], states["S0"])}


def summarize_unit(unit, record_rows, requested):
    neuron, ids = unit["neuron"], unit["expected_record_ids"]
    records = [record_rows[(rid, neuron)] for rid in ids]
    target_complete = all(r["target_status"] == "supported" for r in records)
    status = "not_requested_smoke" if not requested else ("supported" if target_complete else "unsupported_expected_repeat")
    scores = {}
    for name in FORECASTS:
        if not requested:
            scores[name] = {"status": "not_requested_smoke", "score_mean": None}
        elif not target_complete:
            scores[name] = {"status": "unsupported_target_repeat", "score_mean": None}
        else:
            values = [r["forecasts"][name]["brier"] for r in records]
            if any(v is None for v in values):
                scores[name] = {"status": "undefined_forecast", "score_mean": None}
            else:
                scores[name] = {"status": "defined", "score_mean": rational(sum(Fraction(v["exact"]) for v in values) / len(values))}
    contrasts = {}
    for name, (left_name, right_name, _target, _primary) in CONTRASTS.items():
        if not requested:
            contrasts[name] = {"status": "not_requested_smoke", "left_score_mean": None,
                               "right_score_mean": None, "delta_mean": None, "tv_mean": None}
            continue
        if not target_complete:
            contrasts[name] = {"status": "unsupported_target_repeat", "left_score_mean": None,
                               "right_score_mean": None, "delta_mean": None, "tv_mean": None}
            continue
        left = [r["forecasts"][left_name]["brier"] for r in records]
        right = [r["forecasts"][right_name]["brier"] for r in records]
        if any(v is None for v in left + right):
            contrasts[name] = {"status": "undefined_forecast", "left_score_mean": None,
                               "right_score_mean": None, "delta_mean": None, "tv_mean": None}
            continue
        lv = [Fraction(v["exact"]) for v in left]
        rv = [Fraction(v["exact"]) for v in right]
        tvkey = name if name in ("time_transport", "stage_composition", "late_square") else None
        tvs = [r["target_query_tv"][tvkey]["tv"] for r in records] if tvkey else []
        if tvkey and any(v is None for v in tvs):
            raise ValueError("a paired Brier contrast has an undefined query TV")
        contrasts[name] = {"status": "paired", "left_score_mean": rational(sum(lv) / len(lv)),
                           "right_score_mean": rational(sum(rv) / len(rv)),
                           "delta_mean": rational(sum(a - b for a, b in zip(lv, rv)) / len(lv)),
                           "tv_mean": rational(sum(Fraction(v["exact"]) for v in tvs) / len(tvs)) if tvkey else None}
    return {"unit_id": unit["unit_id"], "animal": unit["animal"], "anesthesia": unit["anesthesia"],
            "neuron": neuron, "requested": requested, "expected_record_ids": ids,
            "n_expected_repeats": len(ids), "status": status, "forecast_scores": scores, "contrasts": contrasts}


def target_endpoint_assessment(anesthesia, neuron, units, triples):
    requested_units = [unit for unit in units if unit["requested"]]
    requested_animals = {unit["animal"] for unit in requested_units}
    requested_rows = [row for row in triples
                      if row["anesthesia"] == anesthesia and row["neuron"] == neuron
                      and row["animal"] in requested_animals]
    fixed_rows = [row for row in triples if row["anesthesia"] == anesthesia and row["neuron"] == neuron]
    s2_values = [row["states"]["S2"] for row in requested_rows if row["states"]["S2"] is not None]
    s2_counts = Counter(s2_values)
    requested_coverage = bool(requested_rows) and len(s2_values) == len(requested_rows)
    requested_constant = (len(s2_counts) == 1) if requested_coverage else None
    domain_units = [unit for unit in requested_units if unit["status"] == "supported"]
    domain_ids = [unit["unit_id"] for unit in domain_units]
    domain_record_ids = [rid for unit in domain_units for rid in unit["expected_record_ids"]]
    rows_by_id = {row["record_id"]: row for row in fixed_rows}
    domain_rows = [rows_by_id[rid] for rid in domain_record_ids]
    domain_s2 = [row["states"]["S2"] for row in domain_rows if row["states"]["S2"] is not None]
    domain_counts = Counter(domain_s2)
    domain_coverage = bool(domain_rows) and len(domain_s2) == len(domain_rows)
    domain_constant = (len(domain_counts) == 1) if domain_coverage else None
    domain_targets = {
        unit["unit_id"]: [rows_by_id[rid]["states"]["S2"] for rid in unit["expected_record_ids"]]
        for unit in domain_units
    }
    prior_losses = {
        unit["unit_id"]: (
            Fraction(unit["forecast_scores"]["future_prior"]["score_mean"]["exact"])
            if unit["forecast_scores"]["future_prior"]["status"] == "defined" else None
        )
        for unit in domain_units
    }
    prior_defined_ids = [unit_id for unit_id, value in prior_losses.items() if value is not None]
    prior_values = [prior_losses[unit_id] for unit_id in prior_defined_ids]
    all_prior_defined = bool(domain_units) and len(prior_defined_ids) == len(domain_units)
    all_defined_zero = bool(prior_values) and all(value == 0 for value in prior_values)
    observed = observed_endpoint_zero_prior_ceiling(domain_targets, prior_losses)
    if observed:
        classification = "observed_late_ceiling"
    elif not domain_units:
        classification = "unknown_no_complete_supported_target_units"
    elif not all_prior_defined:
        classification = "unknown_future_prior_undefined_within_domain"
    elif not domain_coverage:
        classification = "unknown_incomplete_S2_within_domain"
    elif domain_constant is not True:
        classification = "not_constant_endpoint"
    else:
        classification = "not_zero_prior_loss"
    unsupported_ids = [unit["unit_id"] for unit in requested_units if unit["status"] != "supported"]
    not_requested_ids = [unit["unit_id"] for unit in units if not unit["requested"]]
    return {
        "fixed_expected_record_n": len(fixed_rows),
        "requested_target_record_n": len(requested_rows),
        "requested_target_s2_supported_record_n": len(s2_values),
        "requested_target_s2_unsupported_record_n": len(requested_rows) - len(s2_values),
        "requested_target_s2_class_counts": {str(state): s2_counts.get(state, 0) for state in CLASSES},
        "requested_target_s2_coverage_complete": requested_coverage,
        "requested_target_s2_constant_if_covered": requested_constant,
        "fixed_expected_unit_n": len(units),
        "requested_target_unit_n": len(requested_units),
        "complete_supported_target_unit_n": len(domain_units),
        "complete_supported_target_unit_ids": domain_ids,
        "unsupported_target_unit_ids": unsupported_ids,
        "not_requested_unit_ids": not_requested_ids,
        "diagnostic_domain_record_n": len(domain_rows),
        "diagnostic_domain_record_ids": domain_record_ids,
        "diagnostic_domain_s2_class_counts": {str(state): domain_counts.get(state, 0) for state in CLASSES},
        "diagnostic_domain_s2_coverage_complete": domain_coverage,
        "diagnostic_domain_s2_constant": domain_constant,
        "future_prior_defined_unit_n": len(prior_defined_ids),
        "future_prior_defined_unit_ids": prior_defined_ids,
        "future_prior_undefined_unit_ids": [unit_id for unit_id, value in prior_losses.items() if value is None],
        "all_domain_future_prior_losses_defined": all_prior_defined,
        "all_defined_future_prior_losses_zero": all_defined_zero,
        "observed_late_ceiling": observed,
        "classification_status": classification,
    }


def summarize_stratum(anesthesia, neuron, units, expected_n, triples):
    requested = [unit for unit in units if unit["requested"]]
    unit_status_counts = dict(Counter(unit["status"] for unit in units))
    forecast_status_counts = {
        name: dict(Counter(unit["forecast_scores"][name]["status"] for unit in units))
        for name in FORECASTS
    }
    forecast_score_summaries = {}
    for name in FORECASTS:
        defined = [unit for unit in requested if unit["forecast_scores"][name]["status"] == "defined"]
        values = [Fraction(unit["forecast_scores"][name]["score_mean"]["exact"]) for unit in defined]
        forecast_score_summaries[name] = {
            "expected_animal_n": expected_n, "requested_animal_n": len(requested),
            "defined_n": len(defined), "defined_unit_ids": [unit["unit_id"] for unit in defined],
            "status_counts": dict(forecast_status_counts[name]),
            "defined_unit_score_summary": metric_summary(values),
        }
    contrast_summaries = {}
    for name, (_left_name, _right_name, _target, primary) in CONTRASTS.items():
        status_counts = Counter(unit["contrasts"][name]["status"] for unit in units)
        paired = [unit["contrasts"][name] for unit in requested
                  if unit["contrasts"][name]["status"] == "paired"]
        deltas = [Fraction(item["delta_mean"]["exact"]) for item in paired]
        left_scores = [Fraction(item["left_score_mean"]["exact"]) for item in paired]
        right_scores = [Fraction(item["right_score_mean"]["exact"]) for item in paired]
        tvs = [Fraction(item["tv_mean"]["exact"]) for item in paired if item["tv_mean"] is not None]
        contrast_summaries[name] = {
            "primary": primary, "expected_animal_n": expected_n,
            "requested_animal_n": len(requested), "paired_n": len(paired),
            "status_counts": dict(status_counts), "paired_delta": metric_summary(deltas),
            "paired_left_score": metric_summary(left_scores), "paired_right_score": metric_summary(right_scores),
            "paired_tv": metric_summary(tvs), "delta_sign_counts": sign_counts(deltas),
        }
    return {
        "anesthesia": anesthesia, "neuron": neuron, "expected_animal_n": expected_n,
        "requested_animal_n": len(requested), "unit_status_counts": unit_status_counts,
        "forecast_status_counts": forecast_status_counts,
        "forecast_score_summaries": forecast_score_summaries,
        "target_endpoint_assessment": target_endpoint_assessment(anesthesia, neuron, units, triples),
        "contrast_summaries": contrast_summaries,
    }


def observed_endpoint_zero_prior_ceiling(target_records_by_unit, prior_unit_losses):
    """Observed-support ceiling requires one nonempty complete-unit domain."""
    if not target_records_by_unit or set(target_records_by_unit) != set(prior_unit_losses):
        return False
    all_targets = [state for states in target_records_by_unit.values() for state in states]
    if not all_targets or any(state is None for state in all_targets) or len(set(all_targets)) != 1:
        return False
    losses = list(prior_unit_losses.values())
    return bool(losses) and all(loss is not None and Fraction(loss) == 0 for loss in losses)


def compare_tree(actual, expected, where="root", failures=None):
    failures = [] if failures is None else failures
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            failures.append(f"{where}: expected object, got {type(actual).__name__}")
            return failures
        if set(actual) != set(expected):
            failures.append(f"{where}: key mismatch actual={sorted(actual)} expected={sorted(expected)}")
            return failures
        for key in expected:
            compare_tree(actual[key], expected[key], f"{where}.{key}", failures)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            failures.append(f"{where}: array length/type mismatch")
            return failures
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare_tree(a, e, f"{where}[{index}]", failures)
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or not math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-10):
            failures.append(f"{where}: numeric mismatch actual={actual!r} expected={expected!r}")
    elif actual != expected or type(actual) is not type(expected):
        failures.append(f"{where}: mismatch actual={actual!r} expected={expected!r}")
    return failures


def build_expected(old_results, protocol, phase):
    triples, meta = extract_triples(old_results, protocol)
    record_ids = protocol["cohort"]["record_ids_in_source_order"]
    expected_denoms = protocol["cohort"]["fixed_animal_an_denominators"]
    units, records_by_unit, animals_by_an, all_records = make_units(protocol, record_ids, meta)
    triple_map = {(x["record_id"], x["neuron"]): x for x in triples}
    requested_animals = set(protocol["cohort"]["smoke_target_animals"]) if phase == "smoke" else {u["animal"] for u in units}
    folds, runtime = [], {}
    for unit in units:
        requested = unit["animal"] in requested_animals
        result, matrices, marginals = build_fold(unit, requested, triple_map, records_by_unit, animals_by_an, all_records)
        folds.append(result)
        if requested:
            runtime[unit["unit_id"]] = (matrices, marginals)
    records, record_map = [], {}
    for triple in triples:
        unit_id = f"{triple['animal']}:AN{triple['anesthesia']}:{triple['neuron']}"
        requested = triple["animal"] in requested_animals
        if requested:
            matrices, marginals = runtime[unit_id]
            forecasts = build_forecasts(triple, matrices, marginals, True)
            query_tv = build_target_tv(triple, matrices, True)
            target_status = triple["status"]
        else:
            forecasts = build_forecasts(triple, {}, (None, None, None), False)
            query_tv = build_target_tv(triple, {}, False)
            target_status = "not_requested_smoke"
        row = {"triple_id": triple["triple_id"], "record_id": triple["record_id"], "animal": triple["animal"],
               "anesthesia": triple["anesthesia"], "neuron": triple["neuron"], "requested": requested,
               "target_status": target_status, "states": triple["states"], "forecasts": forecasts,
               "target_query_tv": query_tv}
        records.append(row)
        record_map[(triple["record_id"], triple["neuron"])] = row
    unit_rows = [summarize_unit(unit, record_map, unit["animal"] in requested_animals) for unit in units]
    strata = []
    for anesthesia, n in ((0, expected_denoms["AN0"]), (1, expected_denoms["AN1"])):
        for neuron in NEURONS:
            subset = [u for u in unit_rows if u["anesthesia"] == anesthesia and u["neuron"] == neuron]
            strata.append(summarize_stratum(anesthesia, neuron, subset, n, triples))
    return {"triple_rows": triples, "source_folds": folds, "record_rows": records,
            "unit_rows": unit_rows, "stratum_summaries": strata,
            "requested_animals": sorted(requested_animals, key=int)}


def verify_old_receipt_binding(protocol, old_results, actual_inputs):
    source_spec = protocol["input_artifacts"]["inherited_source_identity_receipt"]
    audit_spec = protocol["input_artifacts"]["inherited_independent_audit_receipt"]
    if old_results.get("schema") != "toyoshima_invariant_direction_results_v1" or old_results.get("status") != "FULL_COMPLETED" or old_results.get("phase") != "full" or old_results.get("explicit_go") is not True:
        raise ValueError("old results are not the pinned completed full artifact")
    source = read_json(source_spec["path"])
    audit = read_json(audit_spec["path"])
    if source.get("schema") != "toyoshima_invariant_direction_source_identity_receipt_v1":
        raise ValueError("unexpected inherited source receipt")
    if old_results.get("provenance", {}).get("source_identity_receipt_sha256") != actual_inputs["inherited_source_identity_receipt"]["sha256"]:
        raise ValueError("old results do not bind the pinned canonical source receipt")
    source_binding = audit.get("source_identity", {}).get("canonical_receipt", {})
    full_binding = audit.get("outputs", {}).get("full", {}).get("producer_result", {})
    if audit.get("status") != audit_spec["required_status"]:
        raise ValueError("old independent audit receipt status differs")
    if source_binding.get("sha256") != actual_inputs["inherited_source_identity_receipt"]["sha256"]:
        raise ValueError("old independent audit receipt binds a different source receipt")
    if full_binding.get("sha256") != actual_inputs["direction_results"]["sha256"]:
        raise ValueError("old independent audit receipt binds a different result artifact")


def verify_producer_output(produced, expected, phase, protocol):
    output_path = protocol["execution"]["output_paths"][phase]
    if produced.get("schema") != "toyoshima_direction_consistency_results_v1":
        raise ValueError("unexpected producer output schema")
    if produced.get("phase") != phase or produced.get("status") != ("SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED") or produced.get("explicit_go") is not True:
        raise ValueError("producer phase/status/GO fields mismatch")
    if produced.get("execution", {}).get("no_new_Y_read") is not True:
        raise ValueError("producer output does not attest no new Y read")
    for section in ("triple_rows", "source_folds", "record_rows", "unit_rows", "stratum_summaries"):
        failures = compare_tree(produced.get(section), expected[section], section)
        if failures:
            raise ValueError("independent mismatch: " + "; ".join(failures[:12]))
    if produced.get("execution", {}).get("requested_target_animals") != expected["requested_animals"]:
        raise ValueError("producer requested target animal set differs")
    provenance = produced.get("provenance", {})
    receipt = read_json(f"{BASE}/input_receipt.json")
    bundle = receipt["code_bundle_sha256"]
    provenance_expectations = {
        "protocol_path": f"{BASE}/protocol.json",
        "protocol_sha256": sha256(f"{BASE}/protocol.json"),
        "schema_path": f"{BASE}/result_schema.json",
        "schema_sha256": sha256(f"{BASE}/result_schema.json"),
        "card_path": f"{BASE}/CARD.zh-CN.md",
        "card_sha256": sha256(f"{BASE}/CARD.zh-CN.md"),
        "code_sha256": bundle["run_experiment.py"],
        "tests_sha256": bundle["test_experiment.py"],
        "input_receipt_path": f"{BASE}/input_receipt.json",
        "input_receipt_sha256": sha256(f"{BASE}/input_receipt.json"),
    }
    for key, value in provenance_expectations.items():
        if provenance.get(key) != value:
            raise ValueError(f"producer output provenance mismatch: {key}")
    expected_artifact_rows = [
        {"name": name, "path": receipt["input_artifacts"][name]["path"],
         "sha256": receipt["input_artifacts"][name]["sha256"]}
        for name in INPUT_NAMES
    ]
    if provenance.get("input_artifacts") != expected_artifact_rows:
        raise ValueError("producer output input-artifact digest rows differ from final receipt")
    execution = produced["execution"]
    expected_requested = sum(row["requested"] for row in expected["unit_rows"])
    expected_requested_records = len({row["record_id"] for row in expected["record_rows"] if row["requested"]})
    expected_requested_record_neuron = sum(row["requested"] for row in expected["record_rows"])
    expected_requested_folds = sum(row["requested"] for row in expected["source_folds"])
    expected_computed_folds = sum(row["status"] == "computed" for row in expected["source_folds"])
    expected_no_donor_folds = sum(row["status"] == "no_source_donors" for row in expected["source_folds"])
    expected_not_requested_folds = sum(row["status"] == "not_requested_smoke" for row in expected["source_folds"])
    expected_scope = "PARTIAL_SMOKE" if phase == "smoke" else "FULL_FIXED_COHORT"
    expected_execution = {
        "phase": phase, "scope_label": expected_scope,
        "cohort_record_count": 20, "cohort_animal_count": 17, "cohort_animal_an_count": 19,
        "requested_target_record_count": expected_requested_records,
        "requested_record_neuron_count": expected_requested_record_neuron,
        "not_requested_record_neuron_count": 80 - expected_requested_record_neuron,
        "source_pool_complete": True, "fixed_record_neuron_slots": 80,
        "fixed_animal_stratum_slots": 76, "requested_unit_count": expected_requested,
        "not_requested_unit_count": 76 - expected_requested,
        "requested_source_fold_count": expected_requested_folds,
        "computed_source_fold_count": expected_computed_folds,
        "no_source_donor_fold_count": expected_no_donor_folds,
        "not_requested_source_fold_count": expected_not_requested_folds,
        "stratum_count": 8, "primary_contrast_count": 3,
        "secondary_anchor_count": 3, "no_new_Y_read": True,
    }
    for key, value in expected_execution.items():
        if execution.get(key) != value:
            raise ValueError(f"producer execution scope/count mismatch: {key}")


def source_preflight(triples, expected):
    supported = sum(row["status"] == "supported" for row in triples)
    missing = len(triples) - supported
    units = defaultdict(list)
    for row in triples:
        units[(row["animal"], row["anesthesia"], row["neuron"])].append(row)
    eligible = sum(all(row["status"] == "supported" for row in rows) for rows in units.values())
    unsupported = len(units) - eligible
    observed = {"supported_triples": supported, "missing_triples": missing,
                "complete_target_units": eligible, "unsupported_units": unsupported}
    return {"observed": observed, "expected_source_preflight": expected,
            "matches_expected_source_preflight": observed == expected,
            "interpretation": "Pinned-input preflight only; not a scientific acceptance gate."}


def compare_old_pair_support(old_results, new_expected):
    """Report direct old-pair comparability only for identical donor/target masks."""
    old_folds = {(str(row["animal"]), row["anesthesia"], row["neuron"], row["gap_cycles"]): row
                 for row in old_results["source_fold_rows"]}
    old_records = {(str(row["record_id"]), row["neuron"], row["gap_cycles"]): row
                   for row in old_results["record_rows"]}
    old_units = {(str(row["animal"]), row["anesthesia"], row["neuron"], row["gap_cycles"]): row
                 for row in old_results["animal_stratum_rows"]}
    checks = []
    for fold in new_expected["source_folds"]:
        if not fold["requested"]:
            continue
        for gap, new_kernel_name, forecast_name in ((1, "K12", "late_direct"), (5, "K02", "long_direct")):
            old = old_folds[(fold["animal"], fold["anesthesia"], fold["neuron"], gap)]
            old_source = {str(x["record_id"]): Fraction(x["weight"]["exact"]) for x in old["source_records"]}
            new_source = {str(x["record_id"]): Fraction(x["weight"]["exact"]) for x in fold["source_contributions"]}
            same_donors = old_source == new_source
            target_ids = set(fold["expected_record_ids"])
            old_supported = {rid for rid in target_ids
                             if old_records[(rid, fold["neuron"], gap)]["target_status"] == "supported"}
            new_supported = {row["record_id"] for row in new_expected["record_rows"]
                             if row["record_id"] in target_ids and row["requested"]
                             and row["animal"] == fold["animal"] and row["anesthesia"] == fold["anesthesia"]
                             and row["neuron"] == fold["neuron"] and row["target_status"] == "supported"}
            same_targets = old_supported == new_supported
            if not (same_donors and same_targets):
                status = "NOT_COMPARABLE_SUPPORT_MISMATCH"
                kernel_match = prediction_match = score_match = unit_score_match = None
            else:
                status = "COMPARABLE_SUPPORT"
                old_conditional = old["p1_future_probability_given_past"]
                new_matrix = fold["kernels"][new_kernel_name]
                kernel_match = True
                for state in CLASSES:
                    old_row = old_conditional[str(state)]
                    new_entry = new_matrix[cindex(state)]
                    new_row = new_entry["probabilities"]
                    if old["fold_status"] == "no_source_prior":
                        old_status = "undefined_source_prior"
                    elif old["fold_status"] == "computed":
                        old_mass = parse_rational(old["source_past_mass"][str(state)])
                        old_status = "defined" if old_mass > 0 else "undefined_zero_conditioning_mass"
                    else:
                        raise ValueError("legacy pair fold is not computed or no-source-prior")
                    new_status = ("undefined_source_prior" if new_entry["status"] == "no_source_donors"
                                  else new_entry["status"])
                    if old_status != new_status or (old_row is None) != (new_row is None):
                        kernel_match = False
                    elif old_row is not None:
                        for klass in CLASSES:
                            if parse_rational(old_row[str(klass)]) != parse_rational(new_row[str(klass)]):
                                kernel_match = False
                prediction_match = True
                score_match = True
                for rid in target_ids:
                    old_row = old_records[(rid, fold["neuron"], gap)]
                    new_row = next(x for x in new_expected["record_rows"]
                                   if x["record_id"] == rid and x["neuron"] == fold["neuron"])
                    new_forecast = new_row["forecasts"][forecast_name]
                    old_status = {"no_source_prior": "undefined_source_prior"}.get(
                        old_row["conditional_status"], old_row["conditional_status"])
                    if old_status != new_forecast["status"]:
                        prediction_match = False
                    old_probabilities = old_row["conditional_probabilities"]
                    new_probabilities = new_forecast["probabilities"]
                    if (old_probabilities is None) != (new_probabilities is None):
                        prediction_match = False
                    elif old_probabilities is not None:
                        for klass in CLASSES:
                            if parse_rational(old_probabilities[str(klass)]) != parse_rational(new_probabilities[str(klass)]):
                                prediction_match = False
                    old_score = old_row["conditional_brier_exact"]
                    new_score = new_forecast["brier"]
                    new_score = None if new_score is None else new_score["exact"]
                    old_brier = None if old_score is None else Fraction(old_score)
                    new_brier = None if new_score is None else Fraction(new_score)
                    if old_brier != new_brier:
                        score_match = False
                old_unit = old_units[(fold["animal"], fold["anesthesia"], fold["neuron"], gap)]
                new_unit = next(x for x in new_expected["unit_rows"]
                                if x["animal"] == fold["animal"] and x["anesthesia"] == fold["anesthesia"]
                                and x["neuron"] == fold["neuron"])
                old_unit_exact = old_unit["conditional_brier_exact"]
                old_unit_value = old_unit["conditional_brier_value"]
                new_unit_score = new_unit["forecast_scores"][forecast_name]["score_mean"]
                if old_unit_exact is None or new_unit_score is None:
                    unit_score_match = (old_unit_exact is None and old_unit_value is None
                                        and new_unit_score is None)
                else:
                    old_unit_fraction = Fraction(old_unit_exact)
                    new_unit_fraction = Fraction(new_unit_score["exact"])
                    unit_score_match = (
                        old_unit_fraction == new_unit_fraction
                        and old_unit_value is not None
                        and math.isclose(float(old_unit_fraction), float(old_unit_value),
                                         rel_tol=1e-10, abs_tol=1e-10)
                        and math.isclose(float(old_unit_fraction), new_unit_score["value"],
                                         rel_tol=1e-10, abs_tol=1e-10)
                    )
            if same_donors and same_targets and (
                    kernel_match is not True or prediction_match is not True
                    or score_match is not True or unit_score_match is not True):
                raise ValueError(f"identical legacy/new support failed exact parity for animal {fold['animal']} gap {gap}")
            checks.append({"animal": fold["animal"], "anesthesia": fold["anesthesia"],
                           "neuron": fold["neuron"], "old_gap": gap, "kernel": new_kernel_name,
                           "forecast": forecast_name, "donor_support_identical": same_donors,
                           "target_support_identical": same_targets, "status": status,
                           "kernel_exact_match": kernel_match,
                           "prediction_probabilities_exact_match": prediction_match,
                           "prediction_score_exact_match": score_match,
                           "unit_score_exact_and_float_match": unit_score_match})
    return checks


def verify_gate_and_run(phase, authorized):
    if not authorized:
        raise PermissionError("a director GO flag is required before reading new triple or output data")
    required_env = ("PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    if any(os.environ.get(name) != "1" for name in required_env) or not sys.dont_write_bytecode:
        raise EnvironmentError("audit requires bytecode disabled and all numerical thread caps set to 1")
    protocol = read_json(f"{BASE}/protocol.json")
    receipt = read_json(f"{BASE}/input_receipt.json")
    actual_inputs = validate_inputs(protocol, receipt)
    old_path = protocol["input_artifacts"]["direction_results"]["path"]
    producer_path = protocol["execution"]["output_paths"][phase]
    old_results = read_json(old_path)
    verify_old_receipt_binding(protocol, old_results, actual_inputs)
    expected = build_expected(old_results, protocol, phase)
    produced = read_json(producer_path)
    verify_producer_output(produced, expected, phase, protocol)
    expected_counts = protocol["cohort"]["anticipated_source_statuses_not_gates"]
    preflight = source_preflight(expected["triple_rows"], {
        "supported_triples": expected_counts["supported_triples"],
        "missing_triples": expected_counts["missing_triples"],
        "complete_target_units": expected_counts["eligible_units"],
        "unsupported_units": expected_counts["unsupported_units"],
    })
    parity = compare_old_pair_support(old_results, expected)
    out_path = f"{BASE}/audit/independent_{phase}_audit.json"
    receipt_path = f"{BASE}/audit/independent_{phase}_receipt.json"
    destination = ROOT / out_path
    receipt_destination = ROOT / receipt_path
    if destination.exists() or receipt_destination.exists():
        raise FileExistsError(f"refusing to overwrite {out_path} or {receipt_path}")
    source_hashes = {
        "independent_audit.py": sha256(f"{BASE}/audit/independent_audit.py"),
        "test_independent_audit.py": sha256(f"{BASE}/audit/test_independent_audit.py"),
        "protocol.json": sha256(f"{BASE}/protocol.json"),
        "result_schema.json": sha256(f"{BASE}/result_schema.json"),
        "input_receipt.json": sha256(f"{BASE}/input_receipt.json"),
        "CARD.zh-CN.md": sha256(f"{BASE}/CARD.zh-CN.md"),
        "run_experiment.py": sha256(f"{BASE}/run_experiment.py"),
        "test_experiment.py": sha256(f"{BASE}/test_experiment.py"),
    }
    command_receipt = {
        "argv": [sys.executable, *sys.argv],
        "working_directory": os.getcwd(),
        "environment": {name: os.environ[name] for name in required_env},
        "phase": phase,
        "director_flag": "--go" if phase == "smoke" else "--full-go",
    }
    result = {
        "phase": phase,
        "status": "INDEPENDENT_SMOKE_AUDIT_PASSED" if phase == "smoke" else "INDEPENDENT_FULL_AUDIT_PASSED",
        "producer_output": {"path": producer_path, "sha256": sha256(producer_path)},
        "independent_code": {"path": f"{BASE}/audit/independent_audit.py", "sha256": source_hashes["independent_audit.py"]},
        "pinned_input_digests": actual_inputs,
        "no_fresh_Y_hash_validation": True,
        "no_raw_Y_or_image_values_read": True,
        "source_preflight": preflight,
        "old_pair_parity": parity,
        "comparison_contract": "All reconstructed exact rational/status/support fields matched; numeric rational cross-checks use abs/rel tolerance 1e-10. Independent donor weighting uses integer LCM tuple counts, not producer per-record accumulation.",
        "interpretation_boundary": "Computational parity only; source marginal equality is automatic, TV equality is not scientific acceptance, and neither kernel nor endpoint equality proves Markov sufficiency.",
        "command_receipt": command_receipt,
        "source_sha256": source_hashes,
    }
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    receipt = {
        "schema": "toyoshima_direction_consistency_independent_audit_receipt_v1",
        "phase": phase,
        "command": command_receipt,
        "source_sha256": source_hashes,
        "input_sha256": actual_inputs,
        "producer_output": {"path": producer_path, "sha256": sha256(producer_path)},
        "independent_output": {"path": out_path, "sha256": sha256(out_path)},
    }
    with receipt_destination.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result, out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independently reconstruct the frozen direction-consistency analysis.")
    parser.add_argument("--phase", required=True, choices=("smoke", "full"))
    parser.add_argument("--go", action="store_true", help="director GO for smoke only")
    parser.add_argument("--full-go", action="store_true", help="director GO for full audit")
    args = parser.parse_args(argv)
    if args.phase == "smoke":
        if not args.go:
            parser.error("smoke audit requires explicit --go")
        authorized = True
    else:
        if not args.full_go:
            parser.error("full audit requires explicit --full-go")
        authorized = True
    result, path = verify_gate_and_run(args.phase, authorized)
    print(json.dumps({"status": result["status"], "phase": args.phase, "audit": path,
                      "producer_output_sha256": result["producer_output"]["sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

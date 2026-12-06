import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = "experiments/toyoshima_direction_consistency/protocol.json"
SCHEMA_PATH = "experiments/toyoshima_direction_consistency/result_schema.json"
CARD_PATH = "experiments/toyoshima_direction_consistency/CARD.zh-CN.md"
CODE_PATH = "experiments/toyoshima_direction_consistency/run_experiment.py"
TEST_PATH = "experiments/toyoshima_direction_consistency/test_experiment.py"
RECEIPT_PATH = "experiments/toyoshima_direction_consistency/input_receipt.json"
CLASSES = (-1, 0, 1)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
GAPS = (1, 5)
FORECAST_NAMES = (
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
CODE_BUNDLE = {
    "run_experiment.py": CODE_PATH,
    "result_schema.json": SCHEMA_PATH,
    "CARD.zh-CN.md": CARD_PATH,
    "test_experiment.py": TEST_PATH,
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


def exact(value):
    return str(value)


def rational(value):
    if value is None:
        return None
    value = Fraction(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite numeric cross-check")
    return {"exact": exact(value), "value": number}


def class_map(values):
    if values is None:
        return None
    return {str(state): rational(values[state + 1]) for state in CLASSES}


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
    return {
        "n": len(values),
        "median": rational(median(values)),
        "min": rational(min(values)),
        "max": rational(max(values)),
    }


def sign_counts(values):
    return {
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
        "positive": sum(value > 0 for value in values),
    }


def crosscheck_exact(exact_value, numeric_value, where):
    if exact_value is None:
        if numeric_value is not None:
            raise ValueError(f"{where}: numeric value present without exact value")
        return None
    if numeric_value is None:
        raise ValueError(f"{where}: exact value present without numeric value")
    value = Fraction(exact_value)
    expected_sign = (value > 0) - (value < 0)
    if not math.isclose(float(value), float(numeric_value), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{where}: exact/numeric mismatch")
    return expected_sign


def load_protocol():
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("schema") != "toyoshima_direction_consistency_protocol_v1":
        raise ValueError("unexpected protocol schema")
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


def freeze_receipt(reviewed):
    if not reviewed:
        raise ValueError("freeze requires the independent-review attestation flag --reviewed")
    destination = ROOT / RECEIPT_PATH
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {RECEIPT_PATH}")
    protocol = load_protocol()
    inputs = checked_input_digests(protocol)
    bundle = current_code_bundle()
    receipt = {
        "schema": "toyoshima_direction_consistency_input_receipt_v1",
        "status": "FINAL_CODE_BOUND_INPUTS_FROZEN",
        "independent_review_attested": True,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "code_bundle_sha256": bundle,
        "input_artifacts": inputs,
        "input_scope": "Pinned, inherited old direction results/receipts only; no new Y or triple statistics were read during freeze.",
    }
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return receipt


def check_scored_gate(protocol, phase, go):
    if not go:
        raise ValueError(f"{phase} requires explicit --go")
    receipt_path = ROOT / RECEIPT_PATH
    if not receipt_path.is_file():
        raise FileNotFoundError("final code-bound input receipt is required")
    receipt = read_json(RECEIPT_PATH)
    if receipt.get("schema") != "toyoshima_direction_consistency_input_receipt_v1":
        raise ValueError("unexpected input receipt schema")
    if receipt.get("status") != "FINAL_CODE_BOUND_INPUTS_FROZEN" or receipt.get("independent_review_attested") is not True:
        raise ValueError("final reviewed input receipt is not valid")
    protocol_hash = sha256(PROTOCOL_PATH)
    if receipt.get("protocol_path") != PROTOCOL_PATH or receipt.get("protocol_sha256") != protocol_hash:
        raise ValueError("protocol differs from final input receipt")
    if receipt.get("code_bundle_sha256") != current_code_bundle():
        raise ValueError("current code/schema/card/tests differ from final input receipt")
    actual = checked_input_digests(protocol)
    if receipt.get("input_artifacts") != actual:
        raise ValueError("actual input digests differ from final input receipt")
    if set(actual) != set(INPUT_NAMES):
        raise ValueError("input digest set is incomplete")
    return receipt


def verify_inherited_receipts(protocol, old_results):
    if old_results.get("schema") != "toyoshima_invariant_direction_results_v1":
        raise ValueError("unexpected inherited results schema")
    if old_results.get("status") != protocol["input_artifacts"]["direction_results"]["required_status"] or old_results.get("phase") != "full" or old_results.get("explicit_go") is not True:
        raise ValueError("inherited direction results are not the pinned full run")
    inherited = protocol["input_artifacts"]
    source_receipt = read_json(inherited["inherited_source_identity_receipt"]["path"])
    if source_receipt.get("schema") != "toyoshima_invariant_direction_source_identity_receipt_v1":
        raise ValueError("unexpected inherited source receipt")
    if source_receipt.get("status") != "SOURCE_BYTES_IDS_HEADERS_AND_FRAME_GEOMETRY_FROZEN_NO_Y_VALUES_READ":
        raise ValueError("inherited source receipt status mismatch")
    audit = read_json(inherited["inherited_independent_audit_receipt"]["path"])
    audit_spec = inherited["inherited_independent_audit_receipt"]
    if audit.get("status") != audit_spec["required_status"]:
        raise ValueError("inherited independent audit status mismatch")
    if audit.get("outputs", {}).get("full", {}).get("producer_result", {}).get("sha256") != audit_spec["full_result_sha256"]:
        raise ValueError("inherited audit does not bind the pinned full results")
    if audit.get("source_identity", {}).get("canonical_receipt", {}).get("sha256") != inherited["inherited_source_identity_receipt"]["sha256"]:
        raise ValueError("inherited audit does not bind the pinned source receipt")


def validate_component(row, u_key, value_key, sign_key, where):
    u = row[u_key]
    number = row[value_key]
    sign = row[sign_key]
    derived = crosscheck_exact(u, number, where)
    if (u is None) != (sign is None):
        raise ValueError(f"{where}: exact U/sign support mismatch")
    if sign is not None and sign != derived:
        raise ValueError(f"{where}: imported sign disagrees with exact U")
    return u, sign


def build_triples(old_results, protocol):
    rows = old_results.get("feature_rows")
    expected_ids = protocol["cohort"]["record_ids_in_source_order"]
    if not isinstance(rows, list) or len(rows) != 160:
        raise ValueError("inherited feature_rows count must be 160")
    feature_map = {}
    record_meta = {}
    for row in rows:
        rid = str(row["record_id"])
        gap = row["gap_cycles"]
        neuron = row["neuron"]
        if rid not in expected_ids or gap not in GAPS or neuron not in NEURONS:
            raise ValueError("unexpected feature-row key")
        key = (rid, neuron, gap)
        if key in feature_map:
            raise ValueError(f"duplicate feature row {key}")
        feature_map[key] = row
        metadata = (str(row["animal"]), row["anesthesia"])
        if rid in record_meta and record_meta[rid] != metadata:
            raise ValueError(f"record metadata changed across feature rows: {rid}")
        record_meta[rid] = metadata
        validate_component(row, "past_U_exact", "past_U_value", "past_sign", f"{key}/past")
        validate_component(row, "future_U_exact", "future_U_value", "future_sign", f"{key}/future")
    if len(feature_map) != len(expected_ids) * len(NEURONS) * len(GAPS):
        raise ValueError("inherited feature-row key grid is incomplete")
    if list(dict.fromkeys(str(row["record_id"]) for row in rows)) != expected_ids:
        raise ValueError("inherited record order differs from the frozen source order")
    triples = []
    for rid in expected_ids:
        for neuron in NEURONS:
            old_s1 = feature_map[(rid, neuron, 1)]
            old_s0 = feature_map[(rid, neuron, 5)]
            for field in ("future_frame_bounds", "future_cycle_finite_counts", "future_U_exact", "future_sign"):
                if old_s0[field] != old_s1[field]:
                    raise ValueError(f"shared S2 field differs across gaps: {rid}/{neuron}/{field}")
            states = {
                "S0": old_s0["past_sign"],
                "S1": old_s1["past_sign"],
                "S2": old_s0["future_sign"],
            }
            reasons = []
            if states["S0"] is None:
                reasons.append("S0_" + old_s0["status"])
            if states["S1"] is None:
                reasons.append("S1_" + old_s1["status"])
            if states["S2"] is None:
                reasons.append("S2_" + old_s0["status"])
            animal, anesthesia = record_meta[rid]
            triples.append({
                "triple_id": f"{rid}:{neuron}", "record_id": rid, "animal": animal,
                "anesthesia": anesthesia, "neuron": neuron,
                "feature_row_ids": {"S0": old_s0["feature_row_id"], "S1": old_s1["feature_row_id"],
                                    "S2_gap1": old_s1["feature_row_id"], "S2_gap5": old_s0["feature_row_id"]},
                "status": "supported" if not reasons else "unsupported",
                "reasons": reasons, "states": states,
                "exact_U": {"S0": old_s0["past_U_exact"], "S1": old_s1["past_U_exact"], "S2": old_s0["future_U_exact"]},
            })
    return triples, record_meta


def cohort_units(record_ids, record_meta, expected_denominators):
    records_by_unit = defaultdict(list)
    animals_by_an = defaultdict(list)
    all_record_ids_by_animal = defaultdict(list)
    for rid in record_ids:
        animal, anesthesia = record_meta[rid]
        unit = (animal, anesthesia)
        records_by_unit[unit].append(rid)
        if animal not in animals_by_an[anesthesia]:
            animals_by_an[anesthesia].append(animal)
        all_record_ids_by_animal[animal].append(rid)
    for anesthesia, expected in ((0, expected_denominators["AN0"]), (1, expected_denominators["AN1"])):
        if len(animals_by_an[anesthesia]) != expected:
            raise ValueError(f"AN{anesthesia} animal denominator mismatch")
    if len(records_by_unit) != 19 or len(all_record_ids_by_animal) != 17:
        raise ValueError("inherited animal/AN cohort dimensions mismatch")
    units = []
    for anesthesia in (0, 1):
        for animal in animals_by_an[anesthesia]:
            for neuron in NEURONS:
                units.append({
                    "unit_id": f"{animal}:AN{anesthesia}:{neuron}",
                    "animal": animal, "anesthesia": anesthesia, "neuron": neuron,
                    "expected_record_ids": list(records_by_unit[(animal, anesthesia)]),
                })
    if len(units) != 76:
        raise ValueError("fixed target unit slot count mismatch")
    return units, records_by_unit, animals_by_an, all_record_ids_by_animal


@dataclass
class Matrix:
    rows: list
    statuses: list
    reasons: list


def undefined_matrix(status, reason):
    return Matrix([None, None, None], [status] * 3, [[reason] for _ in CLASSES])


def matrix_from_rows(rows, zero_reason="zero conditioning mass"):
    statuses, reasons = [], []
    for row in rows:
        if row is None:
            statuses.append("undefined_zero_conditioning_mass")
            reasons.append([zero_reason])
        else:
            statuses.append("defined")
            reasons.append([])
    return Matrix(rows, statuses, reasons)


def matrix_json(matrix):
    return [
        {"state": state, "status": matrix.statuses[index], "reasons": matrix.reasons[index],
         "probabilities": class_map(matrix.rows[index])}
        for index, state in enumerate(CLASSES)
    ]


def compose(left, right):
    rows, statuses, reasons = [], [], []
    for i, state in enumerate(CLASSES):
        left_row = left.rows[i]
        if left_row is None:
            rows.append(None)
            statuses.append("undefined_input_row")
            reasons.append([f"left_row_{state}_{left.statuses[i]}"])
            continue
        result = [Fraction(0) for _ in CLASSES]
        missing = []
        for j, path_mass in enumerate(left_row):
            if path_mass == 0:
                continue
            if right.rows[j] is None:
                missing.append(f"positive_path_{state}_to_{CLASSES[j]}_right_{right.statuses[j]}")
                continue
            for k, probability in enumerate(right.rows[j]):
                result[k] += path_mass * probability
        if missing:
            rows.append(None)
            statuses.append("undefined_path")
            reasons.append(missing)
        else:
            if sum(result) != 1:
                raise ValueError("composed defined row does not sum to one")
            rows.append(tuple(result))
            statuses.append("defined")
            reasons.append([])
    return Matrix(rows, statuses, reasons)


def marginal_from_joint(joint):
    q0 = tuple(sum(joint[i][j][k] for j in range(3) for k in range(3)) for i in range(3))
    q1 = tuple(sum(joint[i][j][k] for i in range(3) for k in range(3)) for j in range(3))
    q2 = tuple(sum(joint[i][j][k] for i in range(3) for j in range(3)) for k in range(3))
    return q0, q1, q2


def kernels_from_joint(joint):
    rows01, rows12, rows02 = [], [], []
    for i in range(3):
        denominator = sum(joint[i][j][k] for j in range(3) for k in range(3))
        rows01.append(None if denominator == 0 else tuple(sum(joint[i][j][k] for k in range(3)) / denominator for j in range(3)))
        rows02.append(None if denominator == 0 else tuple(sum(joint[i][j][k] for j in range(3)) / denominator for k in range(3)))
    for j in range(3):
        denominator = sum(joint[i][j][k] for i in range(3) for k in range(3))
        rows12.append(None if denominator == 0 else tuple(sum(joint[i][j][k] for i in range(3)) / denominator for k in range(3)))
    return matrix_from_rows(rows01), matrix_from_rows(rows12), matrix_from_rows(rows02)


def apply_distribution(distribution, matrix):
    result = [Fraction(0) for _ in CLASSES]
    for i, mass in enumerate(distribution):
        if mass == 0:
            continue
        row = matrix.rows[i]
        if row is None:
            raise ValueError("positive marginal mass reaches an undefined matrix row")
        for k, probability in enumerate(row):
            result[k] += mass * probability
    return tuple(result)


def total_variation(left, right):
    return sum(abs(a - b) for a, b in zip(left, right)) / 2


def source_tv_json(named_matrices, computed):
    comparisons = {
        "time_transport": (named_matrices["K01"], named_matrices["K12"]),
        "stage_composition": (named_matrices["stage_composed"], named_matrices["K02"]),
        "late_square": (named_matrices["late_squared"], named_matrices["K02"]),
    }
    output = {}
    for name, (left, right) in comparisons.items():
        rows = []
        for index, state in enumerate(CLASSES):
            if not computed:
                status, reasons, value = "not_computed_smoke", [], None
            elif left.rows[index] is None or right.rows[index] is None:
                status = "undefined_row"
                reasons = [f"left:{left.statuses[index]}", f"right:{right.statuses[index]}"]
                value = None
            else:
                status, reasons = "defined", []
                value = rational(total_variation(left.rows[index], right.rows[index]))
            rows.append({"state": state, "status": status, "reasons": reasons, "tv": value})
        output[name] = rows
    return output


def marginal_identity(q0, q2, k01, k12, k02, computed):
    if not computed:
        return {"status": "not_computed_smoke", "q0_K01_K12": None, "q0_K02": None,
                "q2": None, "first_exact_match": None, "second_exact_match": None,
                "interpretation": "Automatic same-source-weight marginal identity, not a Markov-consistency finding."}
    if q0 is None:
        return {"status": "no_source_donors", "q0_K01_K12": None, "q0_K02": None,
                "q2": None, "first_exact_match": None, "second_exact_match": None,
                "interpretation": "Automatic same-source-weight marginal identity, not a Markov-consistency finding."}
    composed_marginal = apply_distribution(apply_distribution(q0, k01), k12)
    direct_marginal = apply_distribution(q0, k02)
    first = composed_marginal == q2
    second = direct_marginal == q2
    if not first or not second:
        raise ValueError("same-source weighted marginal identity failed")
    return {"status": "verified_by_construction", "q0_K01_K12": class_map(composed_marginal),
            "q0_K02": class_map(direct_marginal), "q2": class_map(q2),
            "first_exact_match": first, "second_exact_match": second,
            "interpretation": "Automatic same-source-weight marginal identity, not a Markov-consistency finding."}


def tv_row(left, right, state):
    index = CLASSES.index(state)
    if left.rows[index] is None or right.rows[index] is None:
        return {"query_state": state, "status": "undefined_forecast_row",
                "reasons": [f"left:{left.statuses[index]}", f"right:{right.statuses[index]}"], "tv": None}
    return {"query_state": state, "status": "defined", "reasons": [],
            "tv": rational(total_variation(left.rows[index], right.rows[index]))}


def build_source_fold(unit, requested, triples_by_key, records_by_unit, animals_by_an, all_record_ids_by_animal):
    animal = unit["animal"]
    anesthesia = unit["anesthesia"]
    neuron = unit["neuron"]
    expected = unit["expected_record_ids"]
    heldout = all_record_ids_by_animal[animal]
    empty = undefined_matrix("not_requested_smoke", "target unit not requested in smoke")
    empty_kernels = {"K01": empty, "K12": empty, "K02": empty}
    empty_composed = {"stage_composed": empty, "late_squared": empty}
    if not requested:
        fold = {
            "fold_id": unit["unit_id"], "animal": animal, "anesthesia": anesthesia, "neuron": neuron,
            "requested": False, "status": "not_requested_smoke", "expected_record_ids": expected,
            "heldout_record_ids_across_AN": heldout, "candidate_source_animals": [], "eligible_source_animals": [],
            "excluded_source_animals": [], "source_contributions": [], "source_joint_cells": [],
            "n_eligible_source_animals": 0, "n_source_records": 0,
            "source_future_supported_class_count": None, "source_future_supported_classes": [],
            "source_future_singleton": None,
            "source_marginals": {"q0": None, "q1": None, "q2": None},
            "kernels": {key: matrix_json(value) for key, value in empty_kernels.items()},
            "composed_kernels": {key: matrix_json(value) for key, value in empty_composed.items()},
            "automatic_marginal_identity": marginal_identity(None, None, None, None, None, False),
            "source_row_tv": source_tv_json({**empty_kernels, **empty_composed}, False),
        }
        return fold, None, None
    candidates = [candidate for candidate in animals_by_an[anesthesia] if candidate != animal]
    eligible, excluded = [], []
    for candidate in candidates:
        donor_records = records_by_unit[(candidate, anesthesia)]
        failures = []
        for record_id in donor_records:
            triple = triples_by_key[(record_id, neuron)]
            if triple["status"] != "supported":
                failures.append({"record_id": record_id, "reasons": list(triple["reasons"])})
        if failures:
            excluded.append({"animal": candidate, "failures": failures})
        else:
            eligible.append(candidate)
    joint = [[[Fraction(0) for _ in CLASSES] for _ in CLASSES] for _ in CLASSES]
    contributions = []
    donor_count = len(eligible)
    if donor_count:
        for donor in eligible:
            donor_records = records_by_unit[(donor, anesthesia)]
            weight = Fraction(1, donor_count * len(donor_records))
            for record_id in donor_records:
                triple = triples_by_key[(record_id, neuron)]
                states = [triple["states"][key] for key in ("S0", "S1", "S2")]
                i, j, k = (CLASSES.index(state) for state in states)
                joint[i][j][k] += weight
                contributions.append({"record_id": record_id, "animal": donor,
                                      "weight": rational(weight), "states": states})
        if sum(sum(sum(row) for row in plane) for plane in joint) != 1:
            raise ValueError("source triple joint mass does not sum to one")
        q0, q1, q2 = marginal_from_joint(joint)
        k01, k12, k02 = kernels_from_joint(joint)
        stage_composed = compose(k01, k12)
        late_squared = compose(k12, k12)
        source_cells = [
            {"S0": s0, "S1": s1, "S2": s2, "mass": rational(joint[i][j][k])}
            for i, s0 in enumerate(CLASSES)
            for j, s1 in enumerate(CLASSES)
            for k, s2 in enumerate(CLASSES)
        ]
        identity = marginal_identity(q0, q2, k01, k12, k02, True)
        fold_status = "computed"
        marginals = {"q0": class_map(q0), "q1": class_map(q1), "q2": class_map(q2)}
        source_future_classes = [state for state, mass in zip(CLASSES, q2) if mass > 0]
    else:
        q0 = q1 = q2 = None
        k01 = k12 = k02 = undefined_matrix("no_source_donors", "no eligible complete source animals")
        stage_composed = late_squared = undefined_matrix("no_source_donors", "no eligible complete source animals")
        source_cells = []
        identity = marginal_identity(None, None, None, None, None, True)
        fold_status = "no_source_donors"
        marginals = {"q0": None, "q1": None, "q2": None}
        source_future_classes = []
    named = {"K01": k01, "K12": k12, "K02": k02,
             "stage_composed": stage_composed, "late_squared": late_squared}
    fold = {
        "fold_id": unit["unit_id"], "animal": animal, "anesthesia": anesthesia, "neuron": neuron,
        "requested": True, "status": fold_status, "expected_record_ids": expected,
        "heldout_record_ids_across_AN": heldout, "candidate_source_animals": candidates,
        "eligible_source_animals": eligible, "excluded_source_animals": excluded,
        "source_contributions": contributions, "source_joint_cells": source_cells,
        "n_eligible_source_animals": donor_count, "n_source_records": len(contributions),
        "source_future_supported_class_count": len(source_future_classes),
        "source_future_supported_classes": source_future_classes,
        "source_future_singleton": (len(source_future_classes) == 1 if donor_count else None),
        "source_marginals": marginals,
        "kernels": {"K01": matrix_json(k01), "K12": matrix_json(k12), "K02": matrix_json(k02)},
        "composed_kernels": {"stage_composed": matrix_json(stage_composed), "late_squared": matrix_json(late_squared)},
        "automatic_marginal_identity": identity,
        "source_row_tv": source_tv_json(named, True),
    }
    return fold, named, (q0, q1, q2)


def distribution_for(matrix, state):
    if state is None:
        return "unsupported_target", None
    index = CLASSES.index(state)
    if matrix.rows[index] is None:
        row_status = matrix.statuses[index]
        if row_status == "undefined_zero_conditioning_mass":
            return "undefined_source_category", None
        if row_status == "undefined_path":
            return "undefined_path", None
        if row_status == "undefined_input_row":
            return "undefined_source_category", None
        if row_status == "no_source_donors":
            return "undefined_source_prior", None
        return "undefined_kernel_row", None
    return "defined", matrix.rows[index]


def score_brier(probabilities, target_state):
    target_index = CLASSES.index(target_state)
    return sum((probability - int(index == target_index)) ** 2
               for index, probability in enumerate(probabilities))


def record_forecasts(triple, named_matrices, marginals, requested):
    if not requested:
        return {name: {"status": "not_requested_smoke", "probabilities": None,
                       "target_state": None, "brier": None} for name in FORECAST_NAMES}
    if triple["status"] != "supported":
        return {name: {"status": "unsupported_target", "probabilities": None,
                       "target_state": triple["states"]["S1" if name in ("early_direct", "middle_prior") else "S2"],
                       "brier": None} for name in FORECAST_NAMES}
    states = triple["states"]
    definitions = {
        "early_direct": (named_matrices["K01"], states["S0"], None, "S1"),
        "middle_prior": (None, None, marginals[1], "S1"),
        "late_direct": (named_matrices["K12"], states["S1"], None, "S2"),
        "future_prior": (None, None, marginals[2], "S2"),
        "early_on_late": (named_matrices["K01"], states["S1"], None, "S2"),
        "long_direct": (named_matrices["K02"], states["S0"], None, "S2"),
        "stage_composed": (named_matrices["stage_composed"], states["S0"], None, "S2"),
        "late_squared": (named_matrices["late_squared"], states["S0"], None, "S2"),
    }
    output = {}
    for name, (matrix, query_state, prior, target_key) in definitions.items():
        target = states[target_key]
        if matrix is None:
            status = "defined" if prior is not None else "undefined_source_prior"
            probabilities = prior
        else:
            status, probabilities = distribution_for(matrix, query_state)
        output[name] = {
            "status": status,
            "probabilities": class_map(probabilities),
            "target_state": target,
            "brier": rational(score_brier(probabilities, target)) if status == "defined" else None,
        }
    return output


def make_target_tv(triple, named_matrices, requested):
    if not requested:
        return {name: {"query_state": None, "status": "not_requested_smoke", "reasons": [], "tv": None}
                for name in ("time_transport", "stage_composition", "late_square")}
    if triple["status"] != "supported":
        return {name: {"query_state": None, "status": "unsupported_target", "reasons": list(triple["reasons"]), "tv": None}
                for name in ("time_transport", "stage_composition", "late_square")}
    states = triple["states"]
    return {
        "time_transport": tv_row(named_matrices["K01"], named_matrices["K12"], states["S1"]),
        "stage_composition": tv_row(named_matrices["stage_composed"], named_matrices["K02"], states["S0"]),
        "late_square": tv_row(named_matrices["late_squared"], named_matrices["K02"], states["S0"]),
    }


def summarize_unit(unit, record_rows_by_key, requested):
    ids = unit["expected_record_ids"]
    neuron = unit["neuron"]
    records = [record_rows_by_key[(rid, neuron)] for rid in ids]
    supported = all(record["target_status"] == "supported" for record in records)
    status = "not_requested_smoke" if not requested else ("supported" if supported else "unsupported_expected_repeat")
    forecast_scores = {}
    for name in FORECAST_NAMES:
        if not requested:
            forecast_scores[name] = {"status": "not_requested_smoke", "score_mean": None}
            continue
        values = [record["forecasts"][name]["brier"] for record in records]
        if not supported:
            forecast_scores[name] = {"status": "unsupported_target_repeat", "score_mean": None}
        elif any(value is None for value in values):
            forecast_scores[name] = {"status": "undefined_forecast", "score_mean": None}
        else:
            forecast_scores[name] = {"status": "defined", "score_mean": rational(sum(Fraction(value["exact"]) for value in values) / len(values))}
    contrasts = {}
    for name, (left_name, right_name, _target, _primary) in CONTRASTS.items():
        if not requested:
            contrasts[name] = {"status": "not_requested_smoke", "left_score_mean": None,
                               "right_score_mean": None, "delta_mean": None, "tv_mean": None}
            continue
        if not supported:
            contrasts[name] = {"status": "unsupported_target_repeat", "left_score_mean": None,
                               "right_score_mean": None, "delta_mean": None, "tv_mean": None}
            continue
        left = [record["forecasts"][left_name]["brier"] for record in records]
        right = [record["forecasts"][right_name]["brier"] for record in records]
        if any(value is None for value in left + right):
            contrasts[name] = {"status": "undefined_forecast", "left_score_mean": None,
                               "right_score_mean": None, "delta_mean": None, "tv_mean": None}
            continue
        left_values = [Fraction(value["exact"]) for value in left]
        right_values = [Fraction(value["exact"]) for value in right]
        delta_by_record = [a - b for a, b in zip(left_values, right_values)]
        tv_name = name if name in ("time_transport", "stage_composition", "late_square") else None
        tv_values = [record["target_query_tv"][tv_name]["tv"] for record in records] if tv_name else []
        if tv_name and any(value is None for value in tv_values):
            raise ValueError("paired contrast has missing target TV")
        contrasts[name] = {
            "status": "paired",
            "left_score_mean": rational(sum(left_values) / len(left_values)),
            "right_score_mean": rational(sum(right_values) / len(right_values)),
            "delta_mean": rational(sum(delta_by_record) / len(delta_by_record)),
            "tv_mean": rational(sum(Fraction(value["exact"]) for value in tv_values) / len(tv_values)) if tv_name else None,
        }
    return {
        "unit_id": unit["unit_id"], "animal": unit["animal"], "anesthesia": unit["anesthesia"],
        "neuron": unit["neuron"], "requested": requested,
        "expected_record_ids": ids, "n_expected_repeats": len(ids), "status": status,
        "forecast_scores": forecast_scores, "contrasts": contrasts,
    }


def target_endpoint_assessment(anesthesia, neuron, units, triples):
    requested_units = [unit for unit in units if unit["requested"]]
    requested_animals = {unit["animal"] for unit in requested_units}
    requested_rows = [row for row in triples
                      if row["anesthesia"] == anesthesia and row["neuron"] == neuron
                      and row["animal"] in requested_animals]
    fixed_rows = [row for row in triples
                  if row["anesthesia"] == anesthesia and row["neuron"] == neuron]
    s2_values = [row["states"]["S2"] for row in requested_rows if row["states"]["S2"] is not None]
    s2_counts = Counter(s2_values)
    requested_coverage = bool(requested_rows) and len(s2_values) == len(requested_rows)
    requested_constant = (len(s2_counts) == 1) if requested_coverage else None

    domain_units = [unit for unit in requested_units if unit["status"] == "supported"]
    domain_unit_ids = [unit["unit_id"] for unit in domain_units]
    domain_record_ids = [record_id for unit in domain_units for record_id in unit["expected_record_ids"]]
    row_by_id = {row["record_id"]: row for row in fixed_rows}
    domain_rows = [row_by_id[record_id] for record_id in domain_record_ids]
    domain_s2 = [row["states"]["S2"] for row in domain_rows if row["states"]["S2"] is not None]
    domain_s2_counts = Counter(domain_s2)
    domain_coverage = bool(domain_rows) and len(domain_s2) == len(domain_rows)
    domain_constant = (len(domain_s2_counts) == 1) if domain_coverage else None
    prior_defined = [unit for unit in domain_units
                     if unit["forecast_scores"]["future_prior"]["status"] == "defined"]
    prior_values = [Fraction(unit["forecast_scores"]["future_prior"]["score_mean"]["exact"])
                    for unit in prior_defined]
    prior_defined_n = len(prior_defined)
    all_domain_prior_defined = bool(domain_units) and prior_defined_n == len(domain_units)
    all_defined_prior_zero = bool(prior_values) and all(value == 0 for value in prior_values)
    observed = bool(domain_units) and domain_coverage and domain_constant is True and all_domain_prior_defined and all_defined_prior_zero
    if observed:
        classification = "observed_late_ceiling"
    elif not domain_units:
        classification = "unknown_no_complete_supported_target_units"
    elif not all_domain_prior_defined:
        classification = "unknown_future_prior_undefined_within_domain"
    elif not domain_coverage:
        classification = "unknown_incomplete_S2_within_domain"
    elif domain_constant is not True:
        classification = "not_constant_endpoint"
    else:
        classification = "not_zero_prior_loss"
    unsupported_units = [unit["unit_id"] for unit in requested_units if unit["status"] != "supported"]
    not_requested_units = [unit["unit_id"] for unit in units if not unit["requested"]]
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
        "complete_supported_target_unit_ids": domain_unit_ids,
        "unsupported_target_unit_ids": unsupported_units,
        "not_requested_unit_ids": not_requested_units,
        "diagnostic_domain_record_n": len(domain_rows),
        "diagnostic_domain_record_ids": domain_record_ids,
        "diagnostic_domain_s2_class_counts": {str(state): domain_s2_counts.get(state, 0) for state in CLASSES},
        "diagnostic_domain_s2_coverage_complete": domain_coverage,
        "diagnostic_domain_s2_constant": domain_constant,
        "future_prior_defined_unit_n": prior_defined_n,
        "future_prior_defined_unit_ids": [unit["unit_id"] for unit in prior_defined],
        "future_prior_undefined_unit_ids": [unit["unit_id"] for unit in domain_units
                                             if unit["forecast_scores"]["future_prior"]["status"] != "defined"],
        "all_domain_future_prior_losses_defined": all_domain_prior_defined,
        "all_defined_future_prior_losses_zero": all_defined_prior_zero,
        "observed_late_ceiling": observed,
        "classification_status": classification,
    }


def summarize_stratum(anesthesia, neuron, units, expected_n, triples):
    requested_units = [unit for unit in units if unit["requested"]]
    unit_status_counts = Counter(unit["status"] for unit in units)
    forecast_status_counts = {
        name: dict(Counter(unit["forecast_scores"][name]["status"] for unit in units))
        for name in FORECAST_NAMES
    }
    forecast_score_summaries = {}
    for name in FORECAST_NAMES:
        defined = [unit for unit in requested_units if unit["forecast_scores"][name]["status"] == "defined"]
        values = [Fraction(unit["forecast_scores"][name]["score_mean"]["exact"]) for unit in defined]
        forecast_score_summaries[name] = {
            "expected_animal_n": expected_n, "requested_animal_n": len(requested_units),
            "defined_n": len(defined), "defined_unit_ids": [unit["unit_id"] for unit in defined],
            "status_counts": dict(forecast_status_counts[name]),
            "defined_unit_score_summary": metric_summary(values),
        }
    contrast_summaries = {}
    for name, (_left_name, _right_name, _target, primary) in CONTRASTS.items():
        status_counts = Counter(unit["contrasts"][name]["status"] for unit in units)
        paired = [unit["contrasts"][name] for unit in requested_units
                  if unit["contrasts"][name]["status"] == "paired"]
        deltas = [Fraction(item["delta_mean"]["exact"]) for item in paired]
        left_scores = [Fraction(item["left_score_mean"]["exact"]) for item in paired]
        right_scores = [Fraction(item["right_score_mean"]["exact"]) for item in paired]
        tvs = [Fraction(item["tv_mean"]["exact"]) for item in paired if item["tv_mean"] is not None]
        contrast_summaries[name] = {
            "primary": primary, "expected_animal_n": expected_n,
            "requested_animal_n": len(requested_units), "paired_n": len(paired),
            "status_counts": dict(status_counts), "paired_delta": metric_summary(deltas),
            "paired_left_score": metric_summary(left_scores),
            "paired_right_score": metric_summary(right_scores),
            "paired_tv": metric_summary(tvs), "delta_sign_counts": sign_counts(deltas),
        }
    return {
        "anesthesia": anesthesia, "neuron": neuron, "expected_animal_n": expected_n,
        "requested_animal_n": len(requested_units), "unit_status_counts": dict(unit_status_counts),
        "forecast_status_counts": forecast_status_counts,
        "forecast_score_summaries": forecast_score_summaries,
        "target_endpoint_assessment": target_endpoint_assessment(anesthesia, neuron, units, triples),
        "contrast_summaries": contrast_summaries,
    }


def run_scored_phase(phase, go):
    protocol = load_protocol()
    receipt = check_scored_gate(protocol, phase, go)
    output_path = protocol["execution"]["output_paths"][phase]
    destination = ROOT / output_path
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    input_spec = protocol["input_artifacts"]["direction_results"]
    old_results = read_json(input_spec["path"])
    verify_inherited_receipts(protocol, old_results)
    triples, record_meta = build_triples(old_results, protocol)
    record_ids = protocol["cohort"]["record_ids_in_source_order"]
    expected_denoms = protocol["cohort"]["fixed_animal_an_denominators"]
    units, records_by_unit, animals_by_an, all_record_ids_by_animal = cohort_units(record_ids, record_meta, expected_denoms)
    triples_by_key = {(row["record_id"], row["neuron"]): row for row in triples}
    smoke_animals = set(protocol["cohort"]["smoke_target_animals"])
    requested_animals = smoke_animals if phase == "smoke" else {unit["animal"] for unit in units}
    folds, fold_runtime = [], {}
    for unit in units:
        requested = unit["animal"] in requested_animals
        result = build_source_fold(unit, requested, triples_by_key, records_by_unit, animals_by_an, all_record_ids_by_animal)
        fold = result[0]
        folds.append(fold)
        if requested:
            fold_runtime[unit["unit_id"]] = (result[1], result[2])
    record_rows, record_rows_by_key = [], {}
    for triple in triples:
        unit_id = f"{triple['animal']}:AN{triple['anesthesia']}:{triple['neuron']}"
        requested = triple["animal"] in requested_animals
        if requested:
            named_matrices, marginals = fold_runtime[unit_id]
            forecasts = record_forecasts(triple, named_matrices, marginals, True)
            target_tv = make_target_tv(triple, named_matrices, True)
            target_status = triple["status"]
        else:
            forecasts = record_forecasts(triple, {}, (None, None, None), False)
            target_tv = make_target_tv(triple, {}, False)
            target_status = "not_requested_smoke"
        row = {
            "triple_id": triple["triple_id"], "record_id": triple["record_id"],
            "animal": triple["animal"], "anesthesia": triple["anesthesia"],
            "neuron": triple["neuron"], "requested": requested,
            "target_status": target_status, "states": triple["states"],
            "forecasts": forecasts, "target_query_tv": target_tv,
        }
        record_rows.append(row)
        record_rows_by_key[(triple["record_id"], triple["neuron"])] = row
    unit_rows = []
    for unit in units:
        requested = unit["animal"] in requested_animals
        unit_rows.append(summarize_unit(unit, record_rows_by_key, requested))
    stratum_summaries = []
    for anesthesia, expected_n in ((0, expected_denoms["AN0"]), (1, expected_denoms["AN1"])):
        for neuron in NEURONS:
            stratum_units = [unit for unit in unit_rows if unit["anesthesia"] == anesthesia and unit["neuron"] == neuron]
            stratum_summaries.append(summarize_stratum(anesthesia, neuron, stratum_units, expected_n, triples))
    bundle = receipt["code_bundle_sha256"]
    output = {
        "schema": "toyoshima_direction_consistency_results_v1",
        "status": "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
        "phase": phase, "explicit_go": True,
        "provenance": {
            "protocol_path": PROTOCOL_PATH, "protocol_sha256": sha256(PROTOCOL_PATH),
            "schema_path": SCHEMA_PATH, "schema_sha256": sha256(SCHEMA_PATH),
            "card_path": CARD_PATH, "card_sha256": sha256(CARD_PATH),
            "code_sha256": bundle["run_experiment.py"], "tests_sha256": bundle["test_experiment.py"],
            "input_receipt_path": RECEIPT_PATH, "input_receipt_sha256": sha256(RECEIPT_PATH),
            "input_artifacts": [
                {"name": name, "path": receipt["input_artifacts"][name]["path"],
                 "sha256": receipt["input_artifacts"][name]["sha256"]}
                for name in INPUT_NAMES
            ],
        },
        "execution": {
            "phase": phase, "scope_label": "PARTIAL_SMOKE" if phase == "smoke" else "FULL_FIXED_COHORT",
            "requested_target_animals": sorted(requested_animals, key=int),
            "cohort_record_count": 20, "cohort_animal_count": 17, "cohort_animal_an_count": 19,
            "requested_target_record_count": len({row["record_id"] for row in record_rows if row["requested"]}),
            "requested_record_neuron_count": sum(row["requested"] for row in record_rows),
            "not_requested_record_neuron_count": sum(not row["requested"] for row in record_rows),
            "source_pool_complete": True, "fixed_record_neuron_slots": 80,
            "fixed_animal_stratum_slots": 76,
            "requested_unit_count": sum(row["requested"] for row in unit_rows),
            "not_requested_unit_count": sum(not row["requested"] for row in unit_rows),
            "requested_source_fold_count": sum(row["requested"] for row in folds),
            "computed_source_fold_count": sum(row["status"] == "computed" for row in folds),
            "no_source_donor_fold_count": sum(row["status"] == "no_source_donors" for row in folds),
            "not_requested_source_fold_count": sum(row["status"] == "not_requested_smoke" for row in folds),
            "stratum_count": 8, "primary_contrast_count": 3,
            "secondary_anchor_count": 3, "no_new_Y_read": True,
            "scope_note": "Retrospective held-out analysis of inherited audited direction feature rows; no raw Y or external data were read.",
        },
        "triple_rows": triples, "source_folds": folds,
        "record_rows": record_rows, "unit_rows": unit_rows,
        "stratum_summaries": stratum_summaries,
    }
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the frozen Toyoshima direction-consistency analysis.")
    parser.add_argument("--phase", required=True, choices=("freeze", "smoke", "full"))
    parser.add_argument("--reviewed", action="store_true", help="attest independent review is complete before final receipt creation")
    parser.add_argument("--go", action="store_true", help="explicit authorization for a scored phase")
    args = parser.parse_args(argv)
    if args.phase == "freeze":
        receipt = freeze_receipt(args.reviewed)
        print(json.dumps({"status": receipt["status"], "receipt": RECEIPT_PATH}, ensure_ascii=False))
    else:
        output = run_scored_phase(args.phase, args.go)
        print(json.dumps({"status": output["status"], "phase": output["phase"],
                          "triple_rows": len(output["triple_rows"]), "unit_rows": len(output["unit_rows"]),
                          "strata": len(output["stratum_summaries"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()

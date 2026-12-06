#!/usr/bin/env python3
"""Compare the frozen independent Card 2 reference to producer JSON artifacts.

This comparator joins and numerically compares serialized results only. It
performs no data fit, CV, lambda selection, or scientific inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments/toyoshima_operator_transport_round"
REVIEW = ROUND / "review"
REF_PATH = REVIEW / "card2_reference.json"
OUTPUT_PATH = REVIEW / "card2_comparison.json"
DESIGN_PATH = ROUND / "DESIGN.zh-CN.md"
PROTOCOL_PATH = ROUND / "protocol.json"
CACHE_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json"
PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
C3_PATH = ROOT / "experiments/toyoshima_temporal_order_round/card3_results.json"
ABS_TOL = 3e-10
REL_TOL = 1e-10
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
MODELS = ("C", "G", "S", "R", "P", "source_mean")
CONTRASTS = ("G_minus_C", "S_minus_G", "R_minus_G", "R_minus_S")
FIELDS = MODELS + CONTRASTS
SMOKE_ANIMALS = {"1", "15", "17", "23"}
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
EXPECTED_PINS = {
    "design": "8e643f7a1199f385f74463f0bef114fccf41d45cd26acb04a657a8341c89c294",
    "protocol": "ff14165cc6405847f0ded321f0d53ddb1c1c912459dd4ca877a1e5a277ad7f53",
    "preflight": "a0f11607801c9503934fb0ee06435c789069805079af406f1c011f6261066c1f",
    "preflight_script": "13cfb2f6b4fbf4e79b1cfe4eea75f3c63c00c35aa392d533ce3d6be0d8e04020",
    "cache": "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    "source_plan": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
    "accepted_source_C": "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    "accepted_source_protocol": "dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb",
    "temporal_protocol": "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
    "accepted_triple_C": "bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605",
}
PROTOCOL_PINS = {
    "accepted_state_round_card3_results": EXPECTED_PINS["accepted_source_C"],
    "accepted_state_round_protocol": EXPECTED_PINS["accepted_source_protocol"],
    "frozen_state_cache": EXPECTED_PINS["cache"],
    "reused_temporal_order_protocol": EXPECTED_PINS["temporal_protocol"],
    "reused_triple_mask_card3_results": EXPECTED_PINS["accepted_triple_C"],
    "source_plan": EXPECTED_PINS["source_plan"],
}


class Audit:
    def __init__(self, scope: str) -> None:
        self.scope = scope
        self.numeric_count = 0
        self.exact_count = 0
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.worst_path: str | None = None
        self.failure_count = 0
        self.failures: list[dict[str, Any]] = []
        self.counts: Counter[str] = Counter()

    def exact(self, path: str, expected: Any, observed: Any) -> None:
        self.exact_count += 1
        if expected != observed:
            self.fail(path, expected, observed, "exact_mismatch")

    def number(self, path: str, expected: Any, observed: Any) -> None:
        self.numeric_count += 1
        if expected is None or observed is None:
            self.exact(path, expected, observed)
            return
        try:
            left, right = float(expected), float(observed)
        except (TypeError, ValueError, OverflowError):
            self.exact(path, expected, observed)
            return
        if not math.isfinite(left) or not math.isfinite(right):
            self.fail(path, expected, observed, "nonfinite_numeric")
            return
        difference = abs(left - right)
        relative = difference / max(abs(left), abs(right), 1e-300)
        if difference > self.max_abs:
            self.max_abs = difference
            self.worst_path = path
        self.max_rel = max(self.max_rel, relative)
        if difference > ABS_TOL + REL_TOL * max(abs(left), abs(right)):
            self.fail(path, left, right, "numeric_mismatch", difference, relative)

    def vector(self, path: str, expected: Any, observed: Any) -> None:
        if not isinstance(expected, (list, tuple)) or not isinstance(observed, (list, tuple)):
            self.exact(path, expected, observed)
            return
        self.exact(path + ".length", len(expected), len(observed))
        for index, (left, right) in enumerate(zip(expected, observed)):
            self.number(f"{path}[{index}]", left, right)

    def matrix(self, path: str, expected: Any, observed: Any) -> None:
        if not isinstance(expected, (list, tuple)) or not isinstance(observed, (list, tuple)):
            self.exact(path, expected, observed)
            return
        self.exact(path + ".rows", len(expected), len(observed))
        for index, (left, right) in enumerate(zip(expected, observed)):
            self.vector(f"{path}[{index}]", left, right)

    def fail(self, path: str, expected: Any, observed: Any, reason: str, abs_diff: float | None = None, rel_diff: float | None = None) -> None:
        self.failure_count += 1
        self.counts[reason] += 1
        if len(self.failures) < 40:
            self.failures.append({"path": path, "expected": expected, "observed": observed, "reason": reason, "abs_diff": abs_diff, "rel_diff": rel_diff})

    def summary(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "status": "PASS" if self.failure_count == 0 else "FAIL",
            "numeric_comparisons": self.numeric_count,
            "exact_comparisons": self.exact_count,
            "failure_count": self.failure_count,
            "failure_categories": dict(self.counts),
            "max_abs_diff": self.max_abs,
            "max_relative_diff": self.max_rel,
            "worst_numeric_path": self.worst_path,
            "failures_first_40": self.failures,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def numeric_sort(value: str) -> tuple[int, str]:
    return int(value), value


def lambda_key(value: Any) -> str:
    return repr(float(value))


def as_float_vector(value: Any) -> list[float]:
    return [float(x) for x in value]


def map_rows(rows: list[dict[str, Any]], keys: tuple[str, ...], label: str) -> dict[tuple[str, ...], dict[str, Any]]:
    result: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(str(row[name]) for name in keys)
        if key in result:
            raise RuntimeError(f"duplicate {label} key {key}")
        result[key] = row
    return result


def validate_input_pins(audit: Audit, reference: dict[str, Any]) -> None:
    actual = {
        "design": sha256_file(DESIGN_PATH),
        "protocol": sha256_file(PROTOCOL_PATH),
        "preflight": sha256_file(ROUND / "preflight.json"),
        "preflight_script": sha256_file(ROUND / "preflight.py"),
        "cache": sha256_file(CACHE_PATH),
        "source_plan": sha256_file(PLAN_PATH),
        "accepted_source_C": sha256_file(ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json"),
        "accepted_source_protocol": sha256_file(ROOT / "experiments/toyoshima_predictive_state_round/protocol.json"),
        "temporal_protocol": sha256_file(ROOT / "experiments/toyoshima_temporal_order_round/protocol.json"),
        "accepted_triple_C": sha256_file(C3_PATH),
    }
    for name, expected in EXPECTED_PINS.items():
        audit.exact(f"frozen_input.{name}", expected, actual[name])
    ref_input_keys = {
        "design": "card2_design",
        "protocol": "card2_protocol",
        "preflight": "preflight",
        "preflight_script": "preflight_script",
        "cache": "state_cache",
        "source_plan": "source_plan",
        "accepted_source_C": "accepted_state_card3_results",
        "accepted_source_protocol": "accepted_state_protocol",
        "temporal_protocol": "temporal_order_protocol",
        "accepted_triple_C": "accepted_triple_C_results",
    }
    for name, ref_key in ref_input_keys.items():
        audit.exact(f"reference_input.{name}", actual[name], reference["input_hashes"][ref_key]["sha256"])
    protocol = read_json(PROTOCOL_PATH)
    for key, value in PROTOCOL_PINS.items():
        audit.exact(f"frozen_protocol_pin.{key}", value, protocol["pinned_inputs"][key]["sha256"])
    audit.exact("frozen_protocol.preflight_pin", EXPECTED_PINS["preflight"], protocol["metadata_preflight"]["sha256"])


def check_receipt(audit: Audit, result_path: Path, receipt_path: Path, result: dict[str, Any], expected_phase: str, reference: dict[str, Any]) -> dict[str, Any]:
    receipt = read_json(receipt_path)
    audit.exact(f"receipt.{expected_phase}.status", "success", receipt.get("status"))
    audit.exact(f"receipt.{expected_phase}.exit_status", 0, receipt.get("exit_status"))
    audit.exact(f"receipt.{expected_phase}.phase", expected_phase, receipt.get("phase"))
    audit.exact(f"receipt.{expected_phase}.output_sha256", sha256_file(result_path), receipt.get("output_sha256"))
    audit.exact(f"receipt.{expected_phase}.output", result_path.as_posix(), receipt.get("output"))
    audit.exact(f"receipt.{expected_phase}.design_sha256", EXPECTED_PINS["design"], receipt.get("design_sha256"))
    audit.exact(f"receipt.{expected_phase}.protocol_sha256", EXPECTED_PINS["protocol"], receipt.get("protocol_sha256"))
    audit.exact(f"receipt.{expected_phase}.preflight_sha256", EXPECTED_PINS["preflight"], receipt.get("preflight_sha256"))
    audit.exact(f"receipt.{expected_phase}.preflight_script_sha256", EXPECTED_PINS["preflight_script"], receipt.get("preflight_script_sha256"))
    audit.exact(f"result.{expected_phase}.design_sha256", EXPECTED_PINS["design"], result.get("design_sha256"))
    audit.exact(f"result.{expected_phase}.protocol_sha256", EXPECTED_PINS["protocol"], result.get("protocol_sha256"))
    audit.exact(f"receipt.{expected_phase}.review_status", "PASS_TECHNICAL_REVIEW_ONLY", receipt.get("card1_review_gate", {}).get("review_status"))
    audit.exact(f"receipt.{expected_phase}.review_sha256", "11296e795a9bfbddfc6158b2252200f69ce3211284d60268b04c90c06bc66dd3", receipt.get("card1_review_gate", {}).get("review_sha256_read_at_run"))
    audit.exact(f"receipt.{expected_phase}.review_preflight_sha256", EXPECTED_PINS["preflight"], receipt.get("card1_review_gate", {}).get("preflight_sha256"))
    for key, value in PROTOCOL_PINS.items():
        audit.exact(f"receipt.{expected_phase}.new_protocol_pin.{key}", value, receipt.get("new_protocol_pins", {}).get(key))
    for relative_path, expected_hash in receipt.get("code_pins", {}).items():
        actual_hash = sha256_file(ROOT / relative_path)
        audit.exact(f"receipt.{expected_phase}.code_pin.{relative_path}", expected_hash, actual_hash)
    audit.exact(f"receipt.{expected_phase}.reference_script_sha256", reference["script_sha256"], receipt.get("independent_reference_script_sha256", reference["script_sha256"]))
    audit.exact(f"receipt.{expected_phase}.frozen_slot_count", 76 if expected_phase == "full" else 76, receipt.get("coverage", {}).get("frozen_unit_slots"))
    return receipt


def compare_c3_baseline(audit: Audit, producer: dict[str, Any], reference: dict[str, Any], scope: str) -> None:
    binding = producer.get("accepted_C_binding") or {}
    audit.exact(f"{scope}.C3.path", "experiments/toyoshima_temporal_order_round/card3_results.json", binding.get("path"))
    audit.exact(f"{scope}.C3.sha256", EXPECTED_PINS["accepted_triple_C"], binding.get("sha256"))
    audit.exact(f"{scope}.C3.target_rows", 100, binding.get("target_rows"))
    audit.exact(f"{scope}.C3.source_triples", 757, binding.get("source_triples"))
    audit.exact(f"{scope}.C3.j_distribution", {"1": 65, "2": 29, "3": 3, "4": 3}, binding.get("j_distribution"))
    for name, producer_key in (("max_abs_target_z_diff", "max_abs_target_z_diff"), ("max_abs_C_loss_diff", "max_abs_C_loss_diff"), ("max_abs_persistence_loss_diff", "max_abs_persistence_loss_diff"), ("max_abs_source_mean_loss_diff", "max_abs_source_mean_loss_diff"), ("max_abs_unit_C_diff", "max_abs_unit_C_diff")):
        if producer_key in binding:
            audit.number(f"{scope}.C3.{name}", 0.0, binding[producer_key])
    audit.exact(f"{scope}.C3_reference_hash", EXPECTED_PINS["accepted_triple_C"], reference["input_hashes"]["accepted_triple_C_results"]["sha256"])


def compare_record_slots(audit: Audit, result: dict[str, Any], plan: dict[str, Any], cache: dict[str, Any], phase: str, allowed_animals: set[str] | None) -> dict[str, int]:
    records = {str(record["sample_id"]): record for record in plan["records"]}
    expected_map = plan["cohort"]["expected_record_repeats_by_animal_an"]
    ready = {(str(state["record_id"]), str(state["neuron"])): state for state in cache["states"] if state.get("status") == "ready"}
    expected = {}
    for key, record_ids in expected_map.items():
        animal, an_text = key.split("|")
        if allowed_animals is not None and animal not in allowed_animals:
            continue
        for record_id in record_ids:
            record_id = str(record_id)
            record = records[record_id]
            for neuron in NEURONS:
                state = ready.get((record_id, neuron))
                expected[(record_id, neuron)] = {
                    "animal": animal,
                    "AN": int(an_text),
                    "status": "present" if state is not None else "missing_label",
                    "L": None if state is None else int(state.get("length", 0)) or None,
                }
    observed_rows = result.get("record_slots") or []
    observed = {(str(row["record_id"]), str(row["neuron"])): row for row in observed_rows if row.get("phase_selected", True)}
    audit.exact(f"{phase}.record_slots.count", len(expected), len(observed))
    for key, expected_row in expected.items():
        observed_row = observed.get(key)
        if observed_row is None:
            audit.fail(f"{phase}.record_slots.{key}.missing", expected_row, None, "missing_record_slot")
            continue
        audit.exact(f"{phase}.record_slots.{key}.animal", expected_row["animal"], str(observed_row.get("animal")))
        audit.exact(f"{phase}.record_slots.{key}.AN", expected_row["AN"], int(observed_row.get("AN")))
        audit.exact(f"{phase}.record_slots.{key}.status", expected_row["status"], observed_row.get("status"))
        if expected_row["status"] == "present":
            # The cached full length is validated from the state index below, because the ready-row carries the raw state not L.
            expected_length = len([state for state in cache["states"] if str(state["record_id"]) == key[0] and str(state["neuron"]) == key[1] and state.get("status") == "ready"])
            audit.exact(f"{phase}.record_slots.{key}.L", expected_length, observed_row.get("L"))
    return {"slots": len(observed), "present": sum(1 for row in expected.values() if row["status"] == "present"), "missing_label": sum(1 for row in expected.values() if row["status"] == "missing_label")}


def compare_moments(audit: Audit, scope: str, expected: dict[str, Any], observed: dict[str, Any]) -> None:
    audit.exact(scope + ".status", "ok", observed.get("status"))
    expected_mean = expected.get("mean", expected.get("mean_raw"))
    expected_scale = expected.get("scale", expected.get("scale_raw"))
    audit.vector(scope + ".mean", expected_mean, observed.get("mean"))
    audit.vector(scope + ".scale", expected_scale, observed.get("scale"))
    if "n_blocks" in expected and "n_blocks" in observed:
        audit.exact(scope + ".n_blocks", expected["n_blocks"], observed.get("n_blocks"))


def _record_stats_from_states(states: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    n = len(states)
    mean = [sum(float(row[k]) for row in states) / n for k in range(3)]
    cov = [[sum((float(row[i]) - mean[i]) * (float(row[j]) - mean[j]) for row in states) / (n - 1) for j in range(3)] for i in range(3)]
    return mean, cov


def compare_nuisance(audit: Audit, ref_nuisance: dict[str, Any], prod_nuisance: dict[str, Any], scope: str, full_records: bool = False) -> None:
    norm = ref_nuisance["normalizer_raw"]
    prod_moments = prod_nuisance.get("moments") or {}
    audit.exact(scope + ".nuisance_status", "ok", prod_nuisance.get("status"))
    audit.vector(scope + ".normalizer.mean", norm["mean"], prod_moments.get("mean"))
    audit.vector(scope + ".normalizer.scale", norm["scale"], prod_moments.get("scale"))
    audit.vector(scope + ".mu", ref_nuisance["standardized_record_mean_mu"], prod_nuisance.get("mu"))
    for ref_key, prod_key in (("B_raw_method_of_moments", "B_raw"), ("B_projected", "B"), ("W_within_record_variation_noise", "W"), ("V_record_mean_covariance", "V")):
        audit.matrix(scope + "." + prod_key, ref_nuisance[ref_key], prod_nuisance.get(prod_key))
    audit.number(scope + ".q", ref_nuisance["q_weighted_inverse_length"], prod_nuisance.get("q"))
    observed_record_count = prod_nuisance.get("source_record_count", prod_nuisance.get("records"))
    if observed_record_count is None and prod_nuisance.get("record_ids") is not None:
        observed_record_count = len(prod_nuisance.get("record_ids") or [])
    audit.exact(scope + ".source_record_count", ref_nuisance["source_record_count"], observed_record_count)
    expected_donors = [str(x) for x in ref_nuisance["source_donors"]]
    observed_ra = prod_nuisance.get("R_a") or {}
    audit.exact(scope + ".source_donors", sorted(expected_donors, key=numeric_sort), sorted((str(x) for x in observed_ra), key=numeric_sort))
    ref_records = {(str(item["animal"]), str(item["record_id"])): item for item in ref_nuisance["record_moment_weights"]}
    if full_records and isinstance(prod_nuisance.get("records"), list):
        prod_records = {(str(item["donor"]), str(item["record_id"])): item for item in prod_nuisance["records"]}
        audit.exact(scope + ".record_moment_record_count", len(ref_records), len(prod_records))
        for key, ref_record in ref_records.items():
            prod_record = prod_records.get(key)
            if prod_record is None:
                audit.fail(scope + f".record_moment.{key}.missing", ref_record, None, "missing_record_moment")
                continue
            states_z = prod_record.get("states_z") or []
            mean, cov = _record_stats_from_states(states_z)
            audit.exact(scope + f".record_moment.{key}.n", ref_record["n_states"], len(states_z))
            audit.number(scope + f".record_moment.{key}.weight", ref_record["record_weight"], prod_record.get("weight"))
            audit.vector(scope + f".record_moment.{key}.mean", ref_record["standardized_record_mean"], mean)
            audit.matrix(scope + f".record_moment.{key}.within", ref_record["within_sample_covariance"], cov)
    else:
        record_ids = prod_nuisance.get("record_ids")
        record_weights = prod_nuisance.get("record_weights")
        if record_ids is not None:
            expected_ids = [str(ref_records[key]["record_id"]) for key in sorted(ref_records, key=lambda k: (numeric_sort(k[0]), numeric_sort(k[1])))]
            audit.exact(scope + ".record_ids", expected_ids, [str(x) for x in record_ids])
        if record_weights is not None:
            expected_weights = [float(ref_records[key]["record_weight"]) for key in sorted(ref_records, key=lambda k: (numeric_sort(k[0]), numeric_sort(k[1])))]
            audit.vector(scope + ".record_weights", expected_weights, record_weights)


def compare_crossfit_map(audit: Audit, ref_map: dict[str, Any], prod_map: dict[str, Any], scope: str) -> None:
    audit.exact(scope + ".excluded_animals", sorted(ref_map, key=numeric_sort), sorted((str(x) for x in prod_map), key=numeric_sort))
    for animal, ref_nuisance in ref_map.items():
        prod_entry = prod_map.get(animal)
        if prod_entry is None:
            audit.fail(scope + f".{animal}.missing", ref_nuisance, None, "missing_crossfit")
            continue
        audit.exact(scope + f".{animal}.other_animals", sorted(ref_nuisance["source_donors"], key=numeric_sort), sorted((str(x) for x in prod_entry.get("other_animals", [])), key=numeric_sort))
        reference_record_map: dict[str, list[str]] = defaultdict(list)
        for item in ref_nuisance["record_moment_weights"]:
            reference_record_map[str(item["animal"])].append(str(item["record_id"]))
        expected_map = {key: sorted(values, key=numeric_sort) for key, values in sorted(reference_record_map.items(), key=lambda item: numeric_sort(item[0]))}
        observed_map = {str(key): [str(x) for x in values] for key, values in (prod_entry.get("record_map") or {}).items()}
        audit.exact(scope + f".{animal}.record_map", expected_map, observed_map)
        moments = prod_entry.get("moments") or {}
        audit.exact(scope + f".{animal}.moments.status", "ok", moments.get("status"))
        audit.vector(scope + f".{animal}.moments.mean", ref_nuisance["normalizer_raw"]["mean"], moments.get("mean"))
        audit.vector(scope + f".{animal}.moments.scale", ref_nuisance["normalizer_raw"]["scale"], moments.get("scale"))
        compare_nuisance(audit, ref_nuisance, prod_entry.get("nuisance") or {}, scope + f".{animal}.nuisance")


def compare_residual_rows(audit: Audit, ref_rows: list[dict[str, Any]], prod_rows: list[dict[str, Any]], ref_nuisances: dict[str, Any], scope: str) -> None:
    left = {(str(row["animal"]), str(row["record_id"]), int(row["j"])): row for row in ref_rows}
    right = {(str(row["donor"]), str(row["record_id"]), int(row["j"])): row for row in prod_rows}
    audit.exact(scope + ".row_count", len(left), len(right))
    audit.exact(scope + ".row_keys", sorted(left, key=lambda k: (numeric_sort(k[0]), numeric_sort(k[1]), k[2])), sorted(right, key=lambda k: (numeric_sort(k[0]), numeric_sort(k[1]), k[2])))
    for key, ref_row in left.items():
        prod_row = right.get(key)
        if prod_row is None:
            continue
        path = scope + f".{key[0]}|{key[1]}|j{key[2]}"
        audit.exact(path + ".length", ref_row["length"], prod_row.get("L"))
        audit.number(path + ".weight", ref_row["source_weight"], prod_row.get("weight"))
        for ref_key, prod_key in (("prefix_raw", "prefix_raw"), ("future_raw_response_state", "target_raw"), ("G_raw", "G_raw"), ("G_common", "g_c"), ("d_S_order_free_prefix_mean_scale_only", "d_S"), ("d_R_recency_current_scale_only", "d_R"), ("u_source_residual_response_scale_only", "u")):
            value = ref_row[ref_key]
            if ref_key == "prefix_raw":
                audit.exact(path + ".prefix_length", len(value), len(prod_row.get(prod_key, [])))
                for index, (a, b) in enumerate(zip(value, prod_row.get(prod_key, []))):
                    audit.vector(path + f".prefix_raw[{index}]", a, b)
            else:
                audit.vector(path + "." + prod_key, value, prod_row.get(prod_key))
        cf_nuisance = ref_nuisances[str(ref_row["animal"])]
        mean = cf_nuisance["normalizer_raw"]["mean"]
        scale = cf_nuisance["normalizer_raw"]["scale"]
        audit.vector(path + ".mu_cf", mean, prod_row.get("mu_cf"))
        audit.vector(path + ".sigma_cf", scale, prod_row.get("sigma_cf"))
        g_cf = [(float(ref_row["G_raw"][k]) - float(mean[k])) / float(scale[k]) for k in range(3)]
        audit.vector(path + ".G_cf_reconstructed", g_cf, prod_row.get("G_cf"))


def compare_cv_risks(audit: Audit, ref_cv: dict[str, Any], prod_cv: dict[str, Any], scope: str) -> int:
    audit.exact(scope + ".status", "selected", prod_cv.get("status"))
    audit.exact(scope + ".active_animals", sorted((str(f["validation_animal"]) for f in ref_cv["validation_folds"]), key=numeric_sort), [str(x) for x in prod_cv.get("active_animals", [])])
    ref_mean = {lambda_key(row["lambda"]): float(row["risk"]) for row in ref_cv["mean_validation_animal_MSE3_by_lambda"]}
    prod_mean = prod_cv.get("mean_loss") or {}
    for lam in LAMBDAS:
        key = lambda_key(lam)
        audit.number(scope + f".mean_loss[{key}]", ref_mean[key], prod_mean.get(key))
    audit.number(scope + ".selected_lambda", ref_cv["selected_lambda"], prod_cv.get("selected_lambda"))
    audit.number(scope + ".selected_cv_loss", ref_cv["selected_mean_validation_animal_MSE3"], prod_cv.get("selected_cv_loss"))
    ref_folds = {str(row["validation_animal"]): row for row in ref_cv["validation_folds"]}
    prod_losses = prod_cv.get("animal_losses") or {}
    cells = 0
    for animal, ref_fold in ref_folds.items():
        prod_by_lambda = prod_losses.get(animal) or {}
        evals = {lambda_key(row["lambda"]): row for row in ref_fold["lambda_evaluations"]}
        for lam in LAMBDAS:
            key = lambda_key(lam)
            audit.number(scope + f".animal_losses.{animal}[{key}]", evals[key]["validation_animal_MSE3"], prod_by_lambda.get(key))
            cells += 1
    return cells


def compare_feature_rows(audit: Audit, ref_rows: list[dict[str, Any]], prod_rows: list[dict[str, Any]], scope: str, response: bool = True) -> None:
    left = {(str(row["animal"]), str(row["record_id"]), int(row["j"])): row for row in ref_rows}
    right = {(str(row.get("donor", row.get("animal"))), str(row["record_id"]), int(row["j"])): row for row in prod_rows}
    audit.exact(scope + ".row_count", len(left), len(right))
    audit.exact(scope + ".row_keys", sorted(left, key=lambda k: (numeric_sort(k[0]), numeric_sort(k[1]), k[2])), sorted(right, key=lambda k: (numeric_sort(k[0]), numeric_sort(k[1]), k[2])))
    for key, ref_row in left.items():
        prod_row = right.get(key)
        if prod_row is None:
            continue
        path = scope + f".{key[0]}|{key[1]}|j{key[2]}"
        audit.number(path + ".weight", ref_row["source_weight"], prod_row.get("weight"))
        audit.exact(path + ".prefix_length", len(ref_row["prefix_raw"]), len(prod_row.get("prefix_raw", [])))
        for index, (a, b) in enumerate(zip(ref_row["prefix_raw"], prod_row.get("prefix_raw", []))):
            audit.vector(path + f".prefix_raw[{index}]", a, b)
        audit.vector(path + ".G_raw", ref_row["G_raw"], prod_row.get("G_raw"))
        audit.vector(path + ".g_c", ref_row["G_common"], prod_row.get("g_c"))
        audit.vector(path + ".d_S", ref_row["d_S_order_free_prefix_mean_scale_only"], prod_row.get("d_S"))
        audit.vector(path + ".d_R", ref_row["d_R_recency_current_scale_only"], prod_row.get("d_R"))
        if response:
            audit.vector(path + ".u", ref_row["u_source_residual_response_scale_only"], prod_row.get("u"))
            audit.vector(path + ".future_raw", ref_row["future_raw_response_state"], prod_row.get("target_raw"))


def compare_inner_audit(audit: Audit, ref_unit: dict[str, Any], prod_unit: dict[str, Any], scope: str) -> None:
    reference_splits = ref_unit["inner_cv"]["S"]["validation_folds"]
    producer_splits = ((prod_unit.get("source") or {}).get("inner_audit") or {}).get("splits") or []
    audit.exact(scope + ".split_count", len(reference_splits), len(producer_splits))
    ref_by_animal = {str(row["validation_animal"]): row for row in reference_splits}
    prod_by_animal = {str(row["validation_animal"]): row for row in producer_splits}
    audit.exact(scope + ".validation_animals", sorted(ref_by_animal, key=numeric_sort), sorted(prod_by_animal, key=numeric_sort))
    for animal, ref_split in ref_by_animal.items():
        prod_split = prod_by_animal.get(animal)
        if prod_split is None:
            continue
        path = scope + ".validation=" + animal
        audit.exact(path + ".status", "ok", prod_split.get("status"))
        audit.exact(path + ".training_animals", ref_split["training_animals"], [str(x) for x in prod_split.get("training_animals", [])])
        audit.vector(path + ".common_mean", ref_split["source_common_coordinates_mu_c_sigma_c"]["mean_raw"], (prod_split.get("common_moments") or {}).get("mean"))
        audit.vector(path + ".common_scale", ref_split["source_common_coordinates_mu_c_sigma_c"]["scale_raw"], (prod_split.get("common_moments") or {}).get("scale"))
        compare_crossfit_map(audit, ref_split["training_nuisance_crossfits_by_excluded_animal"], prod_split.get("training_crossfit") or {}, path + ".training_crossfit")
        compare_feature_rows(audit, ref_split["training_crossfit_source_rows"], prod_split.get("training_residual_rows") or [], path + ".training_rows", response=True)
        compare_nuisance(audit, ref_split["validation_nuisance_from_inner_training_animals_only"], prod_split.get("validation_nuisance") or {}, path + ".validation_nuisance")
        compare_feature_rows(audit, ref_split["validation_prefix_rows"], prod_split.get("validation_rows") or [], path + ".validation_rows", response=False)


def compare_outer_fit(audit: Audit, ref_unit: dict[str, Any], prod_unit: dict[str, Any], family: str, scope: str) -> None:
    ref_fit = ref_unit["outer_correction_fits"][family]
    source = prod_unit.get("source") or {}
    key = "fit_S" if family == "S" else "fit_R"
    prod_fit = source.get(key) or {}
    audit.exact(scope + ".status", "ok", prod_fit.get("status"))
    audit.number(scope + ".lambda", ref_fit["lambda"], prod_fit.get("lambda"))
    audit.vector(scope + ".b", ref_fit["intercept_b"], prod_fit.get("b"))
    audit.matrix(scope + ".A", ref_fit["slope_A_output_by_input"], prod_fit.get("A"))
    audit.exact(scope + ".n_rows", ref_fit["training_source_rows"], prod_fit.get("n_rows"))
    audit.exact(scope + ".rank", 4, prod_fit.get("rank"))


def compare_target_rows(audit: Audit, ref_rows: list[dict[str, Any]], prod_rows: list[dict[str, Any]], scope: str) -> int:
    left = {(str(row["record_id"]), int(row["j"])): row for row in ref_rows}
    right = {(str(row["record_id"]), int(row["j"])): row for row in prod_rows}
    audit.exact(scope + ".target_row_count", len(left), len(right))
    audit.exact(scope + ".target_row_keys", sorted(left, key=lambda k: (numeric_sort(k[0]), k[1])), sorted(right, key=lambda k: (numeric_sort(k[0]), k[1])))
    for key, ref_row in left.items():
        prod_row = right.get(key)
        if prod_row is None:
            continue
        path = scope + f".{key[0]}|j{key[1]}"
        audit.exact(path + ".animal", str(ref_row["animal"]), str(prod_row.get("animal")))
        audit.exact(path + ".j", int(ref_row["j"]), int(prod_row.get("j")))
        audit.vector(path + ".target_raw", ref_row["target_raw"], prod_row.get("target_raw"))
        audit.matrix(path + ".prefix_raw", ref_row["prefix_raw"], prod_row.get("prefix_raw"))
        audit.vector(path + ".target_common", ref_row["target_common"], prod_row.get("target_z"))
        audit.vector(path + ".G_raw", ref_row["G_target_nuisance"]["G_raw"], prod_row.get("G_raw"))
        audit.vector(path + ".G_common", ref_row["G_common"], prod_row.get("g_c"))
        audit.vector(path + ".d_S", ref_row["d_S"], prod_row.get("d_S"))
        audit.vector(path + ".d_R", ref_row["d_R"], prod_row.get("d_R"))
        ref_predictions = ref_row["predictions"]
        prod_predictions = prod_row.get("predictions_z") or {}
        prod_raw = prod_row.get("predictions_raw") or {}
        prod_losses = prod_row.get("losses") or {}
        for model in MODELS:
            audit.vector(path + f".prediction.{model}", ref_predictions[model]["prediction_common"], prod_predictions.get(model))
            audit.vector(path + f".prediction_raw.{model}", ref_predictions[model]["prediction_raw"], prod_raw.get(model))
            audit.number(path + f".MSE3.{model}", ref_predictions[model]["MSE3"], prod_losses.get(model))
        for contrast, left_model, right_model in (("G_minus_C", "G", "C"), ("S_minus_G", "S", "G"), ("R_minus_G", "R", "G"), ("R_minus_S", "R", "S")):
            expected = ref_predictions[left_model]["MSE3"] - ref_predictions[right_model]["MSE3"]
            audit.number(path + f".contrast.{contrast}", expected, prod_losses.get(contrast))
    return len(left)


def unit_risks_from_reference(ref_units: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    output: dict[str, dict[str, float | None]] = {}
    for unit in ref_units:
        unit_id = str(unit["unit_id"])
        record_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in unit.get("target_predictions", []):
            for field in FIELDS:
                record_values[str(row["record_id"])][field].append(float(row["predictions"][field]["MSE3"]) if field in MODELS else float(row["predictions"][field.split("_minus_")[0]]["MSE3"]) - float(row["predictions"][field.split("_minus_")[1]]["MSE3"]))
        values: dict[str, float | None] = {}
        for field in FIELDS:
            record_means = [sum(group[field]) / len(group[field]) for group in record_values.values() if group[field]]
            values[field] = sum(record_means) / len(record_means) if record_means else None
        output[unit_id] = values
    return output


def compare_hierarchy(audit: Audit, result: dict[str, Any], ref_units: list[dict[str, Any]], scope: str, allowed_animals: set[str] | None) -> dict[str, Any]:
    selected_units = [unit for unit in ref_units if allowed_animals is None or str(unit["animal"]) in allowed_animals]
    unit_risks = unit_risks_from_reference(selected_units)
    prod_units = result.get("unit_rows") or []
    prod_unit_map = {str(row["target_unit_id"]): row for row in prod_units}
    audit.exact(scope + ".unit_slots", len(selected_units), len(prod_unit_map))
    for unit in selected_units:
        uid = str(unit["unit_id"])
        prod = prod_unit_map.get(uid)
        if prod is None:
            audit.fail(scope + f".unit.{uid}.missing", unit.get("status"), None, "missing_unit_summary")
            continue
        audit.exact(scope + f".unit.{uid}.status", unit["status"], prod.get("status"))
        for field in FIELDS:
            audit.number(scope + f".unit.{uid}.{field}", unit_risks[uid][field], prod.get(field))
    # Independent animal/stratum aggregation follows the frozen row -> record -> unit -> AN -> animal hierarchy.
    # Build model unit rows, then equally average units within each AN and ANs within each animal.
    unit_meta = {str(unit["unit_id"]): unit for unit in selected_units}
    an_values: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for uid, values in unit_risks.items():
        unit = unit_meta[uid]
        for field in FIELDS:
            if values[field] is not None:
                an_values[(str(unit["animal"]), int(unit["AN"]))][field].append(float(values[field]))
    an_risk = {key: {field: (sum(items) / len(items) if items else None) for field, items in per_field.items()} for key, per_field in an_values.items()}
    animal_by_field: dict[str, dict[str, float | None]] = {field: {} for field in FIELDS}
    for animal in sorted({str(unit["animal"]) for unit in selected_units}, key=numeric_sort):
        for field in FIELDS:
            vals = [an_risk[(animal, an)][field] for a, an in an_risk if a == animal and an_risk[(a, an)][field] is not None]
            animal_by_field[field][animal] = (sum(vals) / len(vals)) if vals else None
    animal_rows = result.get("animal_rows") or []
    animal_map = {str(row["animal"]): row for row in animal_rows if row.get("phase_selected", True)}
    selected_animals = sorted({str(unit["animal"]) for unit in selected_units}, key=numeric_sort)
    audit.exact(scope + ".animal_slots", len(selected_animals), len(animal_map))
    for animal in selected_animals:
        row = animal_map.get(animal)
        if row is None:
            audit.fail(scope + f".animal.{animal}.missing", None, None, "missing_animal_summary")
            continue
        values = row.get("values") or {}
        for field in FIELDS:
            audit.number(scope + f".animal.{animal}.{field}", animal_by_field[field][animal], values.get(field))
    # Fixed stratum summaries are the arithmetic mean of defined unit risks within AN x neuron.
    stratum_rows = result.get("stratum_rows") or []
    stratum_map = {(int(row["AN"]), str(row["neuron"])): row for row in stratum_rows}
    expected_strata = sorted({(int(unit["AN"]), str(unit["neuron"])) for unit in selected_units})
    audit.exact(scope + ".stratum_slots", len(expected_strata), len(stratum_map))
    for anesthesia, neuron in expected_strata:
        ref_selected = [unit for unit in selected_units if int(unit["AN"]) == anesthesia and str(unit["neuron"]) == neuron]
        prod = stratum_map.get((anesthesia, neuron))
        if prod is None:
            audit.fail(scope + f".stratum.{anesthesia}.{neuron}.missing", None, None, "missing_stratum_summary")
            continue
        vals = prod.get("values") or {}
        audit.exact(scope + f".stratum.{anesthesia}.{neuron}.unit_count", len(ref_selected), prod.get("executed_units"))
        audit.exact(scope + f".stratum.{anesthesia}.{neuron}.scored_units", sum(1 for unit in ref_selected if unit["status"] == "scored"), prod.get("scored_units"))
        for field in FIELDS:
            group = [unit_risks[str(unit["unit_id"])][field] for unit in ref_selected if unit_risks[str(unit["unit_id"])][field] is not None]
            expected = sum(group) / len(group) if group else None
            audit.number(scope + f".stratum.{anesthesia}.{neuron}.{field}", expected, vals.get(field))
    # Animal-equal group means and descriptive distribution summaries.
    summary_metrics = (result.get("summary") or {}).get("metrics") or {}
    for field in FIELDS:
        values = [value for value in animal_by_field[field].values() if value is not None]
        metric = summary_metrics.get(field) or {}
        audit.exact(scope + f".metrics.{field}.animals", len(values), metric.get("animals"))
        audit.number(scope + f".metrics.{field}.mean", sum(values) / len(values) if values else None, metric.get("mean"))
        audit.number(scope + f".metrics.{field}.median", statistics.median(values) if values else None, metric.get("median"))
        audit.exact(scope + f".metrics.{field}.negative", sum(x < 0.0 for x in values), metric.get("negative"))
        audit.exact(scope + f".metrics.{field}.positive", sum(x > 0.0 for x in values), metric.get("positive"))
        audit.exact(scope + f".metrics.{field}.zero", sum(x == 0.0 for x in values), metric.get("zero"))
    return {"unit_risks": unit_risks, "animal_risks": animal_by_field, "stratum_risks": an_risk}


def compare_one_result(reference: dict[str, Any], result_path: Path, receipt_path: Path, phase: str, allowed_animals: set[str] | None, plan: dict[str, Any], cache: dict[str, Any]) -> dict[str, Any]:
    audit = Audit(phase)
    result = read_json(result_path)
    receipt = check_receipt(audit, result_path, receipt_path, result, phase, reference)
    audit.exact(f"{phase}.result.phase", phase, result.get("phase"))
    compare_c3_baseline(audit, result, reference, phase)
    full_units = reference["units"]
    ref_units = [unit for unit in full_units if allowed_animals is None or str(unit["animal"]) in allowed_animals]
    prod_folds = result.get("folds") or []
    ref_map = {str(unit["unit_id"]): unit for unit in ref_units}
    prod_map = {str(unit["target_unit_id"]): unit for unit in prod_folds}
    audit.exact(f"{phase}.fold_count", len(ref_map), len(prod_map))
    audit.exact(f"{phase}.fold_ids", sorted(ref_map), sorted(prod_map))
    scored = 0
    outer_g_count = outer_correction_fits = cv_cells = target_rows_count = residual_rows_count = 0
    for uid, ref_unit in ref_map.items():
        prod_unit = prod_map.get(uid)
        if prod_unit is None:
            continue
        audit.exact(f"{phase}.{uid}.status", ref_unit["status"], prod_unit.get("status"))
        audit.exact(f"{phase}.{uid}.animal", str(ref_unit["animal"]), str(prod_unit.get("animal")))
        audit.exact(f"{phase}.{uid}.AN", int(ref_unit["AN"]), int(prod_unit.get("AN")))
        audit.exact(f"{phase}.{uid}.neuron", ref_unit["neuron"], prod_unit.get("neuron"))
        audit.exact(f"{phase}.{uid}.expected_record_ids", ref_unit["expected_record_ids"], [str(x) for x in prod_unit.get("expected_record_ids", [])])
        audit.exact(f"{phase}.{uid}.present_record_ids", ref_unit["target_record_ids"], [str(x) for x in prod_unit.get("present_record_ids", [])])
        if ref_unit["status"] != "scored":
            audit.exact(f"{phase}.{uid}.reason", "no_present_target_trace", prod_unit.get("reason"))
            audit.exact(f"{phase}.{uid}.target_rows", 0, len(prod_unit.get("target_rows") or []))
            continue
        scored += 1
        source = prod_unit.get("source") or {}
        outer_g_count += 1
        compare_moments(audit, f"{phase}.{uid}.common_moments", ref_unit["common_coordinates_mu_c_sigma_c"], source.get("common_moments") or {})
        audit.exact(f"{phase}.{uid}.D_s", ref_unit["D_s"], source.get("D_s"))
        audit.exact(f"{phase}.{uid}.source_record_count", len(ref_unit["source_donors"]) and sum(len(x["available_record_ids"]) for x in ref_unit["source_donors"]), source.get("source_record_count"))
        audit.exact(f"{phase}.{uid}.source_state_count", ref_unit["G_outer_background_nuisance"]["normalizer_raw"]["n_distinct_source_states"], source.get("source_state_count"))
        audit.exact(f"{phase}.{uid}.source_triple_count", ref_unit["source_triple_rows"], source.get("source_triple_count"))
        compare_nuisance(audit, ref_unit["G_outer_background_nuisance"], source.get("nuisance") or {}, f"{phase}.{uid}.G_outer_nuisance", full_records=True)
        compare_crossfit_map(audit, ref_unit["G_source_animal_crossfit_nuisances"], source.get("crossfit") or {}, f"{phase}.{uid}.outer_crossfit")
        ref_residuals = ref_unit["outer_crossfit_residual_training_rows"]
        prod_residuals = source.get("residual_rows") or []
        compare_residual_rows(audit, ref_residuals, prod_residuals, ref_unit["G_source_animal_crossfit_nuisances"], f"{phase}.{uid}.outer_residual_rows")
        residual_rows_count += len(prod_residuals)
        audit.number(f"{phase}.{uid}.outer_residual_weight_sum", sum(float(row["source_weight"]) for row in ref_residuals), source.get("residual_weight_sum"))
        for family in ("S", "R"):
            cv_ref = ref_unit["inner_cv"][family]
            cv_prod = source.get("cv_" + family) or {}
            cv_cells += compare_cv_risks(audit, cv_ref, cv_prod, f"{phase}.{uid}.cv_{family}")
            outer_correction_fits += 1
            compare_outer_fit(audit, ref_unit, prod_unit, family, f"{phase}.{uid}.outer_fit_{family}")
        compare_inner_audit(audit, ref_unit, prod_unit, f"{phase}.{uid}.inner_audit")
        ref_target_rows = ref_unit.get("target_predictions") or []
        prod_target_rows = prod_unit.get("target_rows") or []
        target_rows_count += compare_target_rows(audit, ref_target_rows, prod_target_rows, f"{phase}.{uid}.target")
    audit.exact(f"{phase}.scored_units", sum(1 for unit in ref_units if unit["status"] == "scored"), scored)
    expected_targets = 100 if phase == "full" else 29
    expected_scored = 63 if phase == "full" else 18
    expected_outer_g = expected_scored
    expected_outer_fits = 2 * expected_scored
    audit.exact(f"{phase}.target_rows_total", expected_targets, target_rows_count)
    audit.exact(f"{phase}.outer_G_fit_count", expected_outer_g, outer_g_count)
    audit.exact(f"{phase}.outer_correction_fit_count", expected_outer_fits, outer_correction_fits)
    expected_cv_cells = 5544 if phase == "full" else sum(len(unit["inner_cv"][family]["validation_folds"]) * len(LAMBDAS) for unit in ref_units if unit["status"] == "scored" for family in ("S", "R"))
    audit.exact(f"{phase}.inner_CV_cells", expected_cv_cells, cv_cells)
    audit.exact(f"{phase}.outer_residual_source_rows", 757 if phase == "full" else sum(int(unit["source_triple_rows"]) for unit in ref_units if unit["status"] == "scored"), residual_rows_count)
    record_slot_counts = compare_record_slots(audit, result, plan, cache, phase, allowed_animals)
    coverage = receipt.get("coverage") or {}
    audit.exact(f"{phase}.coverage.executed_unit_slots", len(ref_units), coverage.get("executed_unit_slots"))
    audit.exact(f"{phase}.coverage.scored_units", expected_scored, coverage.get("scored_units"))
    audit.exact(f"{phase}.coverage.unsupported_units", len(ref_units) - expected_scored, coverage.get("unsupported_units"))
    audit.exact(f"{phase}.coverage.target_rows", expected_targets, coverage.get("target_rows"))
    audit.exact(f"{phase}.coverage.animals", 17 if phase == "full" else 4, coverage.get("all_animals"))
    audit.exact(f"{phase}.coverage.strata", 8, coverage.get("anesthesia_neuron_strata"))
    audit.exact(f"{phase}.record_slot_counts", {"slots": 80 if phase == "full" else 28, "present": 65 if phase == "full" else 20, "missing_label": 15 if phase == "full" else 8}, record_slot_counts)
    hierarchy = compare_hierarchy(audit, result, full_units, phase, allowed_animals)
    metrics = (result.get("summary") or {}).get("metrics") or {}
    summary = result.get("summary") or {}
    audit.exact(f"{phase}.summary.executed_units", len(ref_units), summary.get("checks", {}).get("executed_units"))
    audit.exact(f"{phase}.summary.scored_units", expected_scored, summary.get("checks", {}).get("scored_units"))
    audit.exact(f"{phase}.summary.target_rows", expected_targets, summary.get("checks", {}).get("target_rows"))
    audit.exact(f"{phase}.summary.source_triples", 757 if phase == "full" else coverage.get("accepted_C_mask", {}).get("source_triples"), summary.get("checks", {}).get("accepted_C_source_triples"))
    return {
        "receipt_sha256": sha256_file(receipt_path),
        "result_sha256": sha256_file(result_path),
        "receipt_exit_status": receipt.get("exit_status"),
        "coverage": coverage,
        "record_slot_counts": record_slot_counts,
        "outer_G_fit_count": outer_g_count,
        "outer_correction_fit_count": outer_correction_fits,
        "inner_cv_risk_cells": cv_cells,
        "source_residual_rows": residual_rows_count,
        "target_rows": target_rows_count,
        "audit": audit.summary(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Card2 independent technical comparator; no fitting/CV")
    parser.add_argument("--full-result", type=Path, required=True)
    parser.add_argument("--full-receipt", type=Path, required=True)
    parser.add_argument("--smoke-result", type=Path, required=True)
    parser.add_argument("--smoke-receipt", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REF_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    reference = read_json(args.reference)
    if reference.get("status") != "independent_reference_complete":
        raise RuntimeError("independent Card2 reference is not complete")
    provenance_audit = Audit("provenance")
    validate_input_pins(provenance_audit, reference)
    plan = read_json(PLAN_PATH)
    cache = read_json(CACHE_PATH)
    full = compare_one_result(reference, args.full_result, args.full_receipt, "full", None, plan, cache)
    smoke = compare_one_result(reference, args.smoke_result, args.smoke_receipt, "smoke", SMOKE_ANIMALS, plan, cache)
    audit_pass = provenance_audit.failure_count == 0 and full["audit"]["failure_count"] == 0 and smoke["audit"]["failure_count"] == 0
    output = {
        "schema": "toyoshima_operator_transport_card2_comparison_v1",
        "status": "PASS_TECHNICAL_COMPARISON_ONLY" if audit_pass else "FAIL_TECHNICAL_COMPARISON",
        "scope": "Independent serialized-result comparison and pinned-source audit only; no refit, model selection, or scientific acceptance threshold.",
        "command": ".venv/bin/python -B experiments/toyoshima_operator_transport_round/review/card2_comparator.py --full-result experiments/toyoshima_operator_transport_round/card2_results.json --full-receipt experiments/toyoshima_operator_transport_round/card2_receipt.json --smoke-result experiments/toyoshima_operator_transport_round/card2_smoke_results.json --smoke-receipt experiments/toyoshima_operator_transport_round/card2_smoke_receipt.json",
        "predeclared_tolerance": {"absolute": ABS_TOL, "relative": REL_TOL, "formula": "abs(a-b)<=3e-10+1e-10*max(abs(a),abs(b)); technical numeric comparison only"},
        "reference": {"path": args.reference.resolve().relative_to(ROOT).as_posix(), "sha256": sha256_file(args.reference), "script_sha256": reference["script_sha256"]},
        "provenance_audit": provenance_audit.summary(),
        "full": full,
        "smoke": smoke,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({"status": output["status"], "output": args.output.resolve().relative_to(ROOT).as_posix(), "provenance_failures": provenance_audit.failure_count, "full_failures": full["audit"]["failure_count"], "smoke_failures": smoke["audit"]["failure_count"], "full_counts": {k: full[k] for k in ("outer_G_fit_count", "outer_correction_fit_count", "inner_cv_risk_cells", "source_residual_rows", "target_rows")}, "smoke_counts": {k: smoke[k] for k in ("outer_G_fit_count", "outer_correction_fit_count", "inner_cv_risk_cells", "source_residual_rows", "target_rows")}}, sort_keys=True))
    return 0 if audit_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

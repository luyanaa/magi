#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import os
import platform
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = "experiments/toyoshima_source_sensitivity/protocol.json"
SCHEMA_PATH = "experiments/toyoshima_source_sensitivity/result_schema.json"
CARD_PATH = "experiments/toyoshima_source_sensitivity/CARD.zh-CN.md"
CODE_PATH = "experiments/toyoshima_source_sensitivity/run_experiment.py"
TEST_PATH = "experiments/toyoshima_source_sensitivity/test_source_sensitivity.py"
RECEIPT_PATH = "experiments/toyoshima_source_sensitivity/input_receipt.json"
OUTPUT_PATHS = {
    "smoke": "experiments/toyoshima_source_sensitivity/smoke_results.json",
    "full": "experiments/toyoshima_source_sensitivity/results.json",
}
CLASSES = (-1, 0, 1)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
SMOKE_ANIMALS = ("1", "15", "17", "23")
MODEL_MAP = {
    "history": "history",
    "current": "current",
    "future_prior": "prior",
}
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def read_json(path):
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rational(helpers, value):
    return helpers.rational(value)


def load_protocol():
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("schema") != "toyoshima_source_sensitivity_protocol_v1":
        raise ValueError("unexpected source-sensitivity protocol schema")
    if protocol.get("scenario_design", {}).get("source_animal_ids") != sorted(
        protocol.get("scenario_design", {}).get("source_animal_ids", []), key=int
    ):
        raise ValueError("source scenarios are not in numeric order")
    return protocol


def load_helpers(protocol):
    dependency = protocol["shared_helper_dependency"]
    path = dependency["path"]
    if sha256(path) != dependency["sha256"]:
        raise ValueError("pinned revision_2 helper digest mismatch")
    spec = importlib.util.spec_from_file_location("_toyoshima_revision_2_pure_helpers", ROOT / path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load pinned revision_2 helper module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in protocol["shared_helper_dependency"]["allowed_pure_functions"]:
        if not callable(getattr(module, name, None)):
            raise AttributeError(f"pinned helper function is unavailable: {name}")
    return module


def checked_input_digests(protocol):
    actual = {}
    for name, spec in protocol["input_artifacts"].items():
        digest = sha256(spec["path"])
        if digest != spec["sha256"]:
            raise ValueError(f"pinned input digest mismatch: {name}")
        actual[name] = {"path": spec["path"], "sha256": digest}
    return actual


def code_bundle_digests():
    return {
        "run_experiment.py": sha256(CODE_PATH),
        "result_schema.json": sha256(SCHEMA_PATH),
        "CARD.zh-CN.md": sha256(CARD_PATH),
        "test_source_sensitivity.py": sha256(TEST_PATH),
    }


def freeze_input_receipt(protocol, reviewed, director_metadata_freeze):
    if not reviewed:
        raise ValueError("receipt freeze requires --reviewed after independent review")
    if not director_metadata_freeze:
        raise ValueError("receipt freeze requires --director-metadata-freeze authorization")
    destination = ROOT / RECEIPT_PATH
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {RECEIPT_PATH}")
    inputs = checked_input_digests(protocol)
    helpers = load_helpers(protocol)
    del helpers
    receipt = {
        "schema": "toyoshima_source_sensitivity_input_receipt_v1",
        "status": "FINAL_CODE_BOUND_INPUTS_FROZEN",
        "independent_review_attested": True,
        "director_metadata_freeze_authorized": True,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "code_bundle_sha256": code_bundle_digests(),
        "shared_helper_dependency": protocol["shared_helper_dependency"],
        "input_artifacts": inputs,
        "input_scope": "Pinned cached source J/contributions, target states and frozen baseline M0 metadata only; no signal/movie reads or new feature/model analysis.",
    }
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return receipt


def check_scored_gate(protocol, phase, go):
    if not go:
        raise ValueError(f"{phase} requires explicit --go")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise ValueError("PYTHONDONTWRITEBYTECODE=1 is required")
    if sys.dont_write_bytecode is not True:
        raise ValueError("sys.dont_write_bytecode must be true")
    bad_threads = [name for name in THREAD_ENV if os.environ.get(name) != "1"]
    if bad_threads:
        raise ValueError("single-thread environment must set each thread variable to 1")
    receipt_path = ROOT / RECEIPT_PATH
    if not receipt_path.is_file():
        raise FileNotFoundError("final code-bound input receipt is required")
    receipt = read_json(RECEIPT_PATH)
    if receipt.get("schema") != "toyoshima_source_sensitivity_input_receipt_v1":
        raise ValueError("unexpected source-sensitivity receipt schema")
    if (receipt.get("status") != "FINAL_CODE_BOUND_INPUTS_FROZEN"
            or receipt.get("independent_review_attested") is not True
            or receipt.get("director_metadata_freeze_authorized") is not True):
        raise ValueError("reviewed and authorized final input receipt is required")
    if receipt.get("protocol_path") != PROTOCOL_PATH or receipt.get("protocol_sha256") != sha256(PROTOCOL_PATH):
        raise ValueError("protocol differs from final input receipt")
    if receipt.get("code_bundle_sha256") != code_bundle_digests():
        raise ValueError("current code/schema/card/tests differ from final input receipt")
    if receipt.get("shared_helper_dependency") != protocol["shared_helper_dependency"]:
        raise ValueError("shared helper dependency differs from final receipt")
    actual = checked_input_digests(protocol)
    if receipt.get("input_artifacts") != actual or set(actual) != set(protocol["input_artifacts"]):
        raise ValueError("actual inputs differ from final input receipt")
    return receipt, actual


def validate_cached_inputs(protocol, helpers):
    cached = read_json(protocol["input_artifacts"]["cached_consistency_results"]["path"])
    if (cached.get("schema") != "toyoshima_direction_consistency_results_v1"
            or cached.get("status") != "FULL_COMPLETED"
            or cached.get("phase") != "full"
            or cached.get("explicit_go") is not True):
        raise ValueError("cached source is not the pinned full consistency result")
    if len(cached.get("source_folds", [])) != 76 or len(cached.get("triple_rows", [])) != 80:
        raise ValueError("cached source or target slot counts differ from frozen protocol")
    fold_map, triple_map, consistency_record_map, units = helpers.verify_cached_metadata(cached)
    if len(fold_map) != 76 or len(triple_map) != 80 or len(units) != 76:
        raise ValueError("cached fixed slots failed revision_2 metadata verification")
    union_ids = sorted({
        animal for fold in cached["source_folds"]
        for animal in fold["eligible_source_animals"]
    }, key=int)
    if union_ids != protocol["scenario_design"]["source_animal_ids"]:
        raise ValueError("predeclared source scenario list differs from eligible metadata union")

    baseline = read_json(protocol["input_artifacts"]["baseline_revision_2_results"]["path"])
    if (baseline.get("schema") != "toyoshima_conditional_history_results_v1"
            or baseline.get("status") != "FULL_COMPLETED"
            or baseline.get("phase") != "full"
            or baseline.get("explicit_go") is not True):
        raise ValueError("pinned revision_2 baseline result is incomplete")
    if len(baseline.get("record_rows", [])) != 80 or len(baseline.get("unit_rows", [])) != 76:
        raise ValueError("baseline record/unit slots differ from frozen protocol")
    baseline_masks = {}
    for row in baseline["stratum_summaries"]:
        key = f"AN{row['anesthesia']}:{row['neuron']}"
        if key in baseline_masks:
            raise ValueError("duplicate baseline stratum summary")
        baseline_masks[key] = list(row["primary_paired"]["unit_ids"])
    if baseline_masks != protocol["fixed_analysis"]["M0_by_stratum"]:
        raise ValueError("protocol M0 differs from the pinned baseline result")
    if sum(map(len, baseline_masks.values())) != protocol["cohort_and_fixed_slots"]["baseline_M0_n"]:
        raise ValueError("fixed baseline M0 count differs from protocol")
    return cached, fold_map, triple_map, consistency_record_map, units, baseline


def exact_source_mass(contributions):
    return sum((Fraction(row["weight"]["exact"]) for row in contributions), Fraction())


def validate_fold_contributions(fold, joint):
    contributions = fold.get("source_contributions", [])
    if fold["status"] == "no_source_donors":
        if joint or contributions or fold["n_eligible_source_animals"] != 0:
            raise ValueError("empty source fold carries source mass or donors")
        return
    if fold["status"] != "computed":
        raise ValueError("unexpected cached source fold status")
    if len(joint) != 27 or sum(joint.values(), Fraction()) != 1:
        raise ValueError("cached original J is not a normalized 27-cell joint")
    if exact_source_mass(contributions) != 1:
        raise ValueError("cached source contribution weights do not sum to one")
    eligible = set(fold["eligible_source_animals"])
    per_animal = defaultdict(Fraction)
    seen = set()
    for row in contributions:
        if row["animal"] not in eligible:
            raise ValueError("source contribution is from a noneligible animal")
        if row["record_id"] in seen:
            raise ValueError("duplicate source record contribution")
        seen.add(row["record_id"])
        per_animal[row["animal"]] += Fraction(row["weight"]["exact"])
    expected = Fraction(1, len(eligible))
    if any(per_animal[animal] != expected for animal in eligible):
        raise ValueError("cached animal contribution mass is not equal-weighted")


def delete_source_animal(original_joint, contributions, animal, donor_count):
    """Return a fresh normalized J after removing every record contribution by one animal."""
    if donor_count < 1:
        raise ValueError("cannot delete from an empty source pool")
    removed_rows = [row for row in contributions if row["animal"] == animal]
    if not removed_rows:
        raise ValueError("eligible source animal has no positive contribution records")
    record_ids = [row["record_id"] for row in removed_rows]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("eligible donor has duplicate source record contributions")
    removed_cells = {key: Fraction() for key in original_joint}
    for row in removed_rows:
        states = tuple(row["states"])
        if len(states) != 3 or any(state not in CLASSES for state in states) or states not in removed_cells:
            raise ValueError("source contribution has invalid triple states")
        weight = Fraction(row["weight"]["exact"])
        if weight <= 0:
            raise ValueError("source contribution weights must be positive")
        removed_cells[states] += weight
    removed_mass = sum(removed_cells.values(), Fraction())
    expected_removed = Fraction(1, donor_count)
    if removed_mass != expected_removed:
        raise ValueError("removed donor mass differs from its original equal-animal weight")
    if donor_count == 1:
        residual = {key: original_joint[key] - removed_cells[key] for key in original_joint}
        if any(value < 0 for value in residual.values()) or any(residual.values()):
            raise ValueError("singleton donor removal did not produce an empty joint")
        return {}, removed_rows, removed_mass
    denominator = 1 - expected_removed
    result = {}
    for key, original_mass in original_joint.items():
        residual = original_mass - removed_cells[key]
        if residual < 0:
            raise ValueError("donor contribution exceeds an original J cell")
        result[key] = residual / denominator
    if any(value < 0 for value in result.values()) or sum(result.values(), Fraction()) != 1:
        raise ValueError("post-deletion J is not a nonnegative normalized joint")
    return result, removed_rows, removed_mass


def pair_dependence_rows(helpers, original_fold, original_conditionals, scenario_animal=None,
                         removed_mass=Fraction(), include_donor_breakdown=False):
    contributions = original_fold.get("source_contributions", [])
    eligible = sorted(original_fold["eligible_source_animals"], key=int)
    rows = []
    for s0 in CLASSES:
        for s1 in CLASSES:
            pair_contributions = [
                row for row in contributions
                if row["states"][0] == s0 and row["states"][1] == s1
            ]
            pair_mass = original_conditionals["pair_mass"][(s0, s1)]
            animal_masses = {animal: Fraction() for animal in eligible}
            for contribution_row in pair_contributions:
                animal_masses[contribution_row["animal"]] += Fraction(
                    contribution_row["weight"]["exact"]
                )
            if sum(animal_masses.values(), Fraction()) != pair_mass:
                raise ValueError("cached pair mass differs from source contribution mass")
            supporting = [animal for animal in eligible if animal_masses[animal] > 0]
            if pair_mass:
                donor_rows = [
                    {
                        "source_animal_id": animal,
                        "contribution_mass": rational(helpers, animal_masses[animal]),
                        "rho_ijq": rational(helpers, animal_masses[animal] / pair_mass),
                    }
                    for animal in eligible
                ]
                rho_max = max(Fraction(row["rho_ijq"]["exact"]) for row in donor_rows)
                rho_max_ids = [
                    row["source_animal_id"] for row in donor_rows
                    if Fraction(row["rho_ijq"]["exact"]) == rho_max
                ]
            else:
                donor_rows = []
                rho_max = None
                rho_max_ids = []
            scenario_mass = animal_masses.get(scenario_animal, Fraction())
            if removed_mass == 0 and scenario_mass != 0:
                raise ValueError("no-op source animal has nonzero contribution in the target fold")
            scenario_rho = scenario_mass / pair_mass if pair_mass and scenario_animal is not None else None
            donor_count = len(eligible)
            if removed_mass == 0:
                post_pair_mass = pair_mass
            elif donor_count == 1:
                post_pair_mass = Fraction()
            else:
                post_pair_mass = (pair_mass - scenario_mass) / (1 - Fraction(1, donor_count))
            row = {
                "S0": s0,
                "S1": s1,
                "original_pair_mass": rational(helpers, pair_mass),
                "removed_pair_mass": rational(helpers, scenario_mass),
                "scenario_rho_ijq": rational(helpers, scenario_rho),
                "supporting_source_animal_ids": supporting,
                "rho_max_iq": rational(helpers, rho_max),
                "rho_max_source_animal_ids": rho_max_ids,
                "post_delete_pair_mass": rational(helpers, post_pair_mass),
            }
            if include_donor_breakdown:
                row["rho_by_source_animal"] = donor_rows
            rows.append(row)
    total_removed_pair_mass = sum(
        (Fraction(row["removed_pair_mass"]["exact"]) for row in rows), Fraction()
    )
    if total_removed_pair_mass != removed_mass:
        raise ValueError("query-pair donor masses do not sum to removed source mass")
    return rows


def apply_scenario_source(helpers, fold, original_joint, original_conditionals, scenario_animal, requested):
    """Apply one scenario to a fresh original J; never mutate a fold or accumulate deletions."""
    contributions = fold.get("source_contributions", [])
    eligible = set(fold["eligible_source_animals"])
    donor_count = len(eligible)
    if not requested:
        action = "not_requested_smoke"
        post_joint = None
        post_contributions = None
        removed_rows = []
        removed_mass = Fraction()
        donor_after = None
        record_n_after = None
        conditionals = None
    else:
        if scenario_animal == fold["animal"]:
            action = "already_target_held_out"
            post_joint = dict(original_joint)
            post_contributions = list(contributions)
            removed_rows = []
            removed_mass = Fraction()
        elif scenario_animal not in eligible:
            action = "not_eligible"
            post_joint = dict(original_joint)
            post_contributions = list(contributions)
            removed_rows = []
            removed_mass = Fraction()
        else:
            action = "deleted"
            post_joint, removed_rows, removed_mass = delete_source_animal(
                original_joint, contributions, scenario_animal, donor_count
            )
            if removed_mass <= 0:
                raise ValueError("applicable deletion did not remove positive mass")
            removed_ids = {row["record_id"] for row in removed_rows}
            remaining = [row for row in contributions if row["record_id"] not in removed_ids]
            if donor_count == 1:
                post_contributions = []
            else:
                survivor_mass = 1 - Fraction(1, donor_count)
                post_contributions = [
                    {
                        **row,
                        "weight": helpers.rational(
                            Fraction(row["weight"]["exact"]) / survivor_mass
                        ),
                    }
                    for row in remaining
                ]
        donor_after = donor_count - 1 if action == "deleted" else donor_count
        record_n_after = len(post_contributions)
        conditionals = helpers.derive_conditionals(post_joint)
    if action == "deleted":
        removed_ids = {row["record_id"] for row in removed_rows}
        if len(removed_ids) != len(removed_rows):
            raise ValueError("removed source records are not unique")
        if len(post_joint) == 0:
            if donor_count != 1 or conditionals["source_status"] != "no_source":
                raise ValueError("only D=1 deletion may produce no_source")
        elif conditionals["source_status"] != "computed":
            raise ValueError("nonempty post-delete J is not computed")
    elif requested and conditionals["source_status"] != original_conditionals["source_status"]:
        raise ValueError("no-op scenario changed source status")
    return {
        "action": action,
        "joint": post_joint,
        "contributions": post_contributions,
        "removed_rows": removed_rows,
        "removed_mass": removed_mass,
        "donor_count_after": donor_after,
        "record_n_after": record_n_after,
        "conditionals": conditionals,
    }


def source_inventory_row(helpers, fold, joint, conditionals):
    validate_fold_contributions(fold, joint)
    return {
        "fold_id": fold["fold_id"],
        "animal": fold["animal"],
        "anesthesia": fold["anesthesia"],
        "neuron": fold["neuron"],
        "eligible_source_animal_ids": list(fold["eligible_source_animals"]),
        "D_before": len(fold["eligible_source_animals"]),
        "source_record_n_before": len(fold.get("source_contributions", [])),
        "source_joint_cell_n": len(joint),
        "source_joint_mass_before": rational(helpers, conditionals["joint_mass"]),
        "source_status_before": conditionals["source_status"],
        "pair_coverage": helpers.pair_coverage_rows(fold, conditionals),
        "pair_source_dependence": pair_dependence_rows(
            helpers, fold, conditionals, include_donor_breakdown=True
        ),
    }


def source_scenario_row(helpers, unit, fold, original_joint, original_conditionals, scenario_animal, requested):
    applied = apply_scenario_source(
        helpers, fold, original_joint, original_conditionals, scenario_animal, requested
    )
    action = applied["action"]
    if not requested:
        return {
            "fold_id": unit["unit_id"], "animal": unit["animal"],
            "anesthesia": unit["anesthesia"], "neuron": unit["neuron"],
            "requested": False, "source_action": action,
            "eligible_source_animal_ids": list(fold["eligible_source_animals"]),
            "D_before": len(fold["eligible_source_animals"]), "D_after": None,
            "source_record_n_before": len(fold.get("source_contributions", [])),
            "source_record_n_after": None, "removed_source_record_n": 0,
            "removed_source_record_ids": [], "removed_source_records": [],
            "removed_contribution_mass": rational(helpers, Fraction()),
            "source_joint_mass_before": rational(helpers, original_conditionals["joint_mass"]),
            "source_joint_mass_after": None, "source_status_after": "not_requested_smoke",
            "source_prior_probabilities": None, "pair_source_dependence": [],
            "pair_coverage_after": [],
        }, None
    post_joint = applied["joint"]
    post_contributions = applied["contributions"]
    post_conditionals = applied["conditionals"]
    filtered_fold = dict(fold)
    filtered_fold["source_contributions"] = post_contributions
    dependence = pair_dependence_rows(
        helpers, fold, original_conditionals, scenario_animal, applied["removed_mass"]
    )
    removed_rows = sorted(applied["removed_rows"], key=lambda row: int(row["record_id"]))
    pair_coverage_after = helpers.pair_coverage_rows(filtered_fold, post_conditionals)
    row = {
        "fold_id": unit["unit_id"], "animal": unit["animal"],
        "anesthesia": unit["anesthesia"], "neuron": unit["neuron"],
        "requested": True, "source_action": action,
        "eligible_source_animal_ids": list(fold["eligible_source_animals"]),
        "D_before": len(fold["eligible_source_animals"]), "D_after": applied["donor_count_after"],
        "source_record_n_before": len(fold.get("source_contributions", [])),
        "source_record_n_after": applied["record_n_after"],
        "removed_source_record_n": len(removed_rows),
        "removed_source_record_ids": [row["record_id"] for row in removed_rows],
        "removed_source_records": [
            {
                "record_id": row["record_id"], "animal": row["animal"],
                "states": list(row["states"]),
                "weight": rational(helpers, Fraction(row["weight"]["exact"])),
            }
            for row in removed_rows
        ],
        "removed_contribution_mass": rational(helpers, applied["removed_mass"]),
        "source_joint_mass_before": rational(helpers, original_conditionals["joint_mass"]),
        "source_joint_mass_after": rational(helpers, post_conditionals["joint_mass"]),
        "source_joint_cell_n_after": len(post_joint),
        "source_status_after": post_conditionals["source_status"],
        "source_prior_probabilities": helpers.class_map(post_conditionals["prior"]),
        "pair_source_dependence": dependence,
        "pair_coverage_after": pair_coverage_after,
    }
    return row, post_conditionals


def record_pair_dependence(record, source_row):
    if not record["requested"]:
        return {
            "status": "not_requested_smoke", "S0": None, "S1": None,
            "original_pair_mass": None, "removed_pair_mass": None,
            "scenario_rho_ijq": None, "rho_max_iq": None,
            "rho_max_source_animal_ids": [], "supporting_source_animal_ids": [],
        }
    s0, s1 = record["states"]["S0"], record["states"]["S1"]
    if s0 is None or s1 is None:
        return {
            "status": "unsupported_target_query", "S0": s0, "S1": s1,
            "original_pair_mass": None, "removed_pair_mass": None,
            "scenario_rho_ijq": None, "rho_max_iq": None,
            "rho_max_source_animal_ids": [], "supporting_source_animal_ids": [],
        }
    pair = next(row for row in source_row["pair_source_dependence"] if row["S0"] == s0 and row["S1"] == s1)
    return {
        "status": "defined" if pair["original_pair_mass"]["exact"] != "0" else "zero_source_pair_mass",
        "S0": s0, "S1": s1,
        "original_pair_mass": pair["original_pair_mass"],
        "removed_pair_mass": pair["removed_pair_mass"],
        "scenario_rho_ijq": pair["scenario_rho_ijq"],
        "rho_max_iq": pair["rho_max_iq"],
        "rho_max_source_animal_ids": list(pair["rho_max_source_animal_ids"]),
        "supporting_source_animal_ids": list(pair["supporting_source_animal_ids"]),
    }


def forecast_tv_row(helpers, baseline_forecast, scenario_forecast, requested):
    if not requested:
        return {"status": "not_requested_smoke", "tv": None}
    if baseline_forecast["status"] != "defined":
        return {"status": "full_source_undefined", "tv": None}
    if scenario_forecast["status"] != "defined":
        return {"status": "scenario_source_undefined", "tv": None}
    left = helpers.exact_probability_map(baseline_forecast["probabilities"])
    right = helpers.exact_probability_map(scenario_forecast["probabilities"])
    return {"status": "defined", "tv": rational(helpers, helpers.total_variation(left, right))}


def add_scenario_record_diagnostics(helpers, rows, baseline_rows, source_rows_by_unit):
    baseline_map = {(row["record_id"], row["neuron"]): row for row in baseline_rows}
    result = []
    for row in rows:
        key = (row["record_id"], row["neuron"])
        base = baseline_map[key]
        source = source_rows_by_unit[helpers.fold_id_for(row["animal"], row["anesthesia"], row["neuron"])]
        row = dict(row)
        row["source_pair_dependence"] = record_pair_dependence(row, source)
        row["source_scenario_vs_full_source_tv"] = {
            model: forecast_tv_row(helpers, base["forecasts"][model], row["forecasts"][model], row["requested"])
            for model in MODEL_MAP
        }
        result.append(row)
    return result


def unit_mean_tv(helpers, expected_record_ids, neuron, record_rows_by_key, model, requested):
    if not requested:
        return {"status": "not_requested_smoke", "tv_mean": None}
    values = []
    for record_id in expected_record_ids:
        item = record_rows_by_key[(record_id, neuron)]["source_scenario_vs_full_source_tv"][model]
        if item["status"] != "defined":
            return {"status": "undefined_expected_repeat", "tv_mean": None}
        values.append(Fraction(item["tv"]["exact"]))
    if not values:
        return {"status": "undefined_expected_repeat", "tv_mean": None}
    return {"status": "defined", "tv_mean": rational(helpers, sum(values, Fraction()) / len(values))}


def add_unit_tv(helpers, unit_rows, record_rows):
    record_map = {(row["record_id"], row["neuron"]): row for row in record_rows}
    updated = []
    for unit in unit_rows:
        row = dict(unit)
        row["source_scenario_vs_full_source_tv"] = {
            model: unit_mean_tv(
                helpers, unit["expected_record_ids"], unit["neuron"], record_map,
                model, unit["requested"]
            )
            for model in MODEL_MAP
        }
        updated.append(row)
    return updated


def build_record_and_unit_rows(helpers, cached, units, triple_map, fold_map, conditional_by_fold, requested_animals):
    record_rows = []
    requested_set = set(requested_animals)
    for triple in cached["triple_rows"]:
        unit_id = helpers.fold_id_for(triple["animal"], triple["anesthesia"], triple["neuron"])
        conditional = conditional_by_fold[unit_id]
        record_rows.append(helpers.make_record_row(triple, triple["animal"] in requested_set, conditional))
    by_key = {(row["record_id"], row["neuron"]): row for row in record_rows}
    if len(by_key) != 80:
        raise ValueError("scenario record rows do not retain all 80 fixed slots")
    unit_rows = [
        helpers.summarize_unit(unit, by_key, unit["animal"] in requested_set)
        for unit in units
    ]
    if len(unit_rows) != 76:
        raise ValueError("scenario unit rows do not retain all 76 fixed slots")
    return record_rows, unit_rows


def add_full_source_reference_fields(record_rows, unit_rows):
    records = []
    for source_row in record_rows:
        row = dict(source_row)
        row["source_scenario_vs_full_source_tv"] = {
            model: {"status": "full_source_reference", "tv": None}
            for model in MODEL_MAP
        }
        records.append(row)
    units = []
    for source_row in unit_rows:
        row = dict(source_row)
        row["source_scenario_vs_full_source_tv"] = {
            model: {"status": "full_source_reference", "tv_mean": None}
            for model in MODEL_MAP
        }
        units.append(row)
    return records, units


def verify_full_source_parity(helpers, record_rows, unit_rows, baseline):
    old_records = {(row["record_id"], row["neuron"]): row for row in baseline["record_rows"]}
    old_units = {row["unit_id"]: row for row in baseline["unit_rows"]}
    for row in record_rows:
        if not row["requested"]:
            continue
        old = old_records[(row["record_id"], row["neuron"])]
        for model in MODEL_MAP:
            new_forecast = row["forecasts"][model]
            old_name = {"history": "history", "current": "current", "future_prior": "future_prior"}[model]
            old_forecast = old["forecasts"][old_name]
            if new_forecast["status"] != old_forecast["status"]:
                raise ValueError(f"baseline forecast status parity failed: {model}/{row['record_id']}")
            if helpers.exact_probability_map(new_forecast["probabilities"]) != helpers.exact_probability_map(old_forecast["probabilities"]):
                raise ValueError(f"baseline exact probability parity failed: {model}/{row['record_id']}")
            new_brier, old_brier = new_forecast["brier"], old_forecast["brier"]
            if (new_brier is None) != (old_brier is None):
                raise ValueError(f"baseline Brier support parity failed: {model}/{row['record_id']}")
            if new_brier is not None and Fraction(new_brier["exact"]) != Fraction(old_brier["exact"]):
                raise ValueError(f"baseline exact Brier parity failed: {model}/{row['record_id']}")
    for unit in unit_rows:
        if not unit["requested"]:
            continue
        old = old_units[unit["unit_id"]]
        if old["expected_record_ids"] != unit["expected_record_ids"]:
            raise ValueError("baseline expected-repeat parity failed")
        for model in MODEL_MAP:
            new = unit[model]
            old_model = old[model]
            if new["status"] != old_model["status"]:
                raise ValueError(f"baseline unit support parity failed: {model}/{unit['unit_id']}")
            if new["score_mean"] is not None and Fraction(new["score_mean"]["exact"]) != Fraction(old_model["score_mean"]["exact"]):
                raise ValueError(f"baseline exact unit-loss parity failed: {model}/{unit['unit_id']}")


def model_status(unit, model):
    return unit[model]["status"]


def fixed_common_domain(m0_unit_ids, baseline_units, scenario_units):
    """Mstar depends only on complete target/source support, never scores."""
    result = []
    for unit_id in m0_unit_ids:
        units = [baseline_units[unit_id]]
        units.extend(scenario[unit_id] for scenario in scenario_units)
        if all(
            all(model_status(unit, model) == "defined" for model in MODEL_MAP)
            for unit in units
        ):
            result.append(unit_id)
    return result


def risk_summary(helpers, unit_ids, units_by_id):
    values = {model: [] for model in MODEL_MAP}
    deltas = []
    for unit_id in unit_ids:
        unit = units_by_id[unit_id]
        if any(model_status(unit, model) != "defined" for model in MODEL_MAP):
            raise ValueError("risk summary mask contains an undefined complete-repeat unit")
        for model in MODEL_MAP:
            values[model].append(Fraction(unit[model]["score_mean"]["exact"]))
        deltas.append(values["history"][-1] - values["current"][-1])
    return {
        "unit_ids": list(unit_ids),
        "history": helpers.metric_summary(values["history"]),
        "current": helpers.metric_summary(values["current"]),
        "future_prior": helpers.metric_summary(values["future_prior"]),
        "delta": helpers.metric_summary(deltas),
        "delta_sign_counts": helpers.sign_counts(deltas),
    }


def coverage_on_m0(m0_unit_ids, unit_map, full_m0_ids):
    model_coverage = {}
    for model in MODEL_MAP:
        defined = [unit_id for unit_id in m0_unit_ids if model_status(unit_map[unit_id], model) == "defined"]
        undefined = [unit_id for unit_id in m0_unit_ids if model_status(unit_map[unit_id], model) != "defined"]
        by_status = defaultdict(list)
        for unit_id in undefined:
            by_status[model_status(unit_map[unit_id], model)].append(unit_id)
        model_coverage[model] = {
            "defined_unit_ids": defined,
            "defined_n": len(defined),
            "undefined_unit_ids": undefined,
            "undefined_unit_ids_by_status": {status: ids for status, ids in sorted(by_status.items())},
        }
    return {
        "unit_ids": list(m0_unit_ids),
        "fixed_full_M0_unit_ids": list(full_m0_ids),
        "requested_M0_unit_n": len(m0_unit_ids),
        "full_M0_unit_n": len(full_m0_ids),
        "not_requested_M0_unit_ids": [unit_id for unit_id in full_m0_ids if unit_id not in set(m0_unit_ids)],
        "models": model_coverage,
    }


def endpoint_domain(helpers, domain_name, unit_ids, units_by_id, record_rows_by_key, units_metadata):
    target_records = []
    all_prior_losses = []
    prior_defined = []
    prior_undefined = []
    for unit_id in unit_ids:
        unit_summary = units_by_id[unit_id]
        metadata = units_metadata[unit_id]
        for record_id in metadata["expected_record_ids"]:
            target_records.append(record_rows_by_key[(record_id, metadata["neuron"])])
        if unit_summary["future_prior"]["status"] == "defined":
            prior_defined.append(unit_id)
            all_prior_losses.append(Fraction(unit_summary["future_prior"]["score_mean"]["exact"]))
        else:
            prior_undefined.append(unit_id)
    counts = {str(state): 0 for state in CLASSES}
    known_s2 = []
    for row in target_records:
        value = row["states"]["S2"]
        if value is not None:
            counts[str(value)] += 1
            known_s2.append(value)
    expected_slots = sum(len(units_metadata[unit_id]["expected_record_ids"]) for unit_id in unit_ids)
    coverage_complete = bool(unit_ids) and len(known_s2) == expected_slots
    s2_constant = len(set(known_s2)) == 1 if coverage_complete and known_s2 else None
    if not unit_ids:
        guard = "unknown_empty_domain"
    elif not coverage_complete:
        guard = "unknown_incomplete_target"
    elif prior_undefined:
        guard = "unknown_prior_loss_undefined"
    elif all(loss == 0 for loss in all_prior_losses):
        guard = "observed_zero_prior_loss_ceiling"
    else:
        guard = "not_zero_prior_loss"
    return {
        "domain_name": domain_name,
        "domain_unit_ids": list(unit_ids),
        "domain_record_ids": [row["record_id"] for row in target_records],
        "s2_class_counts": counts,
        "s2_record_n": len(known_s2),
        "expected_s2_record_n": expected_slots,
        "s2_coverage_complete": coverage_complete,
        "s2_constant": s2_constant,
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


def support_id_lists(requested_unit_ids, unit_metadata, triple_map, baseline_units, scenario_units):
    data_missing = []
    original_h_undefined = []
    scenario_h_undefined = []
    scenario_c_undefined = []
    both_undefined = []
    for unit_id in requested_unit_ids:
        metadata = unit_metadata[unit_id]
        records = [triple_map[(record_id, metadata["neuron"])] for record_id in metadata["expected_record_ids"]]
        if any(
            triple["status"] != "supported" or any(triple["states"][name] is None for name in ("S0", "S1", "S2"))
            for triple in records
        ):
            data_missing.append(unit_id)
        if baseline_units[unit_id]["history"]["status"] != "defined":
            original_h_undefined.append(unit_id)
        if scenario_units[unit_id]["history"]["status"] != "defined":
            scenario_h_undefined.append(unit_id)
        if scenario_units[unit_id]["current"]["status"] != "defined":
            scenario_c_undefined.append(unit_id)
        if (scenario_units[unit_id]["history"]["status"] != "defined"
                and scenario_units[unit_id]["current"]["status"] != "defined"):
            both_undefined.append(unit_id)
    return {
        "data_missing": data_missing,
        "original_history_undefined": original_h_undefined,
        "scenario_history_undefined": scenario_h_undefined,
        "scenario_current_undefined": scenario_c_undefined,
        "scenario_history_and_current_both_undefined": both_undefined,
    }
def scenario_action_counts(source_rows):
    counts = {"deleted": 0, "already_target_held_out": 0, "not_eligible": 0, "not_requested_smoke": 0}
    for row in source_rows:
        counts[row["source_action"]] += 1
        if row["source_action"] == "deleted":
            if row["removed_source_record_n"] < 1 or Fraction(row["removed_contribution_mass"]["exact"]) <= 0:
                raise ValueError("deleted action did not remove positive source mass")
        elif row["source_action"] in ("already_target_held_out", "not_eligible"):
            if row["removed_source_record_n"] != 0 or Fraction(row["removed_contribution_mass"]["exact"]) != 0:
                raise ValueError("no-op action changed source mass")
    if sum(counts.values()) != 76:
        raise ValueError("source-action counts do not retain all 76 fixed slots")
    return {
        **counts,
        "affected_applicable_target_unit_n": counts["deleted"],
        "no_op_target_unit_n": counts["already_target_held_out"] + counts["not_eligible"],
        "not_requested_target_unit_n": counts["not_requested_smoke"],
        "applicability_basis": "Original eligible donor with positive removed mass; never forecast or score change.",
    }


def build_scenario_stratum_row(helpers, anesthesia, neuron, full_m0_ids, m0_ids, mstar_ids,
                               scenario_units, baseline_units, scenario_records_by_key,
                               units_metadata, triple_map, scenario_source_by_id):
    m0_coverage = coverage_on_m0(m0_ids, scenario_units, full_m0_ids)
    scenario_endpoint_m0 = endpoint_domain(
        helpers, "M0", m0_ids, scenario_units, scenario_records_by_key, units_metadata
    )
    scenario_endpoint_mstar = endpoint_domain(
        helpers, "Mstar", mstar_ids, scenario_units, scenario_records_by_key, units_metadata
    )
    source_active = any(
        scenario_source_by_id[unit_id]["source_action"] == "deleted"
        for unit_id in mstar_ids
    )
    risk = risk_summary(helpers, mstar_ids, scenario_units)
    requested_unit_ids = [
        unit_id for unit_id, metadata in units_metadata.items()
        if metadata["anesthesia"] == anesthesia
        and metadata["neuron"] == neuron
        and scenario_units[unit_id]["requested"]
    ]
    return {
        "anesthesia": anesthesia,
        "neuron": neuron,
        "M0_coverage": m0_coverage,
        "M0_endpoint": scenario_endpoint_m0,
        "Mstar_unit_ids": list(mstar_ids),
        "Mstar_endpoint": scenario_endpoint_mstar,
        "Mstar_scenario_risk": risk,
        "Mstar_source_scenario_active": source_active,
        "Mstar_source_scenario_status": "active_applicable_deletion" if source_active else "no_op_on_Mstar",
        "support_ids": support_id_lists(
            requested_unit_ids, units_metadata, triple_map, baseline_units, scenario_units
        ),
    }


def finite_active_range(helpers, scenario_risks, active_ids):
    result = {}
    for metric in ("history", "current", "future_prior", "delta"):
        means = []
        for scenario_id in active_ids:
            summary = scenario_risks[scenario_id][metric]
            if summary["n"] > 0:
                means.append(Fraction(summary["mean"]["exact"]))
        result[metric] = {
            "n_active_scenario_means": len(means),
            "min": rational(helpers, min(means)) if means else None,
            "max": rational(helpers, max(means)) if means else None,
        }
    return result


def build_stratum_envelopes(helpers, protocol, units, baseline_units, scenario_core, requested_animals,
                            triple_map, record_map):
    requested = set(requested_animals)
    unit_metadata = {unit["unit_id"]: unit for unit in units}
    baseline_by_stratum = {}
    scenario_by_id = {item["source_animal_id"]: item for item in scenario_core}
    scenario_unit_maps = {animal: item["unit_map"] for animal, item in scenario_by_id.items()}
    scenario_record_maps = {animal: item["record_map"] for animal, item in scenario_by_id.items()}
    full_m0 = protocol["fixed_analysis"]["M0_by_stratum"]
    m0_requested = {}
    mstar_by_stratum = {}
    for anesthesia in (0, 1):
        for neuron in NEURONS:
            key = f"AN{anesthesia}:{neuron}"
            ids = list(full_m0[key])
            requested_ids = [unit_id for unit_id in ids if unit_metadata[unit_id]["animal"] in requested]
            m0_requested[key] = requested_ids
            mstar_by_stratum[key] = fixed_common_domain(
                requested_ids, baseline_units, list(scenario_unit_maps.values())
            )
            baseline_by_stratum[key] = {
                "M0_ids": requested_ids,
                "Mstar_ids": mstar_by_stratum[key],
                "baseline_M0_risk": risk_summary(helpers, requested_ids, baseline_units),
                "baseline_Mstar_risk": risk_summary(helpers, mstar_by_stratum[key], baseline_units),
                "baseline_M0_endpoint": endpoint_domain(
                    helpers, "M0", requested_ids, baseline_units, record_map, unit_metadata
                ),
                "baseline_Mstar_endpoint": endpoint_domain(
                    helpers, "Mstar", mstar_by_stratum[key], baseline_units, record_map, unit_metadata
                ),
            }
    per_scenario_strata = {}
    for animal, item in scenario_by_id.items():
        scenario_strata = []
        for anesthesia in (0, 1):
            for neuron in NEURONS:
                key = f"AN{anesthesia}:{neuron}"
                scenario_strata.append(build_scenario_stratum_row(
                    helpers, anesthesia, neuron, full_m0[key], m0_requested[key],
                    mstar_by_stratum[key], item["unit_map"], baseline_units,
                    item["record_map"], unit_metadata, triple_map, item["source_map"]
                ))
        per_scenario_strata[animal] = scenario_strata
    envelopes = []
    for anesthesia in (0, 1):
        for neuron in NEURONS:
            key = f"AN{anesthesia}:{neuron}"
            mstar_ids = mstar_by_stratum[key]
            active_ids = []
            no_op_ids = []
            raw_values = []
            delta_mean_baseline = baseline_by_stratum[key]["baseline_Mstar_risk"]["delta"]["mean"]
            for animal in protocol["scenario_design"]["source_animal_ids"]:
                scenario_stratum = next(
                    row for row in per_scenario_strata[animal]
                    if row["anesthesia"] == anesthesia and row["neuron"] == neuron
                )
                active = scenario_stratum["Mstar_source_scenario_active"]
                (active_ids if active else no_op_ids).append(animal)
                risk = scenario_stratum["Mstar_scenario_risk"]
                raw_values.append({
                    "source_animal_id": animal,
                    "status": "active_applicable_deletion" if active else "no_op_on_Mstar",
                    "risk": risk,
                })
            risks_by_scenario = {
                row["source_animal_id"]: row["risk"]
                for row in raw_values
            }
            envelopes.append({
                "anesthesia": anesthesia,
                "neuron": neuron,
                "M0_unit_ids": baseline_by_stratum[key]["M0_ids"],
                "Mstar_unit_ids": mstar_ids,
                "baseline_M0_risk": baseline_by_stratum[key]["baseline_M0_risk"],
                "baseline_Mstar_risk": baseline_by_stratum[key]["baseline_Mstar_risk"],
                "baseline_M0_endpoint": baseline_by_stratum[key]["baseline_M0_endpoint"],
                "baseline_Mstar_endpoint": baseline_by_stratum[key]["baseline_Mstar_endpoint"],
                "baseline_Mstar_delta_status": (
                    "empty_domain" if delta_mean_baseline is None else
                    "baseline_negative_on_Mstar" if Fraction(delta_mean_baseline["exact"]) < 0 else
                    "baseline_nonnegative_on_Mstar_not_deletion_induced_flip"
                ),
                "scenario_envelope": {
                    "kind": "finite_predeclared_cohort_enumeration_not_confidence_interval",
                    "active_definition": "At least one Mstar unit's original fold was eligible for this source animal; independent of outcome changes.",
                    "active_source_scenario_ids": active_ids,
                    "no_op_source_scenario_ids": no_op_ids,
                    "all_raw_scenario_risk_values": raw_values,
                    "finite_active_range": finite_active_range(helpers, risks_by_scenario, active_ids),
                    "is_confidence_interval": False,
                    "no_active_scenario_status": "no_effective_perturbation_on_Mstar" if not active_ids else None,
                },
                "envelope_definition": "Raw finite enumeration; baseline is separate; all no-op scenario values are retained but are not treated as independent perturbations.",
            })
    return per_scenario_strata, envelopes


def build_source_sensitivity_result(protocol, receipt, actual_inputs, phase, helpers):
    cached, fold_map, triple_map, consistency_record_map, units, baseline = validate_cached_inputs(protocol, helpers)
    del consistency_record_map
    requested_animals = list(SMOKE_ANIMALS) if phase == "smoke" else sorted({unit["animal"] for unit in units}, key=int)
    original_joint_by_fold = {}
    original_conditionals_by_fold = {}
    source_inventory = []
    for unit in units:
        fold = fold_map[unit["unit_id"]]
        joint = helpers.joint_from_cached_fold(fold)
        conditionals = helpers.derive_conditionals(joint)
        validate_fold_contributions(fold, joint)
        original_joint_by_fold[unit["unit_id"]] = joint
        original_conditionals_by_fold[unit["unit_id"]] = conditionals
        source_inventory.append(source_inventory_row(helpers, fold, joint, conditionals))
    baseline_records, baseline_units_rows = build_record_and_unit_rows(
        helpers, cached, units, triple_map, fold_map,
        original_conditionals_by_fold, requested_animals
    )
    verify_full_source_parity(helpers, baseline_records, baseline_units_rows, baseline)
    baseline_records, baseline_units_rows = add_full_source_reference_fields(
        baseline_records, baseline_units_rows
    )
    baseline_record_map = {(row["record_id"], row["neuron"]): row for row in baseline_records}
    baseline_unit_map = {row["unit_id"]: row for row in baseline_units_rows}
    if len(baseline_record_map) != 80 or len(baseline_unit_map) != 76:
        raise ValueError("full-source baseline does not preserve fixed slots")

    scenario_core = []
    requested_set = set(requested_animals)
    for scenario_animal in protocol["scenario_design"]["source_animal_ids"]:
        source_rows = []
        conditionals_by_fold = {}
        source_map = {}
        for unit in units:
            unit_id = unit["unit_id"]
            fold = fold_map[unit_id]
            requested = unit["animal"] in requested_set
            row, scenario_conditionals = source_scenario_row(
                helpers, unit, fold, original_joint_by_fold[unit_id],
                original_conditionals_by_fold[unit_id], scenario_animal, requested
            )
            source_rows.append(row)
            source_map[unit_id] = row
            conditionals_by_fold[unit_id] = (
                scenario_conditionals if requested else original_conditionals_by_fold[unit_id]
            )
        scenario_records, scenario_unit_rows = build_record_and_unit_rows(
            helpers, cached, units, triple_map, fold_map,
            conditionals_by_fold, requested_animals
        )
        scenario_records = add_scenario_record_diagnostics(
            helpers, scenario_records, baseline_records, source_map
        )
        scenario_unit_rows = add_unit_tv(helpers, scenario_unit_rows, scenario_records)
        record_map = {(row["record_id"], row["neuron"]): row for row in scenario_records}
        unit_map = {row["unit_id"]: row for row in scenario_unit_rows}
        if len(record_map) != 80 or len(unit_map) != 76:
            raise ValueError("scenario failed to retain fixed record/unit slots")
        scenario_core.append({
            "source_animal_id": scenario_animal,
            "source_action_counts": scenario_action_counts(source_rows),
            "source_rows": source_rows,
            "source_map": source_map,
            "record_rows": scenario_records,
            "record_map": record_map,
            "unit_rows": scenario_unit_rows,
            "unit_map": unit_map,
        })

    scenario_strata, stratum_envelopes = build_stratum_envelopes(
        helpers, protocol, units, baseline_unit_map, scenario_core,
        requested_animals, triple_map, baseline_record_map
    )
    scenario_results = []
    for item in scenario_core:
        scenario_results.append({
            "source_animal_id": item["source_animal_id"],
            "source_action_counts": item["source_action_counts"],
            "source_folds": item["source_rows"],
            "record_rows": item["record_rows"],
            "unit_rows": item["unit_rows"],
            "stratum_rows": scenario_strata[item["source_animal_id"]],
        })
    actual_slots = {
        "record_rows": len(baseline_records),
        "unit_rows": len(baseline_units_rows),
        "stratum_rows": len(stratum_envelopes),
        "source_scenario_n": len(scenario_results),
    }
    if actual_slots != {"record_rows": 80, "unit_rows": 76, "stratum_rows": 8, "source_scenario_n": 17}:
        raise ValueError("fixed top-level slot counts differ from protocol")
    result = {
        "schema": "toyoshima_source_sensitivity_results_v1",
        "status": "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
        "phase": phase,
        "explicit_go": True,
        "provenance": {
            "protocol_path": PROTOCOL_PATH,
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "schema_path": SCHEMA_PATH,
            "schema_sha256": sha256(SCHEMA_PATH),
            "card_path": CARD_PATH,
            "card_sha256": sha256(CARD_PATH),
            "code_sha256": sha256(CODE_PATH),
            "tests_sha256": sha256(TEST_PATH),
            "input_receipt_path": RECEIPT_PATH,
            "input_receipt_sha256": sha256(RECEIPT_PATH),
            "input_artifacts": [
                {"name": name, "path": spec["path"], "sha256": spec["sha256"]}
                for name, spec in protocol["input_artifacts"].items()
            ],
            "shared_helper_dependency": protocol["shared_helper_dependency"],
            "shared_helper_calls": protocol["shared_helper_dependency"]["allowed_pure_functions"],
        },
        "requested_target_animals": requested_animals,
        "fixed_slots": {
            "record_rows": 80, "unit_rows": 76, "stratum_rows": 8,
            "source_scenario_n": len(scenario_results),
        },
        "source_scenario_ids": list(protocol["scenario_design"]["source_animal_ids"]),
        "fixed_M0_by_stratum": protocol["fixed_analysis"]["M0_by_stratum"],
        "source_inventory": source_inventory,
        "full_source_baseline": {
            "record_rows": baseline_records,
            "unit_rows": baseline_units_rows,
        },
        "scenario_results": scenario_results,
        "stratum_summaries": stratum_envelopes,
        "execution": {
            "python": platform.python_version(),
            "bytecode_disabled": sys.dont_write_bytecode,
            "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
            "M0_full_ids_n": sum(len(ids) for ids in protocol["fixed_analysis"]["M0_by_stratum"].values()),
            "M0_requested_intersection_n": sum(len(row["M0_unit_ids"]) for row in stratum_envelopes),
            "Mstar_requested_n": sum(len(row["Mstar_unit_ids"]) for row in stratum_envelopes),
            "all_scenarios_independent_from_original_J": True,
            "risk_envelope_is_confidence_interval": False,
            "standard_json_schema_validation": "NOT_CLAIMED; local JSON Pointer traversal is covered by the semantic test file.",
        },
    }
    return result


def write_result_create_only(path, result):
    destination = ROOT / path
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Finite-cohort source-animal sensitivity for cached Toyoshima conditional histories")
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--freeze-input-receipt", action="store_true")
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--director-metadata-freeze", action="store_true")
    args = parser.parse_args(argv)
    protocol = load_protocol()
    if args.freeze_input_receipt:
        if args.phase is not None or args.go:
            parser.error("receipt freeze and scored phase cannot be combined")
        receipt = freeze_input_receipt(protocol, args.reviewed, args.director_metadata_freeze)
        print(json.dumps({"status": receipt["status"], "receipt_path": RECEIPT_PATH}, ensure_ascii=False))
        return 0
    if args.phase is None:
        parser.error("choose --phase smoke/full or --freeze-input-receipt")
    if args.reviewed or args.director_metadata_freeze:
        parser.error("review/freeze flags are only accepted with --freeze-input-receipt")
    receipt, actual = check_scored_gate(protocol, args.phase, args.go)
    helpers = load_helpers(protocol)
    result = build_source_sensitivity_result(protocol, receipt, actual, args.phase, helpers)
    output_path = OUTPUT_PATHS[args.phase]
    write_result_create_only(output_path, result)
    print(json.dumps({
        "status": result["status"], "phase": args.phase,
        "result_path": output_path, "scenario_n": len(result["scenario_results"]),
        "record_slots": result["fixed_slots"]["record_rows"],
        "unit_slots": result["fixed_slots"]["unit_rows"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

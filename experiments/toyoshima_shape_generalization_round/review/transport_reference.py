#!/usr/bin/env python3
"""Independent expected-side primitives for the frozen cross-AN transport card.

This module reuses only the completed matched_eta reference boundary, its pinned
Gate4/data/G helpers, and frozen legacy P job/density primitives. It never
imports transport producer fit, score, or selector code. Real source-plan
payload hashing/loading is only reachable through explicit later-release APIs;
import and --self-check remain data-free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import copy
import os
import time
from datetime import datetime, timezone
import sys
import traceback
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_shape_generalization_round.review import matched_eta_reference as a

ROOT = a.ROOT
TRANSPORT_ROOT = ROOT / "experiments/toyoshima_shape_generalization_round/transport"
TRANSPORT_PROTOCOL = TRANSPORT_ROOT / "protocol.json"
SOURCE_PLAN = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
SMOKE_EXPECTATIONS = TRANSPORT_ROOT / "smoke_expectations.json"
MAIN_DISPOSITION = ROOT / "experiments/toyoshima_shape_generalization_round/review/gate2_main_disposition.json"
PURE_CACHE_ROOT = TRANSPORT_ROOT / "cache"
A_REAL_BUNDLE_DIR = a.A_CARD_DIR / "real_run"
A_REAL_RELEASE_RECEIPT = ROOT / "experiments/toyoshima_shape_generalization_round/review/matched_eta_gate2_replay_release.json"
A_REAL_RELEASE_RECEIPT_SHA256 = "b9b5cc53aa1b61ad5eb9583037e394192fd1f83a50af5c5823d2cd6a96083ea9"
GATE3_POSTRUN_SCHEMA = "toyoshima_shape_generalization_transport_gate3_postrun_release_v1"
IMPLEMENTATION_RELEASE = TRANSPORT_ROOT / "implementation_release_receipt.json"
A_EXECUTION_RECEIPT = ROOT / "experiments/toyoshima_shape_generalization_round/review/matched_eta_gate2_execution_receipt.json"
TRANSPORT_PROTOCOL_SHA256 = "509ea3c9d55cc3bf4f061ed1006d55a116978521db58aed7591a2878db7319df"
SMOKE_EXPECTATIONS_SHA256 = "522872d3d7819dcd5eadec136cbff7469e96bebcbc648543c078b6996aa3a166"
FREEZE_MANIFEST_SHA256 = "1ff276f6ed3cbce0ce459c8a004686fe2da7615728779113c9dbc8f04aab16bf"
MAIN_DISPOSITION_SHA256 = "0dc1902bfc1d6241c0da1f8f2ebefb3f3c1829509105d8f7e2cd763f59e32ec6"
IMPLEMENTATION_RELEASE_SHA256 = "632667eb0261f764fb9346175ec6f86d49b7969c26dac7ad383a432e6ded7a82"
A_EXECUTION_RECEIPT_SHA256 = "f39cd53cc6231d7ae83b7e76a66a0fb63a523e8f477f1d87b86180e6db32ac94"
SOURCE_PLAN_SHA256 = "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe"
INPUT_IDENTITY = "b6d5cfe7cd179c25a65746dd6fbe93e17bca0da408d8371c2dc0329e592a9536"
A_REFERENCE_SHA256 = "c3bb69340665407fd578576843e2b849e4975b5f681477620d73a50d72a85ad2"
EXPECTED_DUAL_ANIMALS = ("15", "17")
EXPECTED_TARGET_ROWS = 1176
EXPECTED_TARGET_UNITS = 19
EXPECTED_TARGET_AN_MASSES = {"0": 10.0 / 17.0, "1": 7.0 / 17.0}
FIXED_TOLERANCES = dict(a.FIXED_TOLERANCES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_frozen_reference_pins() -> dict[str, str]:
    """Check named frozen files and the current metadata-only Gate2 bindings."""
    expected = {
        "experiments/toyoshima_shape_generalization_round/transport/protocol.json":
            TRANSPORT_PROTOCOL_SHA256,
        "experiments/toyoshima_shape_generalization_round/transport/smoke_expectations.json":
            SMOKE_EXPECTATIONS_SHA256,
        "experiments/toyoshima_state_sufficiency/source_plan.json": SOURCE_PLAN_SHA256,
        "experiments/toyoshima_shape_generalization_round/review/matched_eta_reference.py":
            A_REFERENCE_SHA256,
        "experiments/toyoshima_shape_generalization_round/review/gate2_main_disposition.json":
            MAIN_DISPOSITION_SHA256,
        "experiments/toyoshima_shape_generalization_round/transport/implementation_release_receipt.json":
            IMPLEMENTATION_RELEASE_SHA256,
        "experiments/toyoshima_shape_generalization_round/review/matched_eta_gate2_execution_receipt.json":
            A_EXECUTION_RECEIPT_SHA256,
        "experiments/toyoshima_shape_generalization_round/review/matched_eta_gate2_report_attempt3.json":
            "9d993c949c306f2f731cb501de8540b027a3263855cc026c01facde007ef37b5",
    }
    actual: dict[str, str] = {}
    mismatches: dict[str, dict[str, str]] = {}
    for relative, required in expected.items():
        path = ROOT / relative
        observed = sha256_file(path) if path.is_file() else "missing"
        actual[relative] = observed
        if observed != required:
            mismatches[relative] = {"expected": required, "actual": observed}
    if mismatches:
        raise ValueError("named frozen/control bindings differ: "
                         + json.dumps(mismatches, sort_keys=True))
    release = json.loads(IMPLEMENTATION_RELEASE.read_text(encoding="utf-8"))
    release_checks = {
        "status": release.get("status") == "IMPLEMENTATION_AND_SYNTHETIC_SMOKE_AUTHORIZED",
        "card": release.get("card") == "transport",
        "scope": release.get("scope")
                 == "transport_code_implementation_focused_tests_and_synthetic_only_full_cli_subprocess_smoke",
        "human_approval_claimed": release.get("human_approval_claimed") is False,
        "protocol_sha256": release.get("protocol_sha256") == TRANSPORT_PROTOCOL_SHA256,
        "freeze_manifest_sha256": release.get("freeze_manifest_sha256")
                                  == FREEZE_MANIFEST_SHA256,
        "main_disposition_sha256": release.get("main_disposition_sha256")
                                   == MAIN_DISPOSITION_SHA256,
        "gate2_execution_receipt_sha256": release.get("gate2_execution_receipt_sha256")
                                          == A_EXECUTION_RECEIPT_SHA256,
        "gate2_report_sha256": release.get("gate2_report_sha256")
                               == "9d993c949c306f2f731cb501de8540b027a3263855cc026c01facde007ef37b5",
    }
    if not all(release_checks.values()):
        raise ValueError("current B implementation-release bindings mismatch: "
                         + json.dumps(release_checks, sort_keys=True))
    a.verify_legacy_code_pins()
    return actual


def enforce_runtime_boundary() -> None:
    """Require deterministic numeric execution and prohibit producer imports."""
    a.enforce_runtime_boundary()
    if os.environ.get("BLIS_NUM_THREADS") != "1":
        raise RuntimeError("BLIS_NUM_THREADS must be set to 1 for B reference runs")
    forbidden = [
        name for name in sys.modules
        if name.startswith("experiments.toyoshima_shape_generalization_round.transport.")
        and not name.startswith(
            "experiments.toyoshima_shape_generalization_round.transport_reference")
    ]
    if forbidden:
        raise RuntimeError("transport producer modules loaded in independent reference: "
                           + ", ".join(sorted(forbidden)))


def _opposite_anesthesia(target_anesthesia: str) -> str:
    target = str(target_anesthesia)
    if target not in {"0", "1"}:
        raise ValueError(f"unknown frozen AN stratum: {target}")
    return "1" if target == "0" else "0"


def expected_transport_source_pool(
    tables: Mapping[str, Any], target_anesthesia: str, target_animal: str,
) -> dict[str, Any]:
    """Compute S=A_s\{h} from physical animal labels, never record-ID arithmetic."""
    target_an = str(target_anesthesia)
    target = str(target_animal)
    source_an = _opposite_anesthesia(target_an)
    groups = a.gate4.old_data.animal_an_groups(tables)
    if target_an not in groups or source_an not in groups:
        raise ValueError("frozen AN roster is missing a required stratum")
    source_roster = tuple(str(animal) for animal in groups[source_an])
    target_roster = tuple(str(animal) for animal in groups[target_an])
    source_animals = tuple(animal for animal in source_roster if animal != target)
    if not source_animals:
        raise ValueError("transport source pool is empty")
    source_records = [str(rid) for rid in a.gate4.old_data.pool_records(
        tables, source_an, source_animals)]
    target_records = [str(rid) for rid in a.gate4.old_data.pool_records(
        tables, target_an, [target])]
    bad_source = [rid for rid in source_records
                  if str(tables["anesthesia"][rid]) != source_an
                  or str(tables["animals"][rid]) not in source_animals
                  or str(tables["animals"][rid]) == target]
    bad_target = [rid for rid in target_records
                  if str(tables["anesthesia"][rid]) != target_an
                  or str(tables["animals"][rid]) != target]
    if bad_source or bad_target:
        raise ValueError("cross-AN pool labels violate source/target physical-animal boundary")
    return {
        "target_anesthesia": target_an,
        "target_animal": target,
        "source_anesthesia": source_an,
        "source_roster": list(source_roster),
        "target_roster": list(target_roster),
        "source_animals": list(source_animals),
        "source_records": source_records,
        "target_records": target_records,
        "target_excluded_from_source": target in source_roster,
        "source_records_exclude_target_physical_animal": all(
            str(tables["animals"][rid]) != target for rid in source_records),
        "source_record_ids_are_not_used_as_animal_ids": True,
    }


def enumerate_transport_pool_plan(tables: Mapping[str, Any]) -> dict[str, Any]:
    """Enumerate all 19 target units and deduplicate the six expected source pools."""
    groups = a.gate4.old_data.animal_an_groups(tables)
    targets = sorted(
        ((str(animal), str(anesthesia))
         for anesthesia, animals in groups.items() for animal in animals),
        key=lambda item: (int(item[1]), int(item[0]) if item[0].isdigit() else item[0]),
    )
    unit_rows: list[dict[str, Any]] = []
    pools: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for animal, target_an in targets:
        plan = expected_transport_source_pool(tables, target_an, animal)
        unit = f"{animal}|{target_an}"
        unit_rows.append({"unit": unit, **plan})
        key = (plan["source_anesthesia"], tuple(plan["source_animals"]))
        pools.setdefault(key, []).append(unit)
    cross_an = sorted(set(str(x) for x in groups.get("0", []))
                      & set(str(x) for x in groups.get("1", [])),
                      key=lambda value: int(value) if value.isdigit() else value)
    expected_pool_keys = {
        (an, tuple(str(x) for x in groups[an])) for an in ("0", "1")
    }
    expected_pool_keys.update(
        (an, tuple(x for x in (str(y) for y in groups[an]) if x != animal))
        for an in ("0", "1") for animal in EXPECTED_DUAL_ANIMALS
        if animal in groups[an]
    )
    unit_count_by_animal: dict[str, int] = defaultdict(int)
    for animals in groups.values():
        for animal in animals:
            unit_count_by_animal[str(animal)] += 1
    physical_animal_count = len(unit_count_by_animal)
    target_an_weight_masses = {
        anesthesia: math.fsum(
            1.0 / (physical_animal_count * unit_count_by_animal[str(animal)])
            for animal in groups[anesthesia])
        for anesthesia in ("0", "1")
    }
    return {
        "target_units": unit_rows,
        "target_unit_count": len(unit_rows),
        "unique_physical_animal_count": physical_animal_count,
        "cross_anesthesia_physical_animals": cross_an,
        "expected_target_an_weight_masses": target_an_weight_masses,
        "unique_source_pool_count": len(pools),
        "unique_source_pools": [
            {"source_anesthesia": anesthesia, "source_animals": list(pool),
             "target_units": sorted(pool_targets)}
            for (anesthesia, pool), pool_targets in sorted(
                pools.items(), key=lambda item: (item[0][0], item[0][1]))
        ],
        "ok": (len(unit_rows) == EXPECTED_TARGET_UNITS
               and physical_animal_count == 17
               and cross_an == list(EXPECTED_DUAL_ANIMALS)
               and all(math.isclose(
                   target_an_weight_masses[an], EXPECTED_TARGET_AN_MASSES[an],
                   rel_tol=1e-12, abs_tol=1e-15) for an in ("0", "1"))
               and set(pools) == expected_pool_keys and len(pools) == 6),
    }


def enumerate_nested_transport_coverage(
    tables: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconstruct the frozen nested pool closure from physical animal rosters."""
    groups = a.gate4.old_data.animal_an_groups(tables)
    pool_families: dict[str, list[dict[str, Any]]] = {}
    for anesthesia in ("0", "1"):
        roster = tuple(str(animal) for animal in groups[anesthesia])
        for level in range(5):
            family: list[dict[str, Any]] = []
            for excluded in combinations(roster, level):
                pool = tuple(animal for animal in roster if animal not in excluded)
                if level >= 3 and not set(excluded).intersection(EXPECTED_DUAL_ANIMALS):
                    continue
                if level == 2 and not set(excluded).intersection(EXPECTED_DUAL_ANIMALS):
                    # Pair stacks are required only below a transport-excluded dual animal.
                    continue
                family.append({
                    "source_anesthesia": anesthesia,
                    "excluded_physical_animals": list(excluded),
                    "pool_animals": list(pool),
                })
            pool_families[f"{anesthesia}:exclude_{level}"] = family
    full_pools = pool_families["0:exclude_0"] + pool_families["1:exclude_0"]
    outer_policies = [
        {"source_anesthesia": an, "excluded_physical_animals": [animal],
         "pool_animals": list(pool)}
        for an in ("0", "1")
        for animal in (str(x) for x in groups[an])
        for pool in [tuple(item for item in (str(y) for y in groups[an])
                           if item != animal)]
    ]
    pair_policies = [
        {"source_anesthesia": an, "excluded_physical_animals": list(excluded),
         "pool_animals": list(pool)}
        for an in ("0", "1")
        for excluded in combinations(tuple(str(x) for x in groups[an]), 2)
        for pool in [tuple(item for item in (str(y) for y in groups[an])
                           if item not in excluded)]
    ]
    triple_policies = pool_families["0:exclude_3"] + pool_families["1:exclude_3"]
    quad_candidate_pools = pool_families["0:exclude_4"] + pool_families["1:exclude_4"]
    pair_stacks = pool_families["0:exclude_2"] + pool_families["1:exclude_2"]
    all_triple_pools = [
        {"source_anesthesia": an, "excluded_physical_animals": list(excluded),
         "pool_animals": [animal for animal in (str(x) for x in groups[an])
                          if animal not in excluded]}
        for an in ("0", "1")
        for excluded in combinations(tuple(str(x) for x in groups[an]), 3)
    ]
    shape_stacks = full_pools + outer_policies + pair_stacks
    p_policies = full_pools + outer_policies + pair_policies + triple_policies
    candidate_pool_levels = (
        outer_policies, pair_policies, all_triple_pools, quad_candidate_pools,
    )
    candidate_fit_jobs = sum(len(level) * len(p_grid()) for level in candidate_pool_levels)
    total_pure_jobs = 2 + candidate_fit_jobs
    counts = {
        "shape_stacks": len(shape_stacks),
        "shape_stacks_by_family": {
            "full": len(full_pools), "outer": len(outer_policies),
            "dual_pair": len(pair_stacks),
        },
        "P_policies": len(p_policies),
        "P_policies_by_family": {
            "full": len(full_pools), "outer": len(outer_policies),
            "pair": len(pair_policies), "dual_triple": len(triple_policies),
        },
        "candidate_P_fit_jobs": candidate_fit_jobs,
        "selected_full_source_P_fit_jobs": len(full_pools),
        "unique_pure_P_fit_jobs": total_pure_jobs,
        "candidate_fit_pools_by_exclusion_level": {
            "1": len(outer_policies), "2": len(pair_policies),
            "3": len(all_triple_pools), "4_dual": len(quad_candidate_pools),
        },
    }
    expected = {
        "shape_stacks": 53, "P_policies": 221,
        "candidate_P_fit_jobs": 14550, "selected_full_source_P_fit_jobs": 2,
        "unique_pure_P_fit_jobs": 14552,
        "shape_stacks_by_family": {"full": 2, "outer": 19, "dual_pair": 32},
        "P_policies_by_family": {
            "full": 2, "outer": 19, "pair": 83, "dual_triple": 117,
        },
        "candidate_fit_pools_by_exclusion_level": {
            "1": 19, "2": 83, "3": 221, "4_dual": 259,
        },
    }
    return {
        "status": "ok" if counts == expected else "coverage_mismatch",
        "counts": counts,
        "expected_combinatorial_counts": expected,
        "counts_match_frozen_plan": counts == expected,
        "shape_stack_pools": shape_stacks,
        "P_policy_pools": p_policies,
        "candidate_fit_pools": {
            "exclude_1": outer_policies, "exclude_2": pair_policies,
            "exclude_3": all_triple_pools, "exclude_4_containing_dual": quad_candidate_pools,
        },
        "selected_full_source_pools": full_pools,
    }


def p_grid() -> tuple[tuple[float, float], ...]:
    """Frozen rho-major, eta-minor P grid used by the old runner."""
    return tuple((float(rho), float(eta))
                 for rho in a.gate4.old_data.RHO_GRID
                 for eta in a.gate4.old_data.ETA_GRID)


def expected_p_fit_job(
    dataset: Mapping[str, Any], anesthesia: str, pool_animals: Sequence[str],
    rho: float, eta: float, *, transport_full_source: bool = False,
) -> dict[str, Any]:
    """Rebuild the frozen pure-P cache identity without calling any fit routine."""
    an = str(anesthesia)
    roster = tuple(str(animal) for animal in
                   a.gate4.old_data.animal_an_groups(dataset["tables"])[an])
    wanted = {str(animal) for animal in pool_animals}
    if not wanted.issubset(set(roster)):
        raise ValueError("P fit pool contains a physical animal outside its source AN")
    canonical = tuple(animal for animal in roster if animal in wanted)
    if len(canonical) != len(wanted):
        raise ValueError("P fit pool order contains duplicate physical animals")
    if transport_full_source:
        if canonical != roster:
            raise ValueError("transport_full_source job must use the complete source-AN roster")
        kind = "transport_full_source"
    else:
        if canonical == roster:
            raise ValueError("the frozen old pool-kind builder rejects a full-AN P job")
        kind = "outer" if len(canonical) == len(roster) - 1 else "inner"
    return a.gate4.old_runner._fit_job(
        dataset, kind, an, list(canonical), ("P", float(rho), float(eta)))


def validate_p_cache_payload(
    payload: Mapping[str, Any], expected_job: Mapping[str, Any], *,
    path: str, expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Check immutable P model metadata against a frozen pure-job identity."""
    job = dict(expected_job)
    schema = payload.get("schema")
    if schema not in {a.gate4.NEW_SCHEMA, a.gate4.LEGACY_SCHEMA}:
        raise ValueError(f"unexpected P cache schema at {path}: {schema}")
    checks = {
        "status": payload.get("status") == "ok",
        "key": payload.get("key") == job.get("key"),
        "anesthesia": str(payload.get("anesthesia")) == str(job.get("anesthesia")),
        "rho": payload.get("rho") == job.get("rho"),
        "eta": payload.get("eta") == job.get("eta"),
        "input_identity": payload.get("input_identity") == job.get("input_identity"),
        "code_identity": dict(payload.get("code_identity") or {})
                         == dict(job.get("code_identity") or {}),
        "pool_animals": [str(x) for x in payload.get("pool_animals", [])]
                        == [str(x) for x in job.get("pool_animals", [])],
        "source_records": [str(x) for x in payload.get("source_records", [])]
                          == [str(x) for x in job.get("source_records", [])],
        "model_present": isinstance(payload.get("model"), Mapping),
    }
    if schema == a.gate4.NEW_SCHEMA:
        checks["kind"] = payload.get("pool_kind", payload.get("kind")) == job.get("kind")
    actual_sha = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode("utf-8")).hexdigest()
    if expected_sha256 is not None:
        checks["declared_payload_digest"] = actual_sha == str(expected_sha256)
    if not all(checks.values()):
        raise ValueError("P cache payload does not match recomputed pure-job identity: "
                         + json.dumps({"path": path, "checks": checks}, sort_keys=True))
    return {"ok": True, "checks": checks, "payload_json_sha256": actual_sha,
            "path": str(path), "job_key": str(job["key"])}


def resolve_exact_p_cache(
    expected_job: Mapping[str, Any], cache_path: Path, *,
    expected_file_sha256: str | None = None,
) -> dict[str, Any]:
    """Hash then read one explicitly named old/new-root pure-P cache payload."""
    path = Path(cache_path).resolve()
    allowed_roots = (
        a.gate4.P_CACHE.resolve(), a.gate4.OLD_CACHE.resolve(),
        (TRANSPORT_ROOT / "cache" / "pure").resolve(),
    )
    matching_roots: list[Path] = []
    for root in allowed_roots:
        try:
            path.relative_to(root)
            matching_roots.append(root)
        except ValueError:
            continue
    if not matching_roots or not path.is_file():
        raise ValueError("P cache path is absent or outside the pinned old/new cache roots")
    is_new_root = matching_roots[-1] == allowed_roots[-1]
    if str(expected_job.get("kind")) == "transport_full_source" and not is_new_root:
        raise ValueError("new full-source P refit is not stored under the transport new-root cache")
    if not is_new_root and (
            expected_job.get("input_identity") != a.gate4.P_INPUT_IDENTITY
            or dict(expected_job.get("code_identity") or {}) != dict(a.gate4.P_CODE_IDENTITY)):
        raise ValueError("legacy P-cache reuse is not identity-eligible under frozen source code")
    file_sha = sha256_file(path)
    if expected_file_sha256 is not None and file_sha != str(expected_file_sha256):
        raise ValueError(f"P cache file whole-byte SHA mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    check = validate_p_cache_payload(payload, expected_job, path=str(path),
                                     expected_sha256=None)
    parts = a.gate4.p_model_parts(payload)
    return {"payload": payload, "parts": parts, "job": dict(expected_job),
            "cache_path": path.relative_to(ROOT).as_posix(),
            "cache_sha256": file_sha, "payload_check": check,
            "policy_identity": None}


def score_p_validation_fold(
    dataset: Mapping[str, Any], source_anesthesia: str,
    source_pool: Sequence[str], validation_animal: str,
    p_payloads_by_cell: Mapping[tuple[float, float], Mapping[str, Any] | None],
    *, nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] | None = None,
) -> dict[str, Any]:
    """Independently replay cached pure-P candidates on one source-only fold.

    No `_fit_pool`, `_validation_scores`, `_score_rows`, or selector is called.
    A previously classified unavailable fit or an unscoreable candidate remains
    unavailable; it never removes rows or reweights the surviving candidates.
    """
    an = str(source_anesthesia)
    animals = tuple(str(x) for x in source_pool)
    validation = str(validation_animal)
    if validation not in animals or len(animals) != len(set(animals)):
        raise ValueError("P CV validation animal must occur exactly once in its source pool")
    fit_animals = tuple(animal for animal in animals if animal != validation)
    if not fit_animals:
        raise ValueError("P CV fold has an empty source fit pool")
    grid = p_grid()
    if set((float(rho), float(eta)) for rho, eta in p_payloads_by_cell) != set(grid):
        raise ValueError("P CV fold does not provide exactly the frozen 25 P cells")
    tables = dataset["tables"]
    fit_records = [str(x) for x in a.gate4.old_data.pool_records(
        tables, an, list(fit_animals))]
    validation_records = [str(x) for x in a.gate4.old_data.pool_records(
        tables, an, [validation])]
    if not fit_records or not validation_records:
        raise ValueError("P CV fold lacks required fit or validation source records")
    if any(str(tables["anesthesia"][rid]) != an
           or str(tables["animals"][rid]) not in fit_animals for rid in fit_records):
        raise ValueError("P CV fit records cross the declared source-only boundary")
    if any(str(tables["anesthesia"][rid]) != an
           or str(tables["animals"][rid]) != validation for rid in validation_records):
        raise ValueError("P CV validation records cross the declared source-only boundary")
    nuisance_key = (an, fit_animals)
    if nuisance_cache is not None and nuisance_key in nuisance_cache:
        nuisance = nuisance_cache[nuisance_key]
    else:
        nuisance, _ = a.gate4.old_runner._fit_nuisance(
            a.gate4.old_background, dataset, fit_records)
        if nuisance_cache is not None:
            nuisance_cache[nuisance_key] = nuisance
    block = a.gate4.old_runner._block(
        dataset, validation_records, nuisance, a.gate4.old_background)
    expected_indices = [int(index) for rid in validation_records
                        for index in dataset["rows_by_record"].get(rid, [])]
    indices = np.asarray(block.get("indices", []), dtype=np.int64)
    if (block.get("status") != a.gate4.old_data.STATUS_OBSERVED
            or block.get("invalid_rows")
            or not np.array_equal(indices, np.asarray(expected_indices, dtype=np.int64))):
        raise ValueError("P CV validation fold has invalid or incomplete registered prefix support")
    available = np.asarray(block.get("target_available"), dtype=bool)
    y = np.asarray(block.get("Y"), dtype=np.float64)
    if (available.shape != (len(indices),) or not bool(available.all())
            or y.shape != (len(indices), len(a.gate4.old_data.PANEL_LABELS))
            or not np.isfinite(y).all()):
        raise ValueError("P CV validation fold has unavailable/nonfinite required target labels")
    xb = np.asarray(block["X_b"], dtype=np.float64)
    g = np.asarray(block["g"], dtype=np.float64)
    d = np.asarray(block["d"], dtype=np.float64)
    if not (len(xb) == len(g) == len(d) == len(y)):
        raise ValueError("P CV fold feature and response arrays do not share support")
    row_scores: dict[tuple[float, float], list[float] | None] = {}
    failures: dict[tuple[float, float], str] = {}
    record_ids = [str(dataset["rows"][int(index)]["record_id"]) for index in indices]
    for rho, eta in grid:
        cell = (rho, eta)
        payload = p_payloads_by_cell[cell]
        if payload is None:
            row_scores[cell] = None
            failures[cell] = "preclassified_P_fit_unavailable"
            continue
        response = y - (g + rho * d)
        try:
            density = a.gate4.p_conditional(
                a.gate4.p_model_parts(payload), xb, response)
            log_density = np.asarray(density["log_density"], dtype=np.float64)
            if log_density.shape != (len(indices),) or not np.isfinite(log_density).all():
                raise ValueError("conditional density is not finite on complete fold support")
            nll2 = -0.5 * log_density
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError, ValueError) as error:
            row_scores[cell] = None
            failures[cell] = f"independent_P_density_unavailable:{type(error).__name__}"
            continue
        by_record: dict[str, list[float]] = defaultdict(list)
        for record_id, value in zip(record_ids, nll2):
            by_record[record_id].append(float(value))
        if set(by_record) != set(validation_records):
            raise ValueError("P CV per-record support differs from frozen validation records")
        row_scores[cell] = [
            math.fsum(values) / len(values) for values in by_record.values()
        ]
    fold_scores = {
        cell: (math.fsum(values) / len(values) if values is not None else None)
        for cell, values in row_scores.items()
    }
    return {
        "status": "scored",
        "source_anesthesia": an,
        "source_pool_animals": list(animals),
        "fit_animals": list(fit_animals),
        "validation_animal": validation,
        "fit_records": fit_records,
        "validation_records": validation_records,
        "indices": indices,
        "scores_by_cell": fold_scores,
        "record_scores_by_cell": row_scores,
        "candidate_failures_by_cell": failures,
        "nuisance": nuisance,
    }


def select_p_policy_from_fold_scores(
    source_animals: Sequence[str],
    fold_scores_by_animal: Mapping[str, Mapping[tuple[float, float], float | None]],
) -> dict[str, Any]:
    """Apply the frozen 25-cell equal-validation-animal selection and tie rule."""
    animals = tuple(str(x) for x in source_animals)
    if not animals or len(animals) != len(set(animals)):
        raise ValueError("P policy selection requires an ordered unique source-animal roster")
    grid = p_grid()
    if set(str(x) for x in fold_scores_by_animal) != set(animals):
        return {"status": "unavailable", "reason": "incomplete_validation_animal_coverage",
                "expected_validation_animals": list(animals),
                "actual_validation_animals": sorted(str(x) for x in fold_scores_by_animal)}
    candidates: dict[tuple[float, float], float | None] = {}
    for cell in grid:
        fold_values: list[float] = []
        for animal in animals:
            fold = fold_scores_by_animal[str(animal)]
            value = fold.get(cell)
            if value is None or not math.isfinite(float(value)):
                fold_values = []
                break
            fold_values.append(float(value))
        candidates[cell] = (math.fsum(fold_values) / len(animals)
                            if len(fold_values) == len(animals) else None)
    valid = {cell: score for cell, score in candidates.items()
             if score is not None and math.isfinite(score)}
    if not valid:
        return {"status": "unavailable", "reason": "no_complete_P_candidate",
                "candidate_scores": candidates}
    selected = min(valid, key=lambda cell: (valid[cell], -cell[1], -cell[0]))
    return {"status": "selected", "selected": {"rho": selected[0], "eta": selected[1]},
            "selected_score": valid[selected], "candidate_scores": candidates,
            "validation_animal_order": list(animals),
            "aggregation": "equal source validation animals after equal-record fold means",
            "tie_rule": "minimum score; exact tie prefers larger eta then larger rho"}


def replay_p_policy_selection(
    dataset: Mapping[str, Any], source_anesthesia: str,
    source_animals: Sequence[str],
    p_payloads_by_fit_pool: Mapping[
        tuple[str, ...], Mapping[tuple[float, float], Mapping[str, Any] | None]
    ],
    *, nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] | None = None,
) -> dict[str, Any]:
    """Recompute source-only leave-one-animal-out P selection from cached models."""
    an = str(source_anesthesia)
    animals = tuple(str(animal) for animal in source_animals)
    if not animals or len(animals) != len(set(animals)):
        raise ValueError("P policy replay requires an ordered unique source-animal pool")
    roster = tuple(str(x) for x in a.gate4.old_data.animal_an_groups(dataset["tables"])[an])
    if any(animal not in roster for animal in animals):
        raise ValueError("P policy replay pool includes an animal outside its declared AN")
    expected_fit_pools = {
        tuple(animal for animal in animals if animal != validation)
        for validation in animals
    }
    normalized: dict[tuple[str, ...], Mapping[tuple[float, float], Mapping[str, Any] | None]] = {}
    for raw_pool, cells in p_payloads_by_fit_pool.items():
        pool = tuple(str(animal) for animal in raw_pool)
        if pool in normalized:
            raise ValueError("P policy replay input repeats a candidate fit pool")
        normalized[pool] = cells
    if set(normalized) != expected_fit_pools:
        return {
            "status": "unavailable", "reason": "incomplete_nested_fit_pool_coverage",
            "expected_fit_pools": [list(pool) for pool in sorted(expected_fit_pools)],
            "actual_fit_pools": [list(pool) for pool in sorted(normalized)],
        }
    folds: dict[str, Any] = {}
    scores_by_validation: dict[str, Mapping[tuple[float, float], float | None]] = {}
    for validation in animals:
        fit_pool = tuple(animal for animal in animals if animal != validation)
        payloads = normalized[fit_pool]
        if set((float(rho), float(eta)) for rho, eta in payloads) != set(p_grid()):
            return {
                "status": "unavailable", "reason": "incomplete_P_grid_for_nested_fit_pool",
                "validation_animal": validation, "fit_pool": list(fit_pool),
            }
        for rho, eta in p_grid():
            payload = payloads[(rho, eta)]
            if payload is None:
                continue
            expected_job = expected_p_fit_job(
                dataset, an, fit_pool, rho, eta)
            validate_p_cache_payload(
                payload, expected_job,
                path=f"<schema-adapted P cache for {an}/{fit_pool}/{rho}/{eta}>")
        fold = score_p_validation_fold(
            dataset, an, animals, validation, payloads,
            nuisance_cache=nuisance_cache)
        folds[validation] = fold
        scores_by_validation[validation] = fold["scores_by_cell"]
    selection = select_p_policy_from_fold_scores(animals, scores_by_validation)
    return {
        "status": selection.get("status"),
        "source_anesthesia": an,
        "source_animals": list(animals),
        "fit_pools_by_validation_animal": {
            validation: [animal for animal in animals if animal != validation]
            for validation in animals
        },
        "folds": folds,
        "selection": selection,
    }

def make_internal_source_policy(
    source_anesthesia: str, source_animals: Sequence[str], selected: Mapping[str, Any],
    job: Mapping[str, Any], policy_identity: str,
) -> dict[str, Any]:
    """Normalize an already-verified producer/legacy policy for A's pure stack builder."""
    animals = [str(x) for x in source_animals]
    return {
        "status": "ok", "anesthesia": str(source_anesthesia),
        "pool_animals": animals,
        "selected": {"rho": float(selected["rho"]), "eta": float(selected["eta"])},
        "policy_identity": str(policy_identity),
        "refit": {"status": "ok", "key": str(job["key"]),
                  "source_records": [str(x) for x in job["source_records"]]},
    }


def policy_runtime_cache_entry(
    dataset: Mapping[str, Any], policy: Mapping[str, Any], runtime: Mapping[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build A's runtime override only after exact selected-P lineage validation."""
    anesthesia = str(policy["anesthesia"])
    pool = tuple(str(x) for x in policy["pool_animals"])
    selected = policy.get("selected") or {}
    refit = policy.get("refit") or {}
    policy_identity = str(policy.get("policy_identity", ""))
    if policy.get("status") != "ok" or not policy_identity or not refit:
        raise ValueError("transport source P policy is not selected and identity-bound")
    roster = tuple(str(x) for x in
                   a.gate4.old_data.animal_an_groups(dataset["tables"])[anesthesia])
    expected_job = expected_p_fit_job(
        dataset, anesthesia, pool, float(selected["rho"]), float(selected["eta"]),
        transport_full_source=(pool == roster))
    runtime_job = runtime.get("job") or {}
    if (str(runtime_job.get("key")) != str(expected_job.get("key"))
            or str(refit.get("key")) != str(expected_job.get("key"))
            or str(runtime_job.get("anesthesia")) != anesthesia
            or [str(x) for x in runtime_job.get("pool_animals", [])] != list(pool)
            or float(runtime_job.get("rho")) != float(selected["rho"])
            or float(runtime_job.get("eta")) != float(selected["eta"])
            or runtime_job.get("kind") != expected_job.get("kind")
            or [str(x) for x in runtime_job.get("source_records", [])]
               != [str(x) for x in expected_job.get("source_records", [])]
            or [str(x) for x in refit.get("source_records", [])]
               != [str(x) for x in expected_job.get("source_records", [])]):
        raise ValueError("transport source P selected-refit identity/source records mismatch")
    payload = runtime.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("transport selected P cache payload is missing")
    validate_p_cache_payload(payload, expected_job,
                             path="<checked transport source P runtime>")
    key = (anesthesia, pool, str(refit["key"]), policy_identity)
    entry = dict(runtime)
    entry["parts"] = a.gate4.p_model_parts(payload)
    entry["policy_identity"] = policy_identity
    return key, entry

def rebuild_transport_source_oof_stack(
    dataset: Mapping[str, Any], source_anesthesia: str,
    source_animals: Sequence[str], source_policies: Sequence[Mapping[str, Any]],
    source_runtimes: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
    *, nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] | None = None,
) -> dict[str, Any]:
    """Rebuild one complete same-AN OOF stack using explicit P runtime overrides."""
    an = str(source_anesthesia)
    animals = tuple(str(x) for x in source_animals)
    policy_by_pool = {
        (str(policy["anesthesia"]), tuple(str(x) for x in policy["pool_animals"])): policy
        for policy in source_policies
    }
    if len(policy_by_pool) != len(source_policies):
        raise ValueError("transport OOF stack source P-policy list has duplicate pools")
    expected_pools = {(an, tuple(x for x in animals if x != validation))
                      for validation in animals}
    if set(policy_by_pool) != expected_pools:
        raise ValueError("transport OOF stack lacks exact nested source P-policy pool coverage")
    runtime_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    for key, policy in policy_by_pool.items():
        runtime = source_runtimes.get((key[0], key[1]))
        if runtime is None:
            raise ValueError(f"transport OOF stack lacks checked P runtime for {key}")
        cache_key, entry = policy_runtime_cache_entry(dataset, policy, runtime)
        runtime_cache[cache_key] = entry
    return a.rebuild_source_oof_stack(
        dataset, an, animals, list(policy_by_pool.values()),
        runtime_cache=runtime_cache, nuisance_cache=nuisance_cache)


def rebuild_transport_target_prediction(
    dataset: Mapping[str, Any], *, target_anesthesia: str, target_animal: str,
    source_anesthesia: str, source_animals: Sequence[str],
    source_policy: Mapping[str, Any], source_p_runtime: Mapping[str, Any],
    nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] | None = None,
) -> dict[str, Any]:
    """Predict target rows under source G/P while target AN is used only for lookup."""
    target_an, target = str(target_anesthesia), str(target_animal)
    source_an = str(source_anesthesia)
    animals = tuple(str(x) for x in source_animals)
    if source_an != _opposite_anesthesia(target_an):
        raise ValueError("transport policy source AN must be opposite target AN")
    expected_pool = expected_transport_source_pool(
        dataset["tables"], target_an, target)
    if (expected_pool["source_anesthesia"] != source_an
            or tuple(expected_pool["source_animals"]) != animals):
        raise ValueError("declared transport source pool differs from physical-animal exclusion rule")
    if (str(source_policy["anesthesia"]) != source_an
            or tuple(str(x) for x in source_policy["pool_animals"]) != animals):
        raise ValueError("P policy was not selected/fitted on the declared source-AN pool")
    runtime_job = source_p_runtime["job"]
    selected = source_policy["selected"]
    rho, eta = float(selected["rho"]), float(selected["eta"])
    if (str(runtime_job.get("anesthesia")) != source_an
            or [str(x) for x in runtime_job.get("pool_animals", [])] != list(animals)
            or [str(x) for x in runtime_job.get("source_records", [])]
               != expected_pool["source_records"]
            or float(runtime_job.get("rho")) != rho
            or float(runtime_job.get("eta")) != eta):
        raise ValueError("transport target P runtime source/hyperparameter lineage differs")
    tables = dataset["tables"]
    source_records = [str(x) for x in a.gate4.old_data.pool_records(
        tables, source_an, list(animals))]
    target_records = [str(x) for x in a.gate4.old_data.pool_records(
        tables, target_an, [target])]
    if source_records != expected_pool["source_records"]:
        raise ValueError("transport source records do not follow the ordered source-animal pool")
    if not source_records or not target_records:
        return {"status": "no_rows_for_source_or_target", "source_records": source_records,
                "target_records": target_records, "source_animals": list(animals),
                "target_animal": target, "source_anesthesia": source_an,
                "target_anesthesia": target_an}
    if any(str(tables["anesthesia"][rid]) != source_an
           or str(tables["animals"][rid]) not in animals
           or str(tables["animals"][rid]) == target for rid in source_records):
        raise ValueError("transport source training records cross AN or physical-animal boundary")
    if any(str(tables["anesthesia"][rid]) != target_an
           or str(tables["animals"][rid]) != target for rid in target_records):
        raise ValueError("transport target record lookup cross AN or physical-animal boundary")
    nuisance_key = (source_an, animals)
    try:
        if nuisance_cache is not None and nuisance_key in nuisance_cache:
            nuisance = nuisance_cache[nuisance_key]
        else:
            nuisance, _ = a.gate4.old_runner._fit_nuisance(
                a.gate4.old_background, dataset, source_records)
            if nuisance_cache is not None:
                nuisance_cache[nuisance_key] = nuisance
        block = a.gate4.old_runner._block(
            dataset, target_records, nuisance, a.gate4.old_background)
    except a.gate4.old_runner._background_errors(a.gate4.old_background) as error:
        return {
            "status": str(getattr(error, "status", type(error).__name__)),
            "failure_stage": "source_G_or_target_prefix",
            "source_anesthesia": source_an, "target_anesthesia": target_an,
            "source_animals": list(animals), "source_records": source_records,
            "target_animal": target, "target_records": target_records,
            "failure": str(error),
        }
    expected_indices = np.asarray(
        [int(index) for rid in target_records
         for index in dataset["rows_by_record"].get(rid, [])], dtype=np.int64)
    indices = np.asarray(block.get("indices", []), dtype=np.int64)
    invalid_rows = [dict(item) for item in block.get("invalid_rows", [])]
    if (block.get("status") != a.gate4.old_data.STATUS_OBSERVED
            or not np.array_equal(indices, expected_indices) or invalid_rows):
        return {
            "status": ("no_observable_prefix_rows" if indices.size == 0
                       else "invalid_or_incomplete_prefix_support"),
            "failure_stage": "source_G_or_target_prefix",
            "source_anesthesia": source_an, "target_anesthesia": target_an,
            "source_animals": list(animals), "source_records": source_records,
            "target_animal": target, "target_records": target_records,
            "expected_indices": expected_indices.tolist(), "indices": indices.tolist(),
            "invalid_rows": invalid_rows,
        }
    x_b = np.asarray(block["X_b"], dtype=np.float64)
    d = np.asarray(block["d"], dtype=np.float64)
    g = np.asarray(block["g"], dtype=np.float64)
    y = np.asarray(block["Y"], dtype=np.float64)
    available = np.asarray(block["target_available"], dtype=bool)
    if (len(x_b) != len(indices) or len(d) != len(indices) or len(g) != len(indices)
            or available.shape != (len(indices),) or not np.isfinite(x_b).all()
            or not np.isfinite(d).all() or not np.isfinite(g).all()):
        raise ValueError("transport target prefix feature arrays are invalid")
    rho = float(source_policy["selected"]["rho"])
    m_p = a.p_mean_from_legacy_payload(source_p_runtime["payload"], x_b, g, d, rho)
    if m_p.shape != y.shape or not np.isfinite(m_p).all():
        raise ValueError("transport source-P conditional mean is invalid")
    x0, x1 = a.build_features(x_b, a.prefix_features(dataset, indices), d)
    rows = dataset["rows"]
    row_keys = [
        {"index": int(index), "record_id": str(rows[int(index)]["record_id"]),
         "animal": str(rows[int(index)]["animal"]),
         "anesthesia": str(rows[int(index)]["anesthesia"]),
         "unit": str(rows[int(index)]["unit"]),
         "current": int(rows[int(index)]["current"]),
         "origin": int(rows[int(index)].get("origin", rows[int(index)]["current"])),
         "target": int(rows[int(index)]["target"])}
        for index in indices
    ]
    return {
        "status": "ok", "role": "transport_target",
        "source_anesthesia": source_an, "target_anesthesia": target_an,
        "source_animals": list(animals), "source_records": source_records,
        "target_animal": target, "target_records": target_records,
        "indices": indices, "expected_indices": expected_indices,
        "row_keys": row_keys, "Y": y, "target_available": available,
        "labels_complete": bool(available.all()),
        "prefix_complete": True, "X_b": x_b, "g": g, "d": d,
        "m_P": m_p, "e": y - m_p, "X0": x0, "X1": x1,
        "rho": rho, "eta": float(source_policy["selected"]["eta"]),
        "G_nuisance": nuisance,
        "P_refit_key": str(runtime_job["key"]),
        "P_cache_path": str(source_p_runtime.get("cache_path", "")),
        "P_cache_sha256": str(source_p_runtime.get("cache_sha256", "")),
    }


def score_shape_nll2(parameters: Mapping[str, Any], features: np.ndarray,
                     errors: np.ndarray) -> np.ndarray:
    """Use the pinned independent K=2 raw density including RMS Jacobian."""
    return a.shape_raw_nll2(parameters, features, errors)

def replay_transport_target_scores(
    dataset: Mapping[str, Any],
    predictions_by_unit: Mapping[str, Mapping[str, Any]],
    shape_parameters_by_unit: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Score all 19 targets under independently reconstructed source-P means.

    The input models are final serialized X0/X1 shape parameters, not producer
    score outputs. Row support and original target weights are reconstructed
    from the pinned data primitives; any unavailable row makes the fixed-weight
    result unavailable rather than triggering support renormalization.
    """
    plan = enumerate_transport_pool_plan(dataset["tables"])
    if not plan["ok"]:
        raise ValueError("transport target roster does not match the frozen 19-unit/6-pool plan")
    expected_units = [str(item["unit"]) for item in plan["target_units"]]
    if set(predictions_by_unit) != set(expected_units):
        raise ValueError("transport target predictions do not cover exactly the registered units")
    if set(shape_parameters_by_unit) != set(expected_units):
        raise ValueError("transport final shape models do not cover exactly the registered units")
    rows = dataset["rows"]
    if len(rows) != EXPECTED_TARGET_ROWS:
        raise ValueError("transport target replay requires all 1,176 registered row slots")
    weights = a.target_row_weights(rows, dataset["tables"])
    if weights.shape != (EXPECTED_TARGET_ROWS,):
        raise ValueError("independent target-weight rebuild returned incomplete support")
    score_x0: list[float | None] = [None] * len(rows)
    score_x1: list[float | None] = [None] * len(rows)
    error_rows = np.full((len(rows), 2), np.nan, dtype=np.float64)
    occupancy: dict[int, str] = {}
    duplicate_global_rows: set[int] = set()
    failures: list[dict[str, Any]] = []
    unit_checks: list[dict[str, Any]] = []
    for unit_plan in plan["target_units"]:
        unit = str(unit_plan["unit"])
        prediction = predictions_by_unit[unit]
        model_pair = shape_parameters_by_unit[unit]
        expected_indices = np.asarray(
            [int(index) for record in unit_plan["target_records"]
             for index in dataset["rows_by_record"].get(record, [])],
            dtype=np.int64,
        )
        if prediction.get("status") != "ok":
            failures.append({"unit": unit, "stage": "independent_target_rebuild",
                             "status": prediction.get("status")})
            continue
        indices = np.asarray(prediction.get("indices", []), dtype=np.int64)
        if (not np.array_equal(indices, expected_indices)
                or len(set(indices.tolist())) != len(indices)):
            failures.append({"unit": unit, "stage": "target_row_support",
                             "status": "missing_reordered_or_duplicate_rows",
                             "expected_indices": expected_indices.tolist(),
                             "actual_indices": indices.tolist()})
            continue
        if (str(prediction.get("target_anesthesia")) != str(unit_plan["target_anesthesia"])
                or str(prediction.get("target_animal")) != str(unit_plan["target_animal"])
                or str(prediction.get("source_anesthesia")) != str(unit_plan["source_anesthesia"])
                or [str(x) for x in prediction.get("source_animals", [])]
                   != unit_plan["source_animals"]
                or [str(x) for x in prediction.get("source_records", [])]
                   != unit_plan["source_records"]):
            failures.append({"unit": unit, "stage": "source_target_lineage",
                             "status": "wrong_source_or_target_domain"})
            continue
        for global_index in indices:
            index = int(global_index)
            if index in occupancy:
                duplicate_global_rows.add(index)
                failures.append({"unit": unit, "stage": "target_row_coverage",
                                 "status": "duplicate_global_row", "index": index})
            else:
                occupancy[index] = unit
        if set(model_pair) != {"X0", "X1"}:
            failures.append({"unit": unit, "stage": "shape_model_pair",
                             "status": "missing_X0_or_X1_final_model"})
            continue
        available = np.asarray(prediction.get("target_available"), dtype=bool)
        y = np.asarray(prediction.get("Y"), dtype=np.float64)
        m_p = np.asarray(prediction.get("m_P"), dtype=np.float64)
        e = np.asarray(prediction.get("e"), dtype=np.float64)
        x0 = np.asarray(prediction.get("X0"), dtype=np.float64)
        x1 = np.asarray(prediction.get("X1"), dtype=np.float64)
        if (available.shape != (len(indices),) or y.shape != (len(indices), 2)
                or m_p.shape != y.shape or e.shape != y.shape
                or x0.ndim != 2 or x1.ndim != 2
                or len(x0) != len(indices) or len(x1) != len(indices)
                or x1.shape[1] != x0.shape[1] + 2):
            failures.append({"unit": unit, "stage": "target_arrays",
                             "status": "invalid_feature_or_response_dimensions"})
            continue
        if (not np.isfinite(m_p).all()
                or not np.isfinite(x0).all() or not np.isfinite(x1).all()
                or not np.isfinite(y[available]).all()
                or not np.isfinite(e[available]).all()
                or not np.allclose(e[available], y[available] - m_p[available],
                                   rtol=0.0, atol=0.0)):
            failures.append({"unit": unit, "stage": "target_arrays",
                             "status": "nonfinite_or_inconsistent_shared_P_mean"})
            continue
        local_scores: dict[str, np.ndarray] = {}
        try:
            for model_name, feature_matrix in (("X0", x0), ("X1", x1)):
                local_scores[model_name] = np.asarray(
                    score_shape_nll2(
                        model_pair[model_name], feature_matrix[available], e[available]),
                    dtype=np.float64,
                )
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError, ValueError) as error:
            failures.append({"unit": unit, "stage": "independent_shape_density",
                             "status": type(error).__name__})
            continue
        if any(scores.shape != (int(available.sum()),) or not np.isfinite(scores).all()
               for scores in local_scores.values()):
            failures.append({"unit": unit, "stage": "independent_shape_density",
                             "status": "nonfinite_or_incomplete_NLL2"})
            continue
        for local_index, global_index in enumerate(indices):
            index = int(global_index)
            if (index not in duplicate_global_rows and occupancy.get(index) == unit
                    and available[local_index]):
                error_rows[index] = e[local_index]
        available_offsets = np.flatnonzero(available)
        for offset, local_index in enumerate(available_offsets):
            global_index = int(indices[int(local_index)])
            if global_index not in duplicate_global_rows:
                score_x0[global_index] = float(local_scores["X0"][offset])
                score_x1[global_index] = float(local_scores["X1"][offset])
        unit_checks.append({
            "unit": unit, "target_anesthesia": str(unit_plan["target_anesthesia"]),
            "source_anesthesia": str(unit_plan["source_anesthesia"]),
            "rows": int(len(indices)), "labels_available": bool(available.all()),
            "source_animals": list(unit_plan["source_animals"]),
            "shared_source_mean_rows": int(len(m_p)),
        })
    missing_indices = sorted(set(range(len(rows))) - set(occupancy))
    duplicate_rows = sorted(duplicate_global_rows)
    if missing_indices:
        failures.append({"stage": "target_row_coverage", "status": "missing_global_rows",
                         "indices": missing_indices})
    deltas = [
        (float(one) - float(zero))
        if zero is not None and one is not None else None
        for zero, one in zip(score_x0, score_x1)
    ]
    x0_nll2 = a.fixed_weight_mean(score_x0, weights.tolist())
    x1_nll2 = a.fixed_weight_mean(score_x1, weights.tolist())
    primary = a.fixed_weight_mean(deltas, weights.tolist())
    mse2 = (weighted_mse2(error_rows, weights)
            if np.isfinite(error_rows).all() and not failures else None)
    if all(value is not None for value in deltas):
        delta_array = np.asarray(deltas, dtype=np.float64)
        directions: dict[str, Any] = direction_summaries(rows, weights, delta_array)
        unit_descriptors: dict[str, Any] = unit_summaries(rows, weights, delta_array)
    else:
        unavailable = {
            "status": "unavailable_without_complete_fixed_support",
            "missing_row_scores": [index for index, value in enumerate(deltas)
                                   if value is None],
        }
        directions = unavailable
        unit_descriptors = unavailable
    mass_by_target_an = {
        anesthesia: math.fsum(float(weights[index]) for index, row in enumerate(rows)
                              if str(row["anesthesia"]) == anesthesia)
        for anesthesia in ("0", "1")
    }
    expected_masses_match = all(
        math.isclose(mass_by_target_an[anesthesia], EXPECTED_TARGET_AN_MASSES[anesthesia],
                     rel_tol=1e-12, abs_tol=1e-15)
        for anesthesia in ("0", "1")
    )
    if not expected_masses_match:
        failures.append({"stage": "target_weight_partition",
                         "status": "AN_target_weight_mass_mismatch",
                         "actual": mass_by_target_an,
                         "expected": EXPECTED_TARGET_AN_MASSES})
    return {
        "status": "scored" if not failures and primary is not None else "unavailable",
        "unit_count": len(unit_checks), "units": unit_checks,
        "row_count": len(rows), "covered_row_count": len(occupancy),
        "missing_row_indices": missing_indices, "duplicate_row_indices": duplicate_rows,
        "weight_sum": math.fsum(float(weight) for weight in weights),
        "weight_mass_by_target_anesthesia": mass_by_target_an,
        "weight_partition_matches_frozen_AN_masses": expected_masses_match,
        "NLL2_X0": x0_nll2, "NLL2_X1": x1_nll2,
        "primary_weighted_delta_NLL2_X1_minus_X0": primary,
        "MSE2_diagnostic_only": mse2,
        "directional_descriptors": directions,
        "unit_descriptors": unit_descriptors,
        "failures": failures,
        "row_weights": weights,
        "row_NLL2_X0": score_x0,
        "row_NLL2_X1": score_x1,
        "row_delta_NLL2_X1_minus_X0": deltas,
    }


def weighted_mse2(errors: np.ndarray, weights: np.ndarray) -> float:
    """Frozen transport-P MSE2 diagnostic; this result is never used for selection."""
    e = np.asarray(errors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if e.ndim != 2 or e.shape[1] != 2 or w.shape != (len(e),):
        raise ValueError("MSE2 inputs must be paired two-channel errors and fixed row weights")
    if not np.isfinite(e).all() or not np.isfinite(w).all():
        raise ValueError("MSE2 diagnostic inputs must be finite")
    return math.fsum(float(weight) * float(np.dot(row, row)) / 2.0
                     for weight, row in zip(w, e))


def direction_summaries(
    rows: Sequence[Mapping[str, Any]], weights: np.ndarray, deltas: np.ndarray,
) -> dict[str, Any]:
    """Return complete-support within-direction means and original mass separately."""
    w = np.asarray(weights, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    if (len(rows) != len(w) or d.shape != (len(rows),)
            or not np.isfinite(w).all() or not np.isfinite(d).all()):
        raise ValueError("direction summaries require complete finite fixed row support")
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        target_an = str(row["anesthesia"])
        source_an = _opposite_anesthesia(target_an)
        buckets[(source_an, target_an)].append(index)
    summaries: dict[str, Any] = {}
    for (source_an, target_an), indices in sorted(buckets.items()):
        mass = math.fsum(float(w[index]) for index in indices)
        contribution = math.fsum(float(w[index]) * float(d[index]) for index in indices)
        summaries[f"AN{source_an}->AN{target_an}"] = {
            "rows": len(indices), "original_weight_mass": mass,
            "global_primary_contribution": contribution,
            "within_direction_weighted_mean": contribution / mass if mass else None,
        }
    return summaries


def unit_summaries(
    rows: Sequence[Mapping[str, Any]], weights: np.ndarray, deltas: np.ndarray,
) -> dict[str, Any]:
    """Return complete-support unit means and original global-weight mass."""
    w = np.asarray(weights, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    if (len(rows) != len(w) or d.shape != (len(rows),)
            or not np.isfinite(w).all() or not np.isfinite(d).all()):
        raise ValueError("unit summaries require complete finite fixed row support")
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[str(row["unit"])].append(index)
    summaries: dict[str, Any] = {}
    for unit, indices in sorted(buckets.items()):
        mass = math.fsum(float(w[index]) for index in indices)
        contribution = math.fsum(float(w[index]) * float(d[index]) for index in indices)
        summaries[unit] = {
            "rows": len(indices), "original_weight_mass": mass,
            "global_primary_contribution": contribution,
            "within_unit_weighted_mean": contribution / mass if mass else None,
        }
    return summaries


def source_policy_identity_from_payload(identity_payload: Mapping[str, Any],
                                       declared_identity: str) -> dict[str, Any]:
    """Verify a schema-adapted frozen identity payload without producer logic."""
    digest = canonical_json_sha256(identity_payload)
    return {"ok": digest == str(declared_identity),
            "actual": str(declared_identity), "recomputed": digest,
            "identity_payload": dict(identity_payload)}


def _require_postrun_release_bindings(bindings: Mapping[str, Any]) -> None:
    expected = {
        "postrun_release_authorized": True,
        "transport_protocol_sha256": TRANSPORT_PROTOCOL_SHA256,
        "freeze_manifest_sha256": FREEZE_MANIFEST_SHA256,
        "main_disposition_sha256": MAIN_DISPOSITION_SHA256,
        "matched_eta_gate2_execution_receipt_sha256": A_EXECUTION_RECEIPT_SHA256,
        "artifact_manifest_verified": True,
        "source_plan_sha256": SOURCE_PLAN_SHA256,
        "processed_input_identity": INPUT_IDENTITY,
        "auditor_reference_sha256": sha256_file(Path(__file__)),
    }
    mismatches = {key: {"expected": value, "actual": bindings.get(key)}
                  for key, value in expected.items() if bindings.get(key) != value}
    if (mismatches
            or not str(bindings.get("main_release_receipt_sha256", ""))
            or not str(bindings.get("real_release_receipt_sha256", ""))):
        raise RuntimeError("B source-data read requires a verified explicit Main postrun "
                           "release binding: " + json.dumps(mismatches, sort_keys=True))

def verify_processed_source_bytes_before_load(
    release_bindings: Mapping[str, Any], source_plan_path: Path = SOURCE_PLAN,
) -> dict[str, Any]:
    """Hash source-plan files through the pinned old_data project-path contract."""
    _require_postrun_release_bindings(release_bindings)
    plan_path = Path(source_plan_path).resolve()
    if sha256_file(plan_path) != SOURCE_PLAN_SHA256:
        raise ValueError("frozen source-plan SHA does not match B protocol")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    records = plan.get("records")
    if not isinstance(records, list) or len(records) != 20:
        raise ValueError("frozen source plan must enumerate exactly 20 records")
    signals: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    for record in records:
        record_id = str(record["sample_id"])
        for role, item, output in (("signal", record["signal"], signals),
                                   ("labels", record["labels"], labels)):
            declared_path = str(item["path"])
            # The frozen source paths are repo-root-relative strings consumed
            # by old_data.project_path; they are not relative to source_plan.json.
            path = a.gate4.old_data.project_path(declared_path)
            actual = sha256_file(path)
            expected = str(item["sha256"])
            if actual != expected:
                raise ValueError(f"complete source-plan {role} SHA mismatch for record {record_id}")
            output.append({
                "record_id": record_id, "path": declared_path,
                "resolved_path": str(path), "sha256": actual,
                "bytes": path.stat().st_size,
            })
    return {"status": "verified_before_payload_load", "source_plan_sha256": SOURCE_PLAN_SHA256,
            "input_identity": INPUT_IDENTITY, "signals": signals, "labels": labels,
            "signal_count": len(signals), "label_count": len(labels)}


def load_dataset_after_main_release(
    release_bindings: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load only after the CLI has verified Main's immutable-bundle release receipt."""
    source_receipt = verify_processed_source_bytes_before_load(release_bindings)
    dataset = a.gate4.old_runner.load_dataset()
    if str(dataset.get("input_identity")) != INPUT_IDENTITY:
        raise ValueError("loaded processed input identity differs from B's frozen source plan")
    legacy_receipt = dataset.get("receipt") or {}
    if legacy_receipt.get("status") != "verified":
        raise ValueError("pinned legacy loader did not verify all source inputs")
    for role in ("signals", "labels"):
        expected = {item["record_id"]: item["sha256"] for item in source_receipt[role]}
        actual = {str(item.get("record_id")): item.get("actual_sha256")
                  for item in legacy_receipt.get(role, [])}
        if actual != expected:
            raise ValueError(f"legacy loader {role} SHA set differs from frozen B source plan")
    return dataset, {"source_plan": source_receipt, "legacy_loader_receipt": legacy_receipt}


def _synthetic_pool_tables() -> dict[str, Any]:
    """Tiny labels-only fixture; record IDs deliberately differ from animals."""
    entries = [
        ("1", "1", "0"), ("18", "18", "0"), ("19", "19", "0"),
        ("115", "15", "0"), ("117", "17", "0"),
        ("2", "2", "1"), ("215", "15", "1"),
        ("217", "17", "1"), ("20", "20", "1"),
    ]
    return {
        "supported": [record for record, _, _ in entries],
        "animals": {record: animal for record, animal, _ in entries},
        "anesthesia": {record: anesthesia for record, _, anesthesia in entries},
    }

def _synthetic_full_roster_tables() -> dict[str, Any]:
    """Eleven AN0 and eight AN1 animals with only physical 15/17 overlapping."""
    an0 = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "15", "17"]
    an1 = ["10", "11", "12", "13", "14", "15", "16", "17"]
    entries = [(f"row0_{index}", animal, "0") for index, animal in enumerate(an0)]
    entries.extend((f"row1_{index}", animal, "1") for index, animal in enumerate(an1))
    return {
        "supported": [record for record, _, _ in entries],
        "animals": {record: animal for record, animal, _ in entries},
        "anesthesia": {record: anesthesia for record, _, anesthesia in entries},
    }


def synthetic_selfcheck() -> dict[str, Any]:
    """Data-free handchecks of physical-source exclusion, tie, and density math."""
    verify_frozen_reference_pins()
    tables = _synthetic_pool_tables()
    target_15_from_AN1 = expected_transport_source_pool(tables, "1", "15")
    target_17_from_AN1 = expected_transport_source_pool(tables, "1", "17")
    target_15_from_AN0 = expected_transport_source_pool(tables, "0", "15")
    target_17_from_AN0 = expected_transport_source_pool(tables, "0", "17")
    nondual_target = expected_transport_source_pool(tables, "0", "1")
    full_tables = _synthetic_full_roster_tables()
    full_coverage = enumerate_transport_pool_plan(full_tables)
    nested_coverage = enumerate_nested_transport_coverage(full_tables)
    source_checks = {
        "AN1_target15_excludes_physical15_not_record18_19": (
            target_15_from_AN1["source_anesthesia"] == "0"
            and target_15_from_AN1["source_animals"] == ["1", "17", "18", "19"]
            and "115" not in target_15_from_AN1["source_records"]
            and {"18", "19"}.issubset(set(target_15_from_AN1["source_records"]))),
        "AN1_target17_excludes_physical17": (
            target_17_from_AN1["source_anesthesia"] == "0"
            and target_17_from_AN1["source_animals"] == ["1", "15", "18", "19"]
            and "117" not in target_17_from_AN1["source_records"]),
        "AN0_target15_excludes_physical15": (
            target_15_from_AN0["source_anesthesia"] == "1"
            and target_15_from_AN0["source_animals"] == ["2", "17", "20"]
            and "215" not in target_15_from_AN0["source_records"]),
        "AN0_target17_excludes_physical17": (
            target_17_from_AN0["source_anesthesia"] == "1"
            and target_17_from_AN0["source_animals"] == ["2", "15", "20"]
            and "217" not in target_17_from_AN0["source_records"]),
        "nondual_target_is_not_removed_from_opposite_AN": (
            nondual_target["source_anesthesia"] == "1"
            and not nondual_target["target_excluded_from_source"]
            and nondual_target["source_animals"] == ["2", "15", "17", "20"]),
        "full_roster_enumeration_has_19_units_and_six_pools": (
            full_coverage["ok"] and full_coverage["target_unit_count"] == 19
            and full_coverage["unique_physical_animal_count"] == 17
            and full_coverage["unique_source_pool_count"] == 6
            and full_coverage["cross_anesthesia_physical_animals"] == ["15", "17"]
            and all(math.isclose(
                full_coverage["expected_target_an_weight_masses"][an],
                EXPECTED_TARGET_AN_MASSES[an], rel_tol=1e-12, abs_tol=1e-15)
                for an in ("0", "1"))),
        "nested_pool_closure_matches_frozen_coverage": nested_coverage["counts_match_frozen_plan"],
    }
    grid = p_grid()
    ties = {animal: {cell: 1.0 for cell in grid}
            for animal in ("1", "2", "3", "4")}
    selected = select_p_policy_from_fold_scores(("1", "2", "3", "4"), ties)
    source_checks["P_tie_chooses_larger_eta_then_rho"] = (
        selected.get("selected") == {"rho": max(rho for rho, _ in grid),
                                      "eta": max(eta for _, eta in grid)})
    unavailable_fold = dict(ties["4"])
    unavailable_fold[grid[0]] = None
    incomplete = dict(ties)
    incomplete["4"] = unavailable_fold
    source_checks["one_failed_candidate_is_not_silently_rescored"] = (
        select_p_policy_from_fold_scores(("1", "2", "3", "4"), incomplete)
        .get("candidate_scores", {}).get(grid[0]) is None)

    p_parts = {
        "pi": np.asarray([1.0]),
        "joint_mu": np.asarray([[0.4, -0.2, 0.5]], dtype=np.float64),
        "joint_cov": np.asarray([[
            [1.3, 0.2, -0.1],
            [0.2, 0.8, 0.15],
            [-0.1, 0.15, 1.1],
        ]], dtype=np.float64),
        "x_mean": np.asarray([0.1]),
        "x_scale": np.asarray([1.3]),
        "y_mean": np.asarray([0.2, -0.4]),
        "y_scale": np.asarray([1.5, 0.6]),
    }
    x_values = np.asarray([[0.2], [0.8]], dtype=np.float64)
    y_values = np.asarray([[0.7, -0.1], [-0.2, 0.6]], dtype=np.float64)
    actual_p = a.gate4.p_conditional(p_parts, x_values, y_values)
    sigma_xx = float(p_parts["joint_cov"][0, 0, 0])
    sigma_yx = p_parts["joint_cov"][0, 1:, 0]
    sigma_xy = p_parts["joint_cov"][0, 0, 1:]
    sigma_yy = p_parts["joint_cov"][0, 1:, 1:]
    conditional_covariance = sigma_yy - np.outer(sigma_yx, sigma_xy) / sigma_xx
    x_standardized = ((x_values[:, 0] - p_parts["x_mean"][0])
                      / p_parts["x_scale"][0])
    y_standardized = ((y_values - p_parts["y_mean"]) / p_parts["y_scale"])
    direct_p_log_density: list[float] = []
    direct_p_mean: list[np.ndarray] = []
    for x_value, y_value in zip(x_standardized, y_standardized):
        conditional_mean = (p_parts["joint_mu"][0, 1:]
                            + sigma_yx * (x_value - p_parts["joint_mu"][0, 0])
                            / sigma_xx)
        diff = y_value - conditional_mean
        sign, logdet = np.linalg.slogdet(conditional_covariance)
        if sign <= 0:
            raise AssertionError("synthetic P conditional covariance is not positive definite")
        standardized_log_density = -0.5 * (
            2.0 * math.log(2.0 * math.pi) + float(logdet)
            + float(diff @ np.linalg.solve(conditional_covariance, diff)))
        direct_p_log_density.append(
            standardized_log_density - float(np.log(p_parts["y_scale"]).sum()))
        direct_p_mean.append(
            p_parts["y_mean"] + p_parts["y_scale"] * conditional_mean)
    source_checks["independent_correlated_P_density_and_conditional_mean"] = (
        np.allclose(actual_p["log_density"], direct_p_log_density,
                    rtol=1e-12, atol=1e-12)
        and np.allclose(actual_p["mean"], direct_p_mean, rtol=1e-12, atol=1e-12))

    shape_parameters = {
        "feature": {"mean": np.asarray([0.2]), "scale": np.asarray([0.7])},
        "output_scale": np.asarray([2.0, 0.5]),
        "pi": np.asarray([0.4, 0.6]),
        "mu_x": np.asarray([[-0.5], [0.8]]),
        "cov_xx": np.asarray([[[0.9]], [[1.4]]]),
        "cov_ee": np.asarray([
            [[1.2, 0.1], [0.1, 0.8]],
            [[0.7, -0.05], [-0.05, 1.5]],
        ]),
    }
    shape_x = np.asarray([[0.1], [0.9]], dtype=np.float64)
    shape_e = np.asarray([[0.2, -0.3], [-1.1, 0.4]], dtype=np.float64)
    def direct_gaussian_logpdf(value: np.ndarray, mean: np.ndarray,
                               covariance: np.ndarray) -> float:
        difference = value - mean
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            raise AssertionError("synthetic K2 covariance is not positive definite")
        return -0.5 * (
            len(value) * math.log(2.0 * math.pi) + float(logdet)
            + float(difference @ np.linalg.solve(covariance, difference)))
    xz = ((shape_x - shape_parameters["feature"]["mean"])
          / shape_parameters["feature"]["scale"])
    ez = shape_e / shape_parameters["output_scale"]
    direct_shape: list[float] = []
    for x_row, e_row in zip(xz, ez):
        gate_log = np.asarray([
            math.log(float(shape_parameters["pi"][k]))
            + direct_gaussian_logpdf(
                x_row, shape_parameters["mu_x"][k],
                shape_parameters["cov_xx"][k])
            for k in range(2)
        ])
        gate_norm = float(np.max(gate_log)
                          + math.log(float(np.exp(gate_log - np.max(gate_log)).sum())))
        conditional_log = gate_log - gate_norm + np.asarray([
            direct_gaussian_logpdf(
                e_row, np.zeros(2), shape_parameters["cov_ee"][k])
            for k in range(2)
        ])
        conditional_norm = float(
            np.max(conditional_log)
            + math.log(float(np.exp(conditional_log - np.max(conditional_log)).sum())))
        direct_shape.append(
            conditional_norm - float(np.log(shape_parameters["output_scale"]).sum()))
    actual_shape = a.gate4.shape_logq(shape_parameters, shape_x, shape_e)
    source_checks["independent_K2_density_includes_output_jacobian"] = (
        np.allclose(actual_shape, direct_shape, rtol=1e-12, atol=1e-12))
    if not all(source_checks.values()):
        raise AssertionError("transport reference synthetic self-check failed: "
                             + json.dumps(source_checks, sort_keys=True))
    return {
        "schema": "toyoshima_shape_generalization_transport_reference_selfcheck_v1",
        "status": "synthetic_reference_math_complete",
        "real_payload_loaded": False,
        "fit_or_score_on_real_data": False,
        "checks": source_checks,
        "p_grid_cell_count": len(grid),
        "synthetic_pool_plan": {
            "target_units": full_coverage["target_unit_count"],
            "physical_animals": full_coverage["unique_physical_animal_count"],
            "unique_source_pools": full_coverage["unique_source_pool_count"],
            "target_AN_weight_masses": full_coverage["expected_target_an_weight_masses"],
            "nested_coverage_counts": nested_coverage["counts"],
        },
        "expected_source_exclusion_basis": "physical animal labels, not record IDs",
    }


def _max_abs_difference(actual: Any, expected: Any) -> float:
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if left.shape != right.shape:
        return math.inf
    if not left.size:
        return 0.0
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return math.inf
    return float(np.max(np.abs(left - right)))


def _assert_numeric_close(
    name: str, actual: Any, expected: Any, *, atol: float, rtol: float = 0.0,
) -> float:
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if (left.shape != right.shape or not np.isfinite(left).all()
            or not np.isfinite(right).all()
            or not np.allclose(left, right, atol=atol, rtol=rtol)):
        raise AssertionError(
            f"{name} differs beyond frozen tolerance: "
            f"{_max_abs_difference(left, right)!r} (atol={atol}, rtol={rtol})")
    return _max_abs_difference(left, right)


def build_synthetic_transport_dataset(
    *, seed: int = 13, windows: int = 12,
) -> dict[str, Any]:
    """Rebuild the B smoke fixture from the frozen legacy data-only generator.

    The B producer's fixture/scoring modules are intentionally not imported.
    """
    from experiments.toyoshima_residual_cards import synthetic as old_synthetic

    dataset = old_synthetic.dataset(
        per_an=10, windows=windows, seed=seed, strata=("0", "1"))
    tables = dataset["tables"]
    states = dataset["states"]
    drop_record = "ra1_9"
    if drop_record not in tables["supported"]:
        raise ValueError("legacy synthetic fixture lacks the expected removable AN1 record")
    tables["supported"] = [record for record in tables["supported"]
                           if record != drop_record]
    tables["cohort"] = [record for record in tables["cohort"]
                        if record != drop_record]
    for field in ("animals", "anesthesia", "unit_of", "geometry",
                  "transition_counts", "records"):
        tables[field].pop(drop_record, None)
    states.pop(drop_record, None)
    physical_by_record: dict[str, str] = {}
    for record in tables["supported"]:
        original_animal = str(tables["animals"][record])
        stratum, raw_index = original_animal[1:].split("_")
        index = int(raw_index)
        physical = ("15" if index == 0 else "17" if index == 1
                    else str((100 if stratum == "0" else 200) + index))
        anesthesia = str(tables["anesthesia"][record])
        tables["animals"][record] = physical
        tables["unit_of"][record] = f"{physical}|{anesthesia}"
        states[record]["animal"] = physical
        states[record]["unit"] = tables["unit_of"][record]
        physical_by_record[record] = physical

    dataset["rows"] = a.gate4.old_data.build_design_rows(tables, states)
    rows_by_record: dict[str, list[int]] = {}
    for index, row in enumerate(dataset["rows"]):
        rows_by_record.setdefault(str(row["record_id"]), []).append(index)
    dataset["rows_by_record"] = rows_by_record
    units_per_animal: dict[str, set[str]] = defaultdict(set)
    records_per_unit: dict[str, int] = defaultdict(int)
    for record in tables["supported"]:
        animal = str(tables["animals"][record])
        unit = str(tables["unit_of"][record])
        units_per_animal[animal].add(unit)
        records_per_unit[unit] += 1
    dataset["target_row_weight"] = {
        str(record): 1.0 / (
            17.0 * len(units_per_animal[str(tables["animals"][record])])
            * records_per_unit[str(tables["unit_of"][record])]
            * len(rows_by_record[str(record)]))
        for record in tables["supported"]
    }
    identity = {
        "fixture": "toyoshima-transport-full-reduced-dual-an",
        "seed": int(seed), "windows": int(windows),
        "supported": list(tables["supported"]),
        "physical_animal_by_record": physical_by_record,
    }
    dataset["input_identity"] = "synthetic-transport-" + canonical_json_sha256(identity)
    dataset["artifact_mode"] = "synthetic_only"
    return dataset


def load_synthetic_transport_bundle(output_dir: Path) -> dict[str, Any]:
    """Verify all synthetic bytes before parsing JSON or loading the NPZ."""
    output = Path(output_dir).resolve()
    transport_root = TRANSPORT_ROOT.resolve()
    relative = output.relative_to(transport_root)
    if (len(relative.parts) != 2 or relative.parts[0] not in {
            f"synthetic_smoke_attempt{number}" for number in range(1, 100)}
            or relative.parts[1] != "output"):
        raise ValueError("synthetic bundle must be a numbered transport smoke output root")
    attempt_root = output.parent
    process_path = attempt_root / "process_receipt.json"
    manifest_path = output / "artifact_manifest.json"
    if not process_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("synthetic attempt receipt or artifact manifest is missing")
    process_sha = sha256_file(process_path)
    manifest_sha = sha256_file(manifest_path)
    process = json.loads(process_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (process.get("schema") != "toyoshima_shape_generalization_transport_synthetic_process_receipt_v1"
            or "--synthetic-smoke" not in str(process.get("command", ""))):
        raise ValueError("process receipt is not the frozen synthetic-only full-path CLI run")
    if (manifest.get("schema") != "toyoshima_shape_generalization_transport_artifact_manifest_v1"
            or manifest.get("artifact_mode") != "synthetic_only"):
        raise ValueError("transport bundle manifest is not synthetic_only")
    expected_files = {"fits.json", "numerics.npz", "results.json"}
    file_table = manifest.get("files")
    if not isinstance(file_table, Mapping) or set(file_table) != expected_files:
        raise ValueError("synthetic manifest does not name the exact three immutable artifacts")
    file_hashes: dict[str, str] = {}
    verified_paths: dict[str, Path] = {}
    for name in sorted(expected_files):
        entry = file_table[name]
        if not isinstance(entry, Mapping) or entry.get("path") != name:
            raise ValueError(f"unsafe or unexpected synthetic artifact path for {name}")
        path = output / name
        if not path.is_file():
            raise FileNotFoundError(f"manifest artifact is missing: {name}")
        digest = sha256_file(path)
        if (digest != str(entry.get("sha256"))
                or path.stat().st_size != int(entry.get("bytes", -1))):
            raise ValueError(f"whole-byte manifest mismatch for synthetic artifact {name}")
        file_hashes[name] = digest
        verified_paths[name] = path
    smoke_path = output / "smoke_checks.json"
    if not smoke_path.is_file():
        raise FileNotFoundError("synthetic smoke check artifact is missing")
    smoke_sha = sha256_file(smoke_path)
    results = json.loads(verified_paths["results.json"].read_text(encoding="utf-8"))
    fits = json.loads(verified_paths["fits.json"].read_text(encoding="utf-8"))
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if (results.get("schema") != "toyoshima_shape_generalization_transport_results_v1"
            or fits.get("schema") != "toyoshima_shape_generalization_transport_fits_v1"
            or smoke.get("schema") != "toyoshima_shape_generalization_transport_synthetic_smoke_checks_v1"
            or smoke.get("expected_synthetic_only") is not True):
        raise ValueError("synthetic bundle schema mismatch")
    if (process.get("status") == "passed") != (smoke.get("status") == "passed"):
        raise ValueError("producer process receipt and synthetic checks status disagree")
    with np.load(verified_paths["numerics.npz"], allow_pickle=False) as loaded:
        numerics = {name: np.asarray(loaded[name]).copy() for name in loaded.files}
    required_arrays = {
        "target_row_index", "target_weight", "target_Y", "target_mP_source",
        "target_error", "target_X0", "target_X1", "target_nll2_X0",
        "target_nll2_X1", "target_available", "stack_X0", "stack_X1",
        "stack_error", "stack_weight", "stack_pool_index",
    }
    if not required_arrays.issubset(numerics):
        raise ValueError("synthetic numeric artifact lacks a required frozen array")
    return {
        "output_dir": output, "attempt_root": attempt_root,
        "process": process, "process_receipt_sha256": process_sha,
        "manifest": manifest, "manifest_sha256": manifest_sha,
        "file_sha256": file_hashes, "smoke": smoke,
        "smoke_sha256": smoke_sha, "results": results, "fits": fits,
        "numerics": numerics,
    }


def _resolve_repo_file(value: Any, *, label: str, root: Path = ROOT) -> Path:
    raw = Path(str(value))
    resolved = raw.resolve() if raw.is_absolute() else (ROOT / raw).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes its pinned repository root") from error
    return resolved


def _verify_main_gate3_release(
    bundle_dir: Path, receipt_path: Path,
) -> dict[str, Any]:
    receipt_file = _resolve_repo_file(receipt_path, label="Main postrun receipt")
    receipt_sha = sha256_file(receipt_file)
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    if (receipt.get("schema") != GATE3_POSTRUN_SCHEMA
            or receipt.get("status") != "ORACLE_GATE3_RELEASE_AUTHORIZED"
            or receipt.get("card") != "transport"
            or receipt.get("author") != "Main"):
        raise ValueError("real replay requires the exact Main postrun Gate3 release receipt")
    expected_bindings = {
        "transport_protocol_sha256": TRANSPORT_PROTOCOL_SHA256,
        "freeze_manifest_sha256": FREEZE_MANIFEST_SHA256,
        "main_disposition_sha256": MAIN_DISPOSITION_SHA256,
        "matched_eta_gate2_execution_receipt_sha256": A_EXECUTION_RECEIPT_SHA256,
        "source_plan_sha256": SOURCE_PLAN_SHA256,
        "processed_input_identity": INPUT_IDENTITY,
        "auditor_reference_sha256": sha256_file(Path(__file__)),
        "process_exit_code": 0,
    }
    mismatches = {
        key: {"expected": value, "actual": receipt.get(key)}
        for key, value in expected_bindings.items()
        if receipt.get(key) != value
    }
    if mismatches:
        raise ValueError("Main postrun receipt differs from exact run/input/frozen pins: "
                         + json.dumps(mismatches, sort_keys=True))
    declared_bundle = _resolve_repo_file(
        receipt.get("bundle_dir"), label="released real bundle", root=TRANSPORT_ROOT)
    bundle = Path(bundle_dir).resolve()
    if bundle != declared_bundle or bundle.name != "real_run":
        raise ValueError("CLI bundle path differs from Main's released transport/real_run path")
    declared_cache = _resolve_repo_file(
        receipt.get("pure_cache_root"), label="released pure-cache root", root=TRANSPORT_ROOT)
    if declared_cache != PURE_CACHE_ROOT.resolve():
        raise ValueError("Main release pure-cache root differs from transport/cache/")
    release_path = _resolve_repo_file(
        receipt.get("real_release_receipt_path"),
        label="amended real-execution release",
        root=TRANSPORT_ROOT)
    if release_path.suffix != ".json":
        raise ValueError("Main's explicitly bound real release is not a JSON receipt")
    release_sha = sha256_file(release_path)
    if receipt.get("real_release_receipt_sha256") != release_sha:
        raise ValueError("amended real-execution release SHA differs from Main receipt")
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if (release.get("schema") != "toyoshima_shape_generalization_real_release_v1"
            or release.get("status") != "REAL_EXECUTION_AUTHORIZED"
            or release.get("card") != "transport"
            or release.get("implementation_release_sha256") != IMPLEMENTATION_RELEASE_SHA256
            or release.get("protocol_sha256") != TRANSPORT_PROTOCOL_SHA256
            or release.get("freeze_manifest_sha256") != FREEZE_MANIFEST_SHA256
            or release.get("main_disposition_sha256") != MAIN_DISPOSITION_SHA256):
        raise ValueError("amended real-execution release does not bind the frozen B protocol")
    program_paths = {
        "transport.py": TRANSPORT_ROOT / "transport.py",
        "runner.py": ROOT / "experiments/toyoshima_shape_generalization_round/runner.py",
        "synthetic.py": TRANSPORT_ROOT / "synthetic.py",
        "test_transport_contracts.py": TRANSPORT_ROOT / "test_transport_contracts.py",
    }
    producer_pins = release.get("expected_program_sha256")
    if not isinstance(producer_pins, Mapping) or set(producer_pins) != set(program_paths):
        raise ValueError("amended real release lacks the exact producer program hash set")
    producer_hashes = {name: sha256_file(path) for name, path in program_paths.items()}
    if dict(producer_pins) != producer_hashes \
            or receipt.get("producer_code_sha256") != producer_hashes:
        raise ValueError("amended release/Main receipt producer hashes differ from current code")
    process_path = _resolve_repo_file(
        receipt.get("process_receipt_path"), label="released real process receipt")
    process_sha = sha256_file(process_path)
    if receipt.get("process_receipt_sha256") != process_sha:
        raise ValueError("real process-receipt SHA differs from Main postrun receipt")
    process = json.loads(process_path.read_text(encoding="utf-8"))
    if process.get("exit_code") != 0:
        raise ValueError("released real process receipt is not an exit-0 completed run")
    binding = {
        **{key: receipt[key] for key in expected_bindings if key != "process_exit_code"},
        "postrun_release_authorized": True,
        "main_release_receipt_sha256": receipt_sha,
        "real_release_receipt_sha256": release_sha,
        "artifact_manifest_verified": False,
    }
    return {
        "receipt": receipt, "receipt_sha256": receipt_sha,
        "release": release, "release_path": release_path,
        "release_sha256": release_sha, "process": process,
        "process_path": process_path, "process_sha256": process_sha,
        "bundle_dir": bundle, "pure_cache_root": declared_cache,
        "producer_code_sha256": producer_hashes,
        "release_bindings": binding,
    }


def _expected_real_pure_jobs(
    dataset: Mapping[str, Any], fits: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    coverage = enumerate_nested_transport_coverage(dataset["tables"])
    if coverage.get("status") != "ok":
        raise ValueError("real source roster does not match the frozen 53-stack/221-policy plan")
    policies = list(fits.get("source_policies") or [])
    counts: dict[str, int] = defaultdict(int)
    seen_policies: set[tuple[str, tuple[str, ...]]] = set()
    for policy in policies:
        anesthesia = str(policy["anesthesia"])
        pool = tuple(str(x) for x in policy["pool_animals"])
        key = (anesthesia, pool)
        if key in seen_policies:
            raise ValueError("real fits repeats a source P policy pool")
        seen_policies.add(key)
        counts[str(policy["pool_kind"])] += 1
    if (len(policies) != 221 or dict(counts) != {
            "inner": 200, "outer": 19, "transport_full_source": 2}
            or int(fits.get("source_policy_count", -1)) != 221
            or int(fits.get("source_stack_count", -1)) != 53
            or len(fits.get("source_stacks") or []) != 53
            or int(fits.get("source_pool_count", -1)) != 6
            or len(fits.get("source_pools") or []) != 6):
        raise ValueError("real fits coverage differs from frozen 221-policy/53-stack/6-pool counts")
    jobs: dict[str, dict[str, Any]] = {}

    def register(job: Mapping[str, Any]) -> None:
        key = str(job["key"])
        prior = jobs.get(key)
        if prior is not None and canonical_json_sha256(prior) != canonical_json_sha256(dict(job)):
            raise ValueError("distinct frozen pure-P fit jobs collide on one job key")
        jobs[key] = dict(job)

    candidate_pools = coverage["candidate_fit_pools"]
    for family in ("exclude_1", "exclude_2", "exclude_3", "exclude_4_containing_dual"):
        for pool_plan in candidate_pools[family]:
            for rho, eta in p_grid():
                register(expected_p_fit_job(
                    dataset, str(pool_plan["source_anesthesia"]),
                    pool_plan["pool_animals"], rho, eta))
    full_policies = [
        policy for policy in policies
        if tuple(str(x) for x in policy["pool_animals"])
        == tuple(str(x) for x in
                 a.gate4.old_data.animal_an_groups(dataset["tables"])[str(policy["anesthesia"])])
    ]
    if len(full_policies) != 2:
        raise ValueError("real P policy set lacks its two source-full selected refits")
    for policy in full_policies:
        selected = _source_policy_selected(policy)
        register(expected_p_fit_job(
            dataset, str(policy["anesthesia"]), policy["pool_animals"],
            selected["rho"], selected["eta"], transport_full_source=True))
    if len(jobs) != 14552 or len(jobs) != coverage["counts"]["unique_pure_P_fit_jobs"]:
        raise ValueError(f"expected 14,552 unique pure-P jobs; reconstructed {len(jobs)}")
    return jobs


def _preflight_real_pure_cache(
    dataset: Mapping[str, Any], fits: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    plan_jobs = _expected_real_pure_jobs(dataset, fits)
    accesses = list(fits.get("pure_cache_accesses") or [])
    policies = list(fits.get("source_policies") or [])
    required_jobs: dict[str, dict[str, Any]] = {}

    def require_job(job: Mapping[str, Any]) -> None:
        key = str(job["key"])
        if key not in plan_jobs:
            raise ValueError("required real cache job is outside the frozen 14,552-key closure")
        if canonical_json_sha256(plan_jobs[key]) != canonical_json_sha256(dict(job)):
            raise ValueError("required real cache job identity differs from the frozen closure")
        required_jobs[key] = plan_jobs[key]

    for policy in policies:
        anesthesia = str(policy["anesthesia"])
        pool = tuple(str(x) for x in policy["pool_animals"])
        roster = tuple(str(x) for x in
                       a.gate4.old_data.animal_an_groups(dataset["tables"])[anesthesia])
        selected = _source_policy_selected(policy)
        require_job(expected_p_fit_job(
            dataset, anesthesia, pool, selected["rho"], selected["eta"],
            transport_full_source=(pool == roster)))
        if str(policy["pool_kind"]) not in {"outer", "transport_full_source"}:
            continue
        for validation in pool:
            fit_pool = tuple(animal for animal in pool if animal != validation)
            for rho, eta in p_grid():
                require_job(expected_p_fit_job(
                    dataset, anesthesia, fit_pool, rho, eta))
    if len(required_jobs) != 2669:
        raise ValueError(
            f"expected 2,669 actual source/cache jobs; reconstructed {len(required_jobs)}")
    if (int(fits.get("pure_cache_access_count", -1)) != len(accesses)
            or int(fits.get("pure_cache_access_count", -1)) != 5304
            or int(fits.get("pure_cache_unique_job_count", -1)) != len(required_jobs)):
        raise ValueError("real access metadata differs from 5,304 directed/2,669 unique jobs")
    expected_fits = fits.get("pure_fit_counts") or {}
    if (int(expected_fits.get("fresh_fits_this_process", -1)) != 458
            or int(expected_fits.get("unique_missing_job_keys", -1)) != 458
            or int(expected_fits.get("cache_reuses_this_process", -1)) != 4388):
        raise ValueError("real pure-P fit/reuse counts differ from measured 458/458/4,388")
    actual_access_keys = {str(item.get("job_key", "")) for item in accesses}
    if actual_access_keys != set(required_jobs):
        raise ValueError("actual cache access keys differ from selected policies plus full/outer CV")
    jobs = required_jobs
    final_accesses: dict[str, dict[str, Any]] = {}
    allowed_sources = {"new", "old_residual", "old_mode", "fresh_fit_this_process"}
    for access in accesses:
        key = str(access.get("job_key", ""))
        job = jobs.get(key)
        if job is None or str(access.get("model")) != "P":
            raise ValueError("real cache access names a non-frozen P job")
        checks = {
            "anesthesia": str(access.get("anesthesia")) == str(job["anesthesia"]),
            "kind": str(access.get("kind")) == str(job["kind"]),
            "pool_animals": [str(x) for x in access.get("pool_animals", [])]
                            == [str(x) for x in job["pool_animals"]],
            "rho": float(access.get("rho")) == float(job["rho"]),
            "eta": float(access.get("eta")) == float(job["eta"]),
        }
        if not all(checks.values()):
            raise ValueError("real pure-cache access differs from recomputed exact-job identity: "
                             + json.dumps(checks, sort_keys=True))
        source = str(access.get("cache_source"))
        if source == "missing_fit_required":
            continue
        if source not in allowed_sources or access.get("status") != "ok":
            raise ValueError("real pure-cache access has an unsupported/missing outcome")
        path = _resolve_repo_file(access.get("cache_path"), label="pure-P cache entry")
        digest = str(access.get("cache_sha256", ""))
        if len(digest) != 64 or any(x not in "0123456789abcdef" for x in digest):
            raise ValueError("real pure-cache access lacks a lowercase whole-file SHA")
        real_source = None
        roots = {
            "new": PURE_CACHE_ROOT / "pure",
            "old_residual": a.gate4.P_CACHE,
            "old_mode": a.gate4.OLD_CACHE,
        }
        for name, root in roots.items():
            try:
                path.relative_to(Path(root).resolve())
                real_source = name
                break
            except ValueError:
                continue
        declared_source = "new" if source == "fresh_fit_this_process" else source
        if real_source != declared_source:
            raise ValueError("pure-cache path/source differs from the frozen new/old root boundary")
        if real_source != "new" and (
                job.get("kind") == "transport_full_source"
                or job.get("input_identity") != a.gate4.P_INPUT_IDENTITY
                or dict(job.get("code_identity") or {}) != dict(a.gate4.P_CODE_IDENTITY)):
            raise ValueError("old cache fallback is not exact frozen legacy identity eligible")
        prior = final_accesses.get(key)
        current = {
            "path": path, "sha256": digest, "source": source,
            "source_root": real_source, "job": job,
        }
        if prior is not None and (
                prior["path"] != path or prior["sha256"] != digest
                or prior["source_root"] != real_source):
            raise ValueError("one P job is reported with conflicting pure-cache files")
        final_accesses[key] = current
    if set(final_accesses) != set(jobs):
        missing = sorted(set(jobs) - set(final_accesses))
        raise FileNotFoundError(
            f"real pure-cache coverage incomplete ({len(missing)} missing keys); no partial replay")
    source_counts: dict[str, int] = defaultdict(int)
    for key, entry in final_accesses.items():
        path = entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"real pure-P cache file is missing: {key}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(f"real pure-P whole-file SHA mismatch: {key}")
        source_counts[entry["source_root"]] += 1
    unique_new = source_counts.get("new", 0)
    unique_old = source_counts.get("old_residual", 0) + source_counts.get("old_mode", 0)
    if unique_new != 458 or unique_old != 2211:
        raise ValueError(
            f"real pure-cache sources differ from 458 new + 2,211 prior keys: "
            f"{unique_new}+{unique_old}")
    return final_accesses, {
        "logical_nested_closure_unique_jobs": len(plan_jobs),
        "actual_required_unique_jobs": len(jobs),
        "actual_access_record_count": len(accesses),
        "actual_cache_reuse_count": int(expected_fits["cache_reuses_this_process"]),
        "actual_new_cache_jobs": unique_new,
        "actual_prior_cache_jobs": unique_old,
        "unique_new_cache_jobs": unique_new, "unique_old_fallback_jobs": unique_old,
        "cache_source_counts": dict(sorted(source_counts.items())),
        "missing_fit_required_directed_accesses": sum(
            str(item.get("cache_source")) == "missing_fit_required" for item in accesses),
    }


def load_real_transport_bundle(
    bundle_dir: Path, main_postrun_receipt: Path,
    phase_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify Main, producer, bundle, source-plan and cache pins before numeric loads."""
    enforce_runtime_boundary()
    if phase_state is not None:
        phase_state.update({
            "main_postrun_receipt_verified": False,
            "processed_payload_loaded": False,
            "real_feature_prediction_or_score_computed": False,
        })
    pin_hashes = verify_frozen_reference_pins()
    release = _verify_main_gate3_release(bundle_dir, main_postrun_receipt)
    if phase_state is not None:
        phase_state["main_postrun_receipt_verified"] = True
    bundle_root = release["bundle_dir"]
    manifest_path = bundle_root / "artifact_manifest.json"
    manifest_sha = sha256_file(manifest_path)
    receipt = release["receipt"]
    if manifest_sha != str(receipt.get("bundle_manifest_sha256", "")):
        raise ValueError("real artifact-manifest SHA differs from Main postrun receipt")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema") != "toyoshima_shape_generalization_transport_artifact_manifest_v1"
            or manifest.get("artifact_mode") != "real_run"):
        raise ValueError("real transport artifact manifest has wrong schema or mode")
    expected_names = {"fits.json", "numerics.npz", "results.json"}
    file_table = manifest.get("files")
    main_artifacts = receipt.get("artifact_sha256")
    if (not isinstance(file_table, Mapping) or set(file_table) != expected_names
            or not isinstance(main_artifacts, Mapping) or set(main_artifacts) != expected_names):
        raise ValueError("real bundle/Main receipt does not bind the exact three artifact files")
    verified_paths: dict[str, Path] = {}
    file_hashes: dict[str, str] = {}
    for name in sorted(expected_names):
        entry = file_table[name]
        if not isinstance(entry, Mapping) or entry.get("path") != name:
            raise ValueError(f"real artifact manifest has an unsafe path for {name}")
        path = bundle_root / name
        if not path.is_file():
            raise FileNotFoundError(f"released real artifact is missing: {name}")
        digest = sha256_file(path)
        if (digest != str(entry.get("sha256"))
                or digest != str(main_artifacts[name])
                or path.stat().st_size != int(entry.get("bytes", -1))):
            raise ValueError(f"whole-file real artifact SHA/size mismatch: {name}")
        file_hashes[name] = digest
        verified_paths[name] = path
    # JSON is parsed only after Main/release/program/manifest/all-artifact checks.
    results = json.loads(verified_paths["results.json"].read_text(encoding="utf-8"))
    fits = json.loads(verified_paths["fits.json"].read_text(encoding="utf-8"))
    producer_hashes = release["producer_code_sha256"]
    if (results.get("schema") != "toyoshima_shape_generalization_transport_results_v1"
            or fits.get("schema") != "toyoshima_shape_generalization_transport_fits_v1"
            or results.get("artifact_mode") != "real_run"
            or fits.get("artifact_mode") != "real_run"
            or fits.get("input_identity") != INPUT_IDENTITY
            or fits.get("protocol_sha256") != TRANSPORT_PROTOCOL_SHA256
            or fits.get("freeze_manifest_sha256") != FREEZE_MANIFEST_SHA256
            or fits.get("producer_code_sha256") != producer_hashes["transport.py"]
            or fits.get("entrypoint_code_sha256") != producer_hashes["runner.py"]):
        raise ValueError("real results/fits input, protocol, mode or producer identity mismatch")
    if results.get("status") != "scored" or results.get("failures"):
        raise ValueError("real transport results are not complete scored support")
    rows = results.get("rows")
    if not isinstance(rows, list) or len(rows) != EXPECTED_TARGET_ROWS:
        raise ValueError("real result rows do not preserve all 1,176 registered targets")
    release_bindings = dict(release["release_bindings"])
    release_bindings["artifact_manifest_verified"] = True
    dataset, source_receipt = load_dataset_after_main_release(release_bindings)
    if phase_state is not None:
        phase_state["processed_payload_loaded"] = True
        phase_state["source_plan_bytes_verified_and_processed_payload_loaded"] = True
    if str(dataset.get("input_identity")) != INPUT_IDENTITY:
        raise ValueError("loaded source-plan dataset input identity differs from the released run")
    if (len(dataset.get("rows") or []) != EXPECTED_TARGET_ROWS
            or [int(row["row_index"]) for row in rows] != list(range(EXPECTED_TARGET_ROWS))):
        raise ValueError("real source dataset and registered target row order differ")
    cache_index, cache_inventory = _preflight_real_pure_cache(dataset, fits)
    # The NPZ's complete SHA has already been checked against both manifests.
    with np.load(verified_paths["numerics.npz"], allow_pickle=False) as archive:
        numerics = {key: np.asarray(archive[key]).copy() for key in archive.files}
    required_arrays = {
        "target_row_index", "target_weight", "target_Y", "target_mP_source",
        "target_error", "target_X0", "target_X1", "target_nll2_X0",
        "target_nll2_X1", "target_available", "stack_X0", "stack_X1",
        "stack_error", "stack_weight", "stack_pool_index",
    }
    if not required_arrays.issubset(numerics):
        raise ValueError("real NPZ lacks required frozen target/source numerical arrays")
    return {
        "output_dir": bundle_root, "manifest": manifest,
        "manifest_sha256": manifest_sha, "file_sha256": file_hashes,
        "results": results, "fits": fits, "numerics": numerics,
        "real_run": True, "main_postrun_release": receipt,
        "main_postrun_release_sha256": release["receipt_sha256"],
        "real_release_receipt": release["release"],
        "real_release_receipt_path": release["release_path"],
        "real_release_receipt_sha256": release["release_sha256"],
        "process_receipt": release["process"],
        "process_receipt_sha256": release["process_sha256"],
        "source_load_receipt": source_receipt, "pin_hashes": pin_hashes,
        "pure_cache_index": cache_index, "pure_cache_inventory": cache_inventory,
        "pure_cache_root": release["pure_cache_root"],
        "dataset": dataset,
    }


def _synthetic_pure_cache(
    attempt_root: Path, dataset: Mapping[str, Any],
    expected_job: Mapping[str, Any], cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    anesthesia = str(expected_job["anesthesia"])
    key = str(expected_job["key"])
    cache_key = (anesthesia, key)
    if cache_key in cache:
        return cache[cache_key]
    if len(key) != 64 or any(character not in "0123456789abcdef" for character in key):
        raise ValueError("synthetic pure-P job key is not a lowercase SHA-256")
    root = (Path(attempt_root) / "cache" / "pure").resolve()
    path = root / f"AN{anesthesia}" / key[:2] / f"{key}.json"
    try:
        path.resolve().relative_to(root)
    except ValueError as error:
        raise ValueError("synthetic pure-P cache path escaped its attempt root") from error
    if not path.is_file():
        raise FileNotFoundError(f"synthetic pure-P cache entry is missing: {key}")
    file_sha = sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    check = validate_p_cache_payload(payload, expected_job, path=str(path))
    loaded = {
        "payload": payload, "job": dict(expected_job), "path": path,
        "sha256": file_sha, "validation": check,
        "parts": a.gate4.p_model_parts(payload),
    }
    cache[cache_key] = loaded
    return loaded


def _source_policy_selected(policy: Mapping[str, Any]) -> dict[str, float]:
    selected = policy.get("selected")
    if not isinstance(selected, Mapping):
        raise ValueError("serialized source P policy is missing selected rho/eta")
    rho, eta = float(selected["rho"]), float(selected["eta"])
    return {"rho": rho, "eta": eta}


def _parse_p_cell_key(value: str) -> tuple[float, float]:
    rho_text, eta_text = str(value).split("|", 1)
    return (float(rho_text.split("=", 1)[1]),
            float(eta_text.split("=", 1)[1]))


def _check_serialized_policy_summary(
    policy: Mapping[str, Any], *, atol: float, rtol: float,
) -> dict[str, Any]:
    """Check saved selection arithmetic without claiming unavailable fold replay."""
    selection = policy.get("selection") or {}
    candidate_scores = policy.get("candidate_scores") or []
    serialized_candidates = selection.get("candidates") or {}
    if (policy.get("synthetic_fixture_policy") is True
            or not candidate_scores or not serialized_candidates):
        return {"status": "fixture_fixed_or_unavailable", "cells": 0}
    candidate_by_cell: dict[tuple[float, float], Mapping[str, Any]] = {}
    for candidate in candidate_scores:
        cell = (float(candidate["rho"]), float(candidate["eta"]))
        if cell in candidate_by_cell:
            raise ValueError("serialized P summary repeats a candidate grid cell")
        candidate_by_cell[cell] = candidate
    if set(candidate_by_cell) != set(p_grid()):
        raise ValueError("reused P summary does not contain the exact frozen 25-cell grid")
    aggregate_by_cell: dict[tuple[float, float], float] = {}
    for text, value in serialized_candidates.items():
        cell = _parse_p_cell_key(text)
        if cell in aggregate_by_cell:
            raise ValueError("serialized P aggregate repeats a candidate grid cell")
        aggregate_by_cell[cell] = float(value)
    if set(aggregate_by_cell) != set(p_grid()):
        raise ValueError("reused P aggregate does not contain the exact frozen 25-cell grid")
    has_validation_scores = {
        cell: bool(candidate.get("by_validation"))
        for cell, candidate in candidate_by_cell.items()
    }
    if not any(has_validation_scores.values()):
        # The 200 frozen old-policy summaries retain candidate means and winner,
        # but not per-validation raw scores. Verify only this saved selection
        # arithmetic and leave fold-level validation explicitly unreplayed.
        selected = min(
            aggregate_by_cell,
            key=lambda cell: (aggregate_by_cell[cell], -cell[1], -cell[0]))
        selected_text = str(selection.get("selected", ""))
        if _parse_p_cell_key(selected_text) != selected:
            raise ValueError("reused P summary selection does not follow the frozen tie rule")
        actual_selected = _source_policy_selected(policy)
        if (actual_selected["rho"], actual_selected["eta"]) != selected:
            raise ValueError("reused P summary selected cell differs from source policy")
        return {
            "status": "summary_arithmetic_checked_not_numerically_replayed",
            "summary_basis": "saved_candidate_means_only_no_fold_scores",
            "cells": len(aggregate_by_cell), "validation_animals": None,
            "raw_fold_scores_available": False,
            "max_aggregate_score_abs_diff": None,
            "selection_recomputed_from_saved_means": True,
            "selected": {"rho": selected[0], "eta": selected[1]},
        }
    if not all(has_validation_scores.values()):
        raise ValueError("serialized P summary mixes raw-fold and aggregate-only candidate cells")
    validation_order: list[str] | None = None
    max_mean_diff = 0.0
    aggregate: dict[tuple[float, float], float] = {}
    for cell, candidate in candidate_by_cell.items():
        by_validation = candidate.get("by_validation") or []
        animals = [str(row["validation_animal"]) for row in by_validation]
        if validation_order is None:
            validation_order = animals
        elif animals != validation_order:
            raise ValueError("reused P summary validation-animal order varies by cell")
        values = [float(row["raw_nll2"]) for row in by_validation]
        mean = math.fsum(values) / len(values)
        aggregate[cell] = mean
        max_mean_diff = max(max_mean_diff, _assert_numeric_close(
            "reused P summary mean", aggregate_by_cell[cell], mean,
            atol=atol, rtol=rtol))
    selected = min(aggregate, key=lambda cell: (aggregate[cell], -cell[1], -cell[0]))
    selected_text = str(selection.get("selected", ""))
    if _parse_p_cell_key(selected_text) != selected:
        raise ValueError("reused P summary selection does not follow the frozen tie rule")
    actual_selected = _source_policy_selected(policy)
    if (actual_selected["rho"], actual_selected["eta"]) != selected:
        raise ValueError("reused P summary selected cell differs from source policy")
    return {
        "status": "summary_arithmetic_checked_not_numerically_replayed",
        "summary_basis": "recomputed_from_saved_fold_scores",
        "cells": len(aggregate), "validation_animals": validation_order,
        "raw_fold_scores_available": True,
        "max_aggregate_score_abs_diff": max_mean_diff,
        "selection_recomputed_from_saved_means": True,
        "selected": {"rho": selected[0], "eta": selected[1]},
    }


def _real_pure_cache(
    dataset: Mapping[str, Any], expected_job: Mapping[str, Any],
    cache_index: Mapping[str, Mapping[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    anesthesia = str(expected_job["anesthesia"])
    key = str(expected_job["key"])
    cache_key = (anesthesia, key)
    if cache_key in cache:
        return cache[cache_key]
    entry = cache_index.get(key)
    if entry is None:
        raise FileNotFoundError(f"real pure-P cache index lacks required frozen job {key}")
    path = Path(entry["path"])
    digest = sha256_file(path)
    if digest != str(entry["sha256"]):
        raise ValueError(f"real pure-P cache changed after preflight SHA verification: {key}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    validation = validate_p_cache_payload(payload, expected_job, path=str(path))
    loaded = {
        "payload": payload, "job": dict(expected_job), "path": path,
        "sha256": digest, "validation": validation,
        "parts": a.gate4.p_model_parts(payload),
    }
    cache[cache_key] = loaded
    return loaded


def _policy_runtime_from_cache(
    dataset: Mapping[str, Any], policy: Mapping[str, Any], attempt_root: Path | None,
    pure_cache: dict[tuple[str, str], dict[str, Any]],
    cache_index: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    anesthesia = str(policy["anesthesia"])
    pool = tuple(str(animal) for animal in policy["pool_animals"])
    selected = _source_policy_selected(policy)
    roster = tuple(str(animal) for animal in
                   a.gate4.old_data.animal_an_groups(dataset["tables"])[anesthesia])
    job = expected_p_fit_job(
        dataset, anesthesia, pool, selected["rho"], selected["eta"],
        transport_full_source=(pool == roster))
    refit = policy.get("refit") or {}
    if (str(refit.get("key")) != str(job["key"])
            or [str(x) for x in refit.get("source_records", [])]
               != [str(x) for x in job["source_records"]]
            or [str(x) for x in policy.get("source_records", [])]
               != [str(x) for x in job["source_records"]]
            or str(policy.get("input_identity")) not in {
                str(dataset.get("input_identity")), INPUT_IDENTITY}):
        raise ValueError("synthetic selected P policy does not bind to exact source/job lineage")
    loaded = (
        _synthetic_pure_cache(attempt_root, dataset, job, pure_cache)
        if cache_index is None else
        _real_pure_cache(dataset, job, cache_index, pure_cache)
    )
    model_declared = policy.get("selected_model_parameters")
    if (not isinstance(model_declared, Mapping)
            or canonical_json_sha256(model_declared)
               != canonical_json_sha256(loaded["payload"]["model"])):
        raise ValueError("selected source P model differs from its exact cached job payload")
    internal = make_internal_source_policy(
        anesthesia, pool, selected, job, str(policy.get("policy_identity", "")))
    runtime = {
        "job": job, "payload": loaded["payload"],
        "cache_path": str(loaded["path"]),
        "cache_sha256": loaded["sha256"],
    }
    return internal, runtime


def _rebuild_synthetic_source_stacks(
    dataset: Mapping[str, Any], bundle: Mapping[str, Any],
    pure_cache: dict[tuple[str, str], dict[str, Any]],
    policy_by_pool: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
    runtimes: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
) -> tuple[dict[tuple[str, tuple[str, ...]], dict[str, Any]], dict[str, Any]]:
    numerics = bundle["numerics"]
    fits = bundle["fits"]
    pool_indices = np.asarray(numerics["stack_pool_index"], dtype=np.int64)
    source_stacks = fits.get("source_stacks") or []
    if not source_stacks or len(source_stacks) != int(pool_indices.max()) + 1:
        raise ValueError("synthetic OOF stack metadata does not match numeric pool indices")
    if set(np.unique(pool_indices).tolist()) != set(range(len(source_stacks))):
        raise ValueError("synthetic OOF numeric array has a missing source stack index")
    rebuilt: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    by_identity: dict[str, dict[str, Any]] = {}
    nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] = {}
    maxima = {"X0": 0.0, "X1": 0.0, "error": 0.0, "weight": 0.0, "rms": 0.0}
    expected_start = 0
    for index, metadata in enumerate(source_stacks):
        anesthesia = str(metadata["source_anesthesia"])
        animals = tuple(str(x) for x in metadata["pool_animals"])
        key = (anesthesia, animals)
        if key in rebuilt:
            raise ValueError("synthetic source-stack metadata repeats a source pool")
        nested_policies = [
            policy_by_pool[(anesthesia, tuple(
                animal for animal in animals if animal != validation))]
            for validation in animals
        ]
        stack = rebuild_transport_source_oof_stack(
            dataset, anesthesia, animals, nested_policies, runtimes,
            nuisance_cache=nuisance_cache)
        if (stack.get("status") != "ok"
                or stack.get("identity") != str(metadata.get("identity"))):
            raise ValueError("independent source OOF stack identity/status mismatch")
        indices = np.flatnonzero(pool_indices == index)
        if (len(indices) != int(metadata["rows"])
                or not np.array_equal(indices, np.arange(
                    expected_start, expected_start + len(indices)))):
            raise ValueError("synthetic OOF rows do not match ordered stack metadata")
        expected_start += len(indices)
        maxima["X0"] = max(maxima["X0"], _assert_numeric_close(
            f"source stack {index} X0", numerics["stack_X0"][indices],
            stack["X0"], atol=1e-12, rtol=1e-10))
        maxima["X1"] = max(maxima["X1"], _assert_numeric_close(
            f"source stack {index} X1", numerics["stack_X1"][indices],
            stack["X1"], atol=1e-12, rtol=1e-10))
        maxima["error"] = max(maxima["error"], _assert_numeric_close(
            f"source stack {index} error", numerics["stack_error"][indices],
            stack["e"], atol=1e-12, rtol=1e-10))
        maxima["weight"] = max(maxima["weight"], _assert_numeric_close(
            f"source stack {index} weights", numerics["stack_weight"][indices],
            stack["weights"], atol=1e-15, rtol=0.0))
        maxima["rms"] = max(maxima["rms"], _assert_numeric_close(
            f"source stack {index} RMS", metadata["rms"], stack["rms"],
            atol=1e-12, rtol=1e-10))
        if len(stack["X0"]) != int(metadata["rows"]):
            raise ValueError("independent synthetic source stack row count mismatch")
        if not math.isclose(
                math.fsum(float(x) for x in stack["weights"]), 1.0,
                rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("independent synthetic source weights do not sum to one")
        rebuilt[key] = stack
        by_identity[str(stack["identity"])] = stack
    if expected_start != len(pool_indices):
        raise ValueError("synthetic OOF rows contain extra/unassigned numeric entries")
    return rebuilt, {
        "status": "source_oof_rebuilt",
        "stack_count": len(rebuilt), "row_count": int(expected_start),
        "max_abs_differences": maxima,
        "distinct_G_nuisance_fit_pools": len(nuisance_cache),
    }


def _verify_shape_parameters_against_stack(
    parameters: Mapping[str, Any], identity: Mapping[str, Any],
    stack: Mapping[str, Any], arm: str, *, atol: float, rtol: float,
) -> dict[str, float]:
    feature_name = str(arm)
    if feature_name not in {"X0", "X1"}:
        raise ValueError("K2 model arm must be X0 or X1")
    x = np.asarray(stack[feature_name], dtype=np.float64)
    weights = np.asarray(stack["weights"], dtype=np.float64)
    mean, scale = a.gate4.weighted_scaler(x, weights)
    rms = a.gate4.weighted_rms(np.asarray(stack["e"], dtype=np.float64), weights)
    parameter_feature = parameters.get("feature") or {}
    checks = {
        "mean": _assert_numeric_close(
            "shape weighted feature mean", parameter_feature.get("mean"), mean,
            atol=atol, rtol=rtol),
        "scale": _assert_numeric_close(
            "shape weighted feature scale", parameter_feature.get("scale"), scale,
            atol=atol, rtol=rtol),
        "RMS": _assert_numeric_close(
            "shape output RMS", parameters.get("output_scale"), rms,
            atol=atol, rtol=rtol),
    }
    if (str(identity.get("anesthesia")) != str(stack["anesthesia"])
            or [str(x) for x in identity.get("ordered_pool_animals", [])]
               != [str(x) for x in stack["source_animals"]]
            or str(identity.get("source_stack_identity")) != str(stack["identity"])
            or str(identity.get("arm")) != feature_name
            or float(identity.get("eta")) != float(parameters.get("eta"))):
        raise ValueError("shape model identity is not bound to its independent source stack")
    return checks


def _replay_synthetic_shape_cv(
    bundle: Mapping[str, Any],
    stacks_by_pool: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
    stacks_by_identity: Mapping[str, Mapping[str, Any]],
    allowed_statusless_fit_ids: set[str] | None = None,
) -> dict[str, Any]:
    fits = bundle["fits"]
    shape_fit_records = fits.get("shape_fits") or []
    fit_by_identity: dict[str, Mapping[str, Any]] = {}
    scaling_max = {"mean": 0.0, "scale": 0.0, "RMS": 0.0}
    cv_fit_ids: set[str] = set()
    for fit in shape_fit_records:
        fit_identity = str(fit["fit_identity"])
        statusless_reuse = (
            fit.get("status") is None and allowed_statusless_fit_ids is not None
            and fit_identity in allowed_statusless_fit_ids)
        if fit.get("status") != "ok" and not statusless_reuse:
            raise ValueError("shape fit is neither status=ok nor exact audited A reuse")
        if fit_identity in fit_by_identity:
            raise ValueError("synthetic shape fit identity is duplicated")
        identity = fit["identity_payload"]
        stack_identity = str(identity["source_stack_identity"])
        stack = stacks_by_identity.get(stack_identity)
        if stack is None:
            raise ValueError("shape fit refers to a source OOF stack not independently rebuilt")
        parameters = fit["parameters"]
        arm = str(identity["arm"])
        differences = _verify_shape_parameters_against_stack(
            parameters, identity, stack, arm,
            atol=1e-12, rtol=1e-10)
        for name, difference in differences.items():
            scaling_max[name] = max(scaling_max[name], difference)
        if "cv" in str(fit.get("purpose", "")):
            cv_fit_ids.add(fit_identity)
        fit_by_identity[fit_identity] = fit

    detail: list[dict[str, Any]] = []
    used_cv_fit_ids: set[str] = set()
    score_cell_count = 0
    score_max = 0.0
    selection_mismatches: list[dict[str, Any]] = []
    for source_pool in fits.get("source_pools") or []:
        anesthesia = str(source_pool["source_anesthesia"])
        pool = tuple(str(x) for x in source_pool["pool_animals"])
        parent = stacks_by_pool.get((anesthesia, pool))
        if parent is None:
            raise ValueError("source-pool shape selector has no independent source OOF stack")
        selector = source_pool["shape_selector"]
        folds = selector.get("folds") or []
        if len(folds) != len(pool):
            raise ValueError("X0 selector fold count differs from its source physical-animal pool")
        score_by_eta: dict[float, dict[str, float]] = {
            float(candidate["eta"]): {} for candidate in selector.get("candidates", [])
        }
        for fold in folds:
            validation = str(fold["validation_animal"])
            prediction = parent["predictions_by_animal"][validation]
            if prediction.get("status") != "ok":
                raise ValueError("X0 selector validation animal lacks an independently rebuilt OOF block")
            fit_pool = tuple(str(x) for x in fold["fit_pool_animals"])
            expected_fit_pool = tuple(animal for animal in pool if animal != validation)
            if fit_pool != expected_fit_pool:
                raise ValueError("X0 selector fold includes the validation physical animal in training")
            record_rows: dict[str, list[float]] = defaultdict(list)
            candidate_scores = fold.get("scores") or {}
            if set(float(eta) for eta in candidate_scores) != set(score_by_eta):
                raise ValueError("X0 selector fold candidate eta grid differs from the frozen grid")
            for eta_text, stored in candidate_scores.items():
                eta = float(eta_text)
                fit_identity = str(stored["fit_identity"])
                fit = fit_by_identity.get(fit_identity)
                if fit is None:
                    raise ValueError("X0 selector score cell has no saved shape parameters")
                fit_payload = fit["identity_payload"]
                if (str(fit_payload["arm"]) != "X0"
                        or float(fit_payload["eta"]) != eta
                        or [str(x) for x in fit_payload["ordered_pool_animals"]]
                           != list(fit_pool)):
                    raise ValueError("X0 selector fold references a wrong arm/eta/fit pool")
                train_stack = stacks_by_pool.get((anesthesia, fit_pool))
                if (train_stack is None
                        or str(fit_payload["source_stack_identity"])
                           != str(train_stack["identity"])):
                    raise ValueError("X0 selector fit stack differs from the nested source-only pool")
                used_cv_fit_ids.add(fit_identity)
                losses = score_shape_nll2(
                    fit["parameters"], np.asarray(prediction["X0"], dtype=np.float64),
                    np.asarray(prediction["e"], dtype=np.float64))
                by_record: dict[str, list[float]] = defaultdict(list)
                for row, value in zip(prediction["row_keys"], losses):
                    by_record[str(row["record_id"])].append(float(value))
                expected_fold_score = math.fsum(
                    math.fsum(values) / len(values) for values in by_record.values()
                ) / len(by_record)
                score_max = max(score_max, _assert_numeric_close(
                    "X0 selector raw fold NLL2", stored["nll2"],
                    expected_fold_score, atol=1e-9, rtol=1e-10))
                if int(stored["row_count"]) != len(losses):
                    raise ValueError("X0 selector score row support differs from rebuilt fold")
                score_by_eta[eta][validation] = expected_fold_score
                score_cell_count += 1
                record_rows[str(eta)] = [expected_fold_score]
        candidate_details: list[dict[str, Any]] = []
        aggregate: dict[float, float] = {}
        for candidate in selector.get("candidates", []):
            eta = float(candidate["eta"])
            independent = score_by_eta[eta]
            if set(independent) != set(pool):
                raise ValueError("X0 selector eta does not cover every validation animal")
            stored_by_validation = {
                str(item["animal"]): float(item["nll2"])
                for item in candidate.get("by_validation_animal", [])
            }
            if set(stored_by_validation) != set(pool):
                raise ValueError("X0 selector candidate summary has incomplete validation coverage")
            for animal in pool:
                score_max = max(score_max, _assert_numeric_close(
                    "X0 selector per-animal summary", stored_by_validation[animal],
                    independent[animal], atol=1e-9, rtol=1e-10))
            mean = math.fsum(independent[animal] for animal in pool) / len(pool)
            score_max = max(score_max, _assert_numeric_close(
                "X0 selector aggregate", candidate["mean_source_record_equal_nll2"],
                mean, atol=1e-9, rtol=1e-10))
            aggregate[eta] = mean
            candidate_details.append({
                "eta": eta, "mean_source_record_equal_nll2": mean,
                "by_validation_animal": [
                    {"animal": animal, "nll2": independent[animal]}
                    for animal in pool
                ],
            })
        selected_eta = min(aggregate, key=lambda eta: (aggregate[eta], -eta))
        if (float(selector["selected_eta"]) != selected_eta
                or float(source_pool["eta_shape0"]) != selected_eta):
            selection_mismatches.append({
                "source_anesthesia": anesthesia,
                "pool_animals": list(pool),
                "stored": selector.get("selected_eta"),
                "independent": selected_eta,
            })
        detail.append({
            "source_anesthesia": anesthesia, "pool_animals": list(pool),
            "selected_eta": selected_eta, "candidate_scores": candidate_details,
        })
    if selection_mismatches:
        raise ValueError("independently replayed X0 eta selection disagrees with saved policy")
    if score_cell_count != 265:
        raise ValueError(f"expected 265 X0 selector score cells, observed {score_cell_count}")
    return {
        "status": "replayed",
        "selector_pool_count": len(detail),
        "directed_score_cell_count": score_cell_count,
        "unique_reachable_CV_fit_count": len(used_cv_fit_ids),
        "saved_CV_fit_count": len(cv_fit_ids),
        "saved_CV_fits_unreached": sorted(cv_fit_ids - used_cv_fit_ids),
        "max_raw_NLL2_abs_diff": score_max,
        "max_source_scaler_RMS_abs_diff": scaling_max,
        "source_pool_results": detail,
    }


def _synthetic_target_score_replay(
    dataset: Mapping[str, Any], bundle: Mapping[str, Any],
    policy_by_pool: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
    runtimes: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
    stacks_by_identity: Mapping[str, Mapping[str, Any]],
    allowed_statusless_fit_ids: set[str] | None = None,
) -> dict[str, Any]:
    fits = bundle["fits"]
    results = bundle["results"]
    numerics = bundle["numerics"]
    tables = dataset["tables"]
    groups = a.gate4.old_data.animal_an_groups(tables)
    target_units: list[dict[str, Any]] = []
    pools: set[tuple[str, tuple[str, ...]]] = set()
    for anesthesia in ("0", "1"):
        for animal in groups[anesthesia]:
            plan = expected_transport_source_pool(tables, anesthesia, str(animal))
            unit = f"{animal}|{anesthesia}"
            target_units.append({"unit": unit, "target_anesthesia": anesthesia,
                                 "target_animal": str(animal), **plan})
            pools.add((plan["source_anesthesia"], tuple(plan["source_animals"])))
    cross_an = sorted(
        set(str(x) for x in groups["0"]) & set(str(x) for x in groups["1"]),
        key=lambda value: int(value))
    if (len(target_units) != 19 or len({str(x) for xs in groups.values() for x in xs}) != 17
            or cross_an != list(EXPECTED_DUAL_ANIMALS) or len(pools) != 6):
        raise ValueError("synthetic target roster does not exercise the frozen 19-unit/6-pool plan")

    result_rows = results.get("rows") or []
    expected_by_index = {int(row["row_index"]): row for row in result_rows}
    if (len(result_rows) != len(dataset["rows"])
            or set(expected_by_index) != set(range(len(dataset["rows"])))):
        raise ValueError("synthetic target row support is not complete and unique")
    weights = np.asarray([
        float(dataset["target_row_weight"][str(row["record_id"])])
        for row in dataset["rows"]
    ], dtype=np.float64)
    _assert_numeric_close(
        "target weight sum", math.fsum(float(x) for x in weights), 1.0,
        atol=1e-12, rtol=0.0)
    row_nll0 = np.full(len(dataset["rows"]), np.nan, dtype=np.float64)
    row_nll1 = np.full(len(dataset["rows"]), np.nan, dtype=np.float64)
    row_y = np.full((len(dataset["rows"]), 2), np.nan, dtype=np.float64)
    row_error = np.full((len(dataset["rows"]), 2), np.nan, dtype=np.float64)
    row_mP = np.full((len(dataset["rows"]), 2), np.nan, dtype=np.float64)
    row_x0 = np.full((len(dataset["rows"]), 8), np.nan, dtype=np.float64)
    row_x1 = np.full((len(dataset["rows"]), 10), np.nan, dtype=np.float64)
    unit_details: list[dict[str, Any]] = []
    nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] = {}
    maxima = {
        "X0": 0.0, "X1": 0.0, "Y": 0.0, "mP": 0.0,
        "error": 0.0, "weight": 0.0, "NLL2_X0": 0.0, "NLL2_X1": 0.0,
        "G_nuisance": 0.0, "final_shape_scaler_RMS": 0.0,
    }
    predictions_by_unit: dict[str, dict[str, Any]] = {}
    final_models_by_pool: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    source_pool_by_key = {
        (str(item["source_anesthesia"]),
         tuple(str(x) for x in item["pool_animals"])): item
        for item in fits.get("source_pools") or []
    }
    if set(source_pool_by_key) != pools:
        raise ValueError("serialized final source pools differ from reconstructed physical exclusions")
    for target in target_units:
        unit = str(target["unit"])
        anesthesia = str(target["target_anesthesia"])
        animal = str(target["target_animal"])
        source_an = str(target["source_anesthesia"])
        source_animals = tuple(str(x) for x in target["source_animals"])
        pool_key = (source_an, source_animals)
        policy = policy_by_pool.get(pool_key)
        if policy is None:
            raise ValueError("target unit has no exact source-only P policy")
        source_pool = source_pool_by_key[pool_key]
        selected = _source_policy_selected(policy)
        selected_pool = source_pool.get("selected_P") or {}
        if (float(selected_pool.get("rho")) != selected["rho"]
                or float(selected_pool.get("eta_P")) != selected["eta"]):
            raise ValueError("source pool P selector and runtime selected cell disagree")
        prediction = rebuild_transport_target_prediction(
            dataset, target_anesthesia=anesthesia, target_animal=animal,
            source_anesthesia=source_an, source_animals=source_animals,
            source_policy=policy["_internal"], source_p_runtime=runtimes[pool_key],
            nuisance_cache=nuisance_cache,
        )
        if prediction.get("status") != "ok" or not prediction["target_available"].all():
            raise ValueError("synthetic target source-policy prediction is incomplete")
        stored_nuisance = policy.get("source_nuisance_parameters") or {}
        nuisance = prediction["G_nuisance"]
        for field in ("mu", "B", "W", "V", "q", "record_weights"):
            maxima["G_nuisance"] = max(maxima["G_nuisance"], _assert_numeric_close(
                f"source-only G nuisance {field}", stored_nuisance.get(field),
                getattr(nuisance, field), atol=1e-12, rtol=1e-10))
        if [int(x) for x in stored_nuisance.get("record_lengths", [])] \
                != [int(x) for x in nuisance.record_lengths]:
            raise ValueError("source-only G nuisance record-length lineage mismatch")
        models = source_pool.get("models") or {}
        if set(models) != {"X0", "X1"}:
            raise ValueError("synthetic target source pool lacks both final K2 arms")
        parameters: dict[str, Any] = {}
        for arm in ("X0", "X1"):
            fit = models[arm]
            fit_identity = str(fit["fit_identity"])
            statusless_reuse = (
                fit.get("status") is None and allowed_statusless_fit_ids is not None
                and fit_identity in allowed_statusless_fit_ids)
            if fit.get("status") != "ok" and not statusless_reuse:
                raise ValueError(
                    f"final {arm} K2 fit is neither status=ok nor exact audited A reuse")
            identity = fit["identity_payload"]
            train_stack = stacks_by_identity.get(str(identity["source_stack_identity"]))
            if train_stack is None:
                raise ValueError("final target model lacks an independently rebuilt source stack")
            scale_diffs = _verify_shape_parameters_against_stack(
                fit["parameters"], identity, train_stack, arm,
                atol=1e-12, rtol=1e-10)
            maxima["final_shape_scaler_RMS"] = max(
                maxima["final_shape_scaler_RMS"], *scale_diffs.values())
            if float(identity["eta"]) != float(source_pool["eta_shape0"]):
                raise ValueError("final source-only shape model eta differs from X0 selection")
            parameters[arm] = fit["parameters"]
        final_models_by_pool[pool_key] = parameters
        indices = np.asarray(prediction["indices"], dtype=np.int64)
        if len(indices) == 0 or len(set(indices.tolist())) != len(indices):
            raise ValueError("synthetic target prediction has empty or duplicate row indices")
        y = np.asarray(prediction["Y"], dtype=np.float64)
        m_p = np.asarray(prediction["m_P"], dtype=np.float64)
        error = np.asarray(prediction["e"], dtype=np.float64)
        x0 = np.asarray(prediction["X0"], dtype=np.float64)
        x1 = np.asarray(prediction["X1"], dtype=np.float64)
        scores0 = score_shape_nll2(parameters["X0"], x0, error)
        scores1 = score_shape_nll2(parameters["X1"], x1, error)
        if (not np.isfinite(scores0).all() or not np.isfinite(scores1).all()
                or x0.shape != (len(indices), 8) or x1.shape != (len(indices), 10)):
            raise ValueError("synthetic target independent K2 score arrays are invalid")
        predictions_by_unit[unit] = prediction
        for local, global_index_value in enumerate(indices):
            index = int(global_index_value)
            if index not in expected_by_index:
                raise ValueError("independent prediction contains an unregistered target row")
            producer_row = expected_by_index[index]
            data_row = dataset["rows"][index]
            if (str(data_row["animal"]) != animal
                    or str(data_row["anesthesia"]) != anesthesia
                    or str(data_row["unit"]) != unit
                    or str(producer_row["unit"]) != unit
                    or str(producer_row["target_anesthesia"]) != anesthesia
                    or str(producer_row["source_anesthesia"]) != source_an
                    or [str(x) for x in producer_row["source_pool_animals"]]
                       != list(source_animals)):
                raise ValueError("synthetic target row or source/target AN lineage mismatch")
            if str(producer_row["source_policy_identity"]) != str(policy["policy_identity"]):
                raise ValueError("synthetic target row P policy identity mismatch")
            if (float(producer_row["rho_P"]) != selected["rho"]
                    or float(producer_row["eta_P"]) != selected["eta"]
                    or float(producer_row["eta_shape_X0"])
                       != float(models["X0"]["identity_payload"]["eta"])
                    or float(producer_row["eta_shape_X1"])
                       != float(models["X1"]["identity_payload"]["eta"])):
                raise ValueError("synthetic target row P/X0/X1 selected parameters mismatch")
            expected_weight = float(weights[index])
            maxima["X0"] = max(maxima["X0"], _assert_numeric_close(
                "target X0", producer_row["X0"], x0[local],
                atol=1e-12, rtol=1e-10))
            maxima["X1"] = max(maxima["X1"], _assert_numeric_close(
                "target X1", producer_row["X1"], x1[local],
                atol=1e-12, rtol=1e-10))
            maxima["Y"] = max(maxima["Y"], _assert_numeric_close(
                "target Y", producer_row["Y"], y[local],
                atol=1e-12, rtol=1e-10))
            maxima["mP"] = max(maxima["mP"], _assert_numeric_close(
                "target source P conditional mean", producer_row["mP_source"],
                m_p[local], atol=1e-10, rtol=1e-10))
            maxima["error"] = max(maxima["error"], _assert_numeric_close(
                "target source-P residual", producer_row["error"], error[local],
                atol=1e-12, rtol=1e-10))
            maxima["weight"] = max(maxima["weight"], _assert_numeric_close(
                "target original row weight", producer_row["weight"],
                expected_weight, atol=1e-15, rtol=0.0))
            maxima["NLL2_X0"] = max(maxima["NLL2_X0"], _assert_numeric_close(
                "target raw X0 NLL2", producer_row["nll2_X0"], scores0[local],
                atol=1e-9, rtol=1e-10))
            maxima["NLL2_X1"] = max(maxima["NLL2_X1"], _assert_numeric_close(
                "target raw X1 NLL2", producer_row["nll2_X1"], scores1[local],
                atol=1e-9, rtol=1e-10))
            row_nll0[index] = float(scores0[local])
            row_nll1[index] = float(scores1[local])
            row_y[index] = y[local]
            row_error[index] = error[local]
            row_mP[index] = m_p[local]
            row_x0[index] = x0[local]
            row_x1[index] = x1[local]
        unit_details.append({
            "unit": unit, "source_anesthesia": source_an,
            "target_anesthesia": anesthesia, "source_animals": list(source_animals),
            "source_records": list(prediction["source_records"]),
            "row_count": int(len(indices)), "rho_P": selected["rho"],
            "eta_P": selected["eta"],
            "eta_shape_X0": float(models["X0"]["identity_payload"]["eta"]),
            "eta_shape_X1": float(models["X1"]["identity_payload"]["eta"]),
            "shared_shape_eta": (
                float(models["X0"]["identity_payload"]["eta"])
                == float(models["X1"]["identity_payload"]["eta"])),
        })
    if not np.isfinite(row_nll0).all() or not np.isfinite(row_nll1).all():
        raise ValueError("synthetic target replay did not score the complete fixed row support")
    for array_name, expected in (
            ("target_row_index", np.arange(len(dataset["rows"]), dtype=np.int64)),
            ("target_weight", weights), ("target_Y", row_y),
            ("target_mP_source", row_mP), ("target_error", row_error),
            ("target_X0", row_x0), ("target_X1", row_x1),
            ("target_nll2_X0", row_nll0), ("target_nll2_X1", row_nll1),
            ("target_available", np.ones(len(dataset["rows"]), dtype=bool))):
        _assert_numeric_close(
            f"numeric artifact {array_name}", numerics[array_name], expected,
            atol=(1e-15 if array_name == "target_weight" else 1e-9),
            rtol=(0.0 if array_name == "target_weight" else 1e-10))

    nll0 = math.fsum(float(w * x) for w, x in zip(weights, row_nll0))
    nll1 = math.fsum(float(w * x) for w, x in zip(weights, row_nll1))
    primary = math.fsum(float(w * (one - zero))
                        for w, zero, one in zip(weights, row_nll0, row_nll1))
    mse2 = weighted_mse2(row_error, weights)
    original_weights_by_target_an = {
        anesthesia: math.fsum(
            float(weights[index]) for index, row in enumerate(dataset["rows"])
            if str(row["anesthesia"]) == anesthesia)
        for anesthesia in ("0", "1")
    }
    original_weights_by_unit = {
        unit: math.fsum(float(weights[index]) for index, row in enumerate(dataset["rows"])
                        if str(row["unit"]) == unit)
        for unit in sorted({str(row["unit"]) for row in dataset["rows"]})
    }
    directional: dict[str, Any] = {}
    for target_an in ("0", "1"):
        source_an = _opposite_anesthesia(target_an)
        selected_indices = [index for index, row in enumerate(dataset["rows"])
                            if str(row["anesthesia"]) == target_an]
        mass = math.fsum(float(weights[index]) for index in selected_indices)
        contribution = math.fsum(
            float(weights[index]) * float(row_nll1[index] - row_nll0[index])
            for index in selected_indices)
        directional[f"{source_an}->{target_an}"] = {
            "row_count": len(selected_indices),
            "original_weight_mass": mass,
            "global_primary_contribution": contribution,
            "within_direction_weighted_mean": contribution / mass,
        }
    stored_global = results["global_original_weighted_scores"]
    stored_primary = results["primary_delta_X1_minus_X0"]
    stored_mse = results["transported_P_MSE2_diagnostic"]
    aggregate_diffs = {
        "NLL2_X0": _assert_numeric_close(
            "global X0 score", stored_global["nll2_X0"]["within_subset_original_weighted_mean"],
            nll0, atol=1e-9, rtol=1e-10),
        "NLL2_X1": _assert_numeric_close(
            "global X1 score", stored_global["nll2_X1"]["within_subset_original_weighted_mean"],
            nll1, atol=1e-9, rtol=1e-10),
        "primary": _assert_numeric_close(
            "primary weighted delta", stored_primary["value"],
            primary, atol=1e-9, rtol=1e-10),
        "MSE2": _assert_numeric_close(
            "transported P MSE2 diagnostic",
            stored_mse["within_subset_original_weighted_mean"], mse2,
            atol=1e-10, rtol=1e-10),
    }
    for direction, independent in directional.items():
        stored = results["directions_source_to_target"][direction]
        aggregate_diffs[f"{direction}_delta"] = _assert_numeric_close(
            f"directional primary {direction}",
            stored["delta_X1_minus_X0"]["within_subset_original_weighted_mean"],
            independent["within_direction_weighted_mean"], atol=1e-9, rtol=1e-10)
        _assert_numeric_close(
            f"directional weight mass {direction}",
            stored["registered_original_weight_mass"],
            independent["original_weight_mass"], atol=1e-15, rtol=0.0)
        if int(stored["row_count"]) != int(independent["row_count"]):
            raise ValueError(f"directional target row count mismatch for {direction}")
    if not all(detail["shared_shape_eta"] for detail in unit_details):
        raise ValueError("synthetic final X0/X1 models do not share eta")
    return {
        "status": "independent_target_replay_complete",
        "row_count": len(dataset["rows"]), "unit_count": len(unit_details),
        "source_pool_count": len(source_pool_by_key),
        "weight_sum": math.fsum(float(x) for x in weights),
        "target_AN_weight_masses": original_weights_by_target_an,
        "unit_weight_masses": original_weights_by_unit,
        "NLL2_X0": nll0, "NLL2_X1": nll1,
        "primary_delta_X1_minus_X0": primary,
        "MSE2_diagnostic_only": mse2,
        "directional_summaries": directional,
        "max_abs_differences": maxima,
        "aggregate_abs_differences": aggregate_diffs,
        "units": unit_details,
        "predictions_by_unit": predictions_by_unit,
        "final_models_by_pool": final_models_by_pool,
    }


def _synthetic_prefix_boundary_check(
    dataset: Mapping[str, Any], target: Mapping[str, Any],
    source_policy: Mapping[str, Any], source_runtime: Mapping[str, Any],
    baseline_prediction: Mapping[str, Any],
) -> dict[str, Any]:
    """Exercise future suffix, changed own prefix, and missing final-label behavior."""
    from experiments.toyoshima_mode_transition_round import data as old_data

    target_an = str(target["target_anesthesia"])
    target_animal = str(target["target_animal"])
    source_an = str(target["source_anesthesia"])
    source_animals = tuple(str(x) for x in target["source_animals"])
    unit = str(target["unit"])
    target_records = [str(x) for x in target["target_records"]]
    if not target_records:
        raise ValueError("prefix boundary check target unit has no records")
    record = target_records[0]
    baseline_indices = np.asarray(baseline_prediction["indices"], dtype=np.int64)
    row_in_record = [
        index for index in baseline_indices
        if str(dataset["rows"][int(index)]["record_id"]) == record
    ]
    if not row_in_record:
        raise ValueError("prefix boundary check lacks selected record rows")

    def rebuilt(changed: Mapping[str, Any]) -> dict[str, Any]:
        return rebuild_transport_target_prediction(
            changed, target_anesthesia=target_an, target_animal=target_animal,
            source_anesthesia=source_an, source_animals=source_animals,
            source_policy=source_policy, source_p_runtime=source_runtime)

    suffix = copy.deepcopy(dataset)
    suffix_states = suffix["states"][record]["Z"]
    suffix_states[-1] = np.asarray(suffix_states[-1], dtype=np.float64) + np.asarray([0.73, -0.41])
    suffix["rows"] = old_data.build_design_rows(suffix["tables"], suffix["states"])
    suffix["rows_by_record"] = defaultdict(list)
    for index, row in enumerate(suffix["rows"]):
        suffix["rows_by_record"][str(row["record_id"])].append(index)
    suffix_prediction = rebuilt(suffix)
    if suffix_prediction.get("status") != "ok":
        raise ValueError("future suffix corruption made a valid prefix prediction unavailable")
    base_record_indices = np.asarray(row_in_record, dtype=np.int64)
    suffix_record_indices = np.asarray([
        int(index) for index in suffix_prediction["indices"]
        if str(suffix["rows"][int(index)]["record_id"]) == record
    ], dtype=np.int64)
    if len(suffix_record_indices) != len(base_record_indices):
        raise ValueError("future suffix corruption changed target row support")
    suffix_features = _max_abs_difference(
        baseline_prediction["X0"][
            [int(np.where(baseline_indices == index)[0][0]) for index in base_record_indices]],
        suffix_prediction["X0"][
            [int(np.where(suffix_prediction["indices"] == index)[0][0])
             for index in suffix_record_indices]])
    suffix_features = max(suffix_features, _max_abs_difference(
        baseline_prediction["X1"][
            [int(np.where(baseline_indices == index)[0][0]) for index in base_record_indices]],
        suffix_prediction["X1"][
            [int(np.where(suffix_prediction["indices"] == index)[0][0])
             for index in suffix_record_indices]]))
    suffix_means = _max_abs_difference(
        baseline_prediction["m_P"][
            [int(np.where(baseline_indices == index)[0][0]) for index in base_record_indices]],
        suffix_prediction["m_P"][
            [int(np.where(suffix_prediction["indices"] == index)[0][0])
             for index in suffix_record_indices]])
    if suffix_features > 1e-12 or suffix_means > 1e-12:
        raise ValueError("future suffix corruption changed an earlier prefix feature or P mean")

    prefix = copy.deepcopy(dataset)
    prefix_states = prefix["states"][record]["Z"]
    prefix_states[0] = np.asarray(prefix_states[0], dtype=np.float64) + np.asarray([0.19, -0.13])
    prefix["rows"] = old_data.build_design_rows(prefix["tables"], prefix["states"])
    prefix["rows_by_record"] = defaultdict(list)
    for index, row in enumerate(prefix["rows"]):
        prefix["rows_by_record"][str(row["record_id"])].append(index)
    prefix_prediction = rebuilt(prefix)
    if prefix_prediction.get("status") != "ok":
        raise ValueError("changed target prefix made prediction unavailable")
    base_local = int(np.where(baseline_indices == base_record_indices[0])[0][0])
    prefix_global = int(prefix["rows_by_record"][record][0])
    prefix_local = int(np.where(
        prefix_prediction["indices"] == prefix_global)[0][0])
    changed_features = max(
        _max_abs_difference(
            baseline_prediction["X0"][base_local],
            prefix_prediction["X0"][prefix_local]),
        _max_abs_difference(
            baseline_prediction["X1"][base_local],
            prefix_prediction["X1"][prefix_local]))
    if changed_features <= 1e-8:
        raise ValueError("own-prefix perturbation failed to alter the independently rebuilt features")
    _assert_numeric_close(
        "perturbed prefix P mean independently rebuilt",
        prefix_prediction["m_P"][prefix_local],
        a.p_mean_from_legacy_payload(
            source_runtime["payload"],
            np.asarray(prefix_prediction["X_b"][prefix_local]),
            np.asarray(prefix_prediction["g"][prefix_local]),
            np.asarray(prefix_prediction["d"][prefix_local]),
            float(source_policy["selected"]["rho"]))[0],
        atol=1e-12, rtol=1e-12)

    missing = copy.deepcopy(dataset)
    missing_state = missing["states"][record]
    missing_states = missing_state["Z"]
    missing_states[-1] = np.asarray([np.nan, np.nan], dtype=np.float64)
    missing_state["window_status"][-1] = old_data.STATUS_NONFINITE_WINDOW
    missing["rows"] = old_data.build_design_rows(missing["tables"], missing["states"])
    missing["rows_by_record"] = defaultdict(list)
    for index, row in enumerate(missing["rows"]):
        missing["rows_by_record"][str(row["record_id"])].append(index)
    missing_prediction = rebuilt(missing)
    if missing_prediction.get("status") != "ok":
        raise ValueError("missing final target label prevented feature/prediction reconstruction")
    missing_local = int(np.where(
        missing_prediction["indices"] == missing["rows_by_record"][record][-1])[0][0])
    if bool(missing_prediction["target_available"][missing_local]):
        raise ValueError("missing final target label was not marked unavailable")
    _assert_numeric_close(
        "missing-label prediction X0",
        missing_prediction["X0"][missing_local],
        baseline_prediction["X0"][
            int(np.where(baseline_indices == base_record_indices[-1])[0][0])],
        atol=1e-12, rtol=1e-12)
    _assert_numeric_close(
        "missing-label prediction X1",
        missing_prediction["X1"][missing_local],
        baseline_prediction["X1"][
            int(np.where(baseline_indices == base_record_indices[-1])[0][0])],
        atol=1e-12, rtol=1e-12)
    _assert_numeric_close(
        "missing-label prediction mP",
        missing_prediction["m_P"][missing_local],
        baseline_prediction["m_P"][
            int(np.where(baseline_indices == base_record_indices[-1])[0][0])],
        atol=1e-12, rtol=1e-12)
    return {
        "status": "passed",
        "unit": unit,
        "future_suffix_max_abs_feature_difference": suffix_features,
        "future_suffix_max_abs_mP_difference": suffix_means,
        "own_prefix_first_row_feature_max_abs_change": changed_features,
        "own_prefix_mP_change_required": False,
        "missing_final_label_target_available": False,
        "missing_final_label_prediction_features_and_mP_match": True,
    }


def _audit_reused_A_reduced_models(
    dataset: Mapping[str, Any],
    bundle: Mapping[str, Any],
    policy_by_pool: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
    stacks_by_pool: Mapping[tuple[str, tuple[str, ...]], Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify the two exact A reuses; validate lineage for the two old-cache peers."""
    if sha256_file(A_EXECUTION_RECEIPT) != A_EXECUTION_RECEIPT_SHA256:
        raise ValueError("matched_eta Gate2 execution receipt differs from frozen binding")
    a_execution_receipt = json.loads(A_EXECUTION_RECEIPT.read_text(encoding="utf-8"))
    main_release = a_execution_receipt.get("main_release") or {}
    expected_a_release_path = (
        "experiments/toyoshima_shape_generalization_round/review/"
        "matched_eta_gate2_replay_release.json")
    if (main_release.get("path") != expected_a_release_path
            or main_release.get("sha256") != A_REAL_RELEASE_RECEIPT_SHA256
            or sha256_file(A_REAL_RELEASE_RECEIPT) != A_REAL_RELEASE_RECEIPT_SHA256):
        raise ValueError("matched_eta Gate2 release receipt differs from its frozen execution binding")
    a_bundle = a.load_immutable_bundle(A_REAL_BUNDLE_DIR, A_REAL_RELEASE_RECEIPT)
    a_units = a_bundle["fits"].get("units") or {}
    source_pools = {
        (str(item["source_anesthesia"]),
         tuple(str(x) for x in item["pool_animals"])): item
        for item in bundle["fits"].get("source_pools") or []
    }
    groups = groups_for_dataset(dataset)
    dual = sorted(set(groups["0"]) & set(groups["1"]), key=lambda value: int(value))
    if dual != list(EXPECTED_DUAL_ANIMALS):
        raise ValueError("A reuse audit physical dual-AN roster is not exactly {15,17}")
    checks: list[dict[str, Any]] = []
    statusless_ids: set[str] = set()
    expected_pool_keys: set[tuple[str, tuple[str, ...]]] = set()
    a_reuse_count = 0
    old_cache_count = 0
    run_sha = a.LEGACY_PINS["experiments/toyoshima_residual_cards/shape/run.py"]
    model_sha = a.LEGACY_PINS["experiments/toyoshima_residual_cards/shape/model.py"]
    for target_an in ("0", "1"):
        for animal in dual:
            target_plan = expected_transport_source_pool(
                dataset["tables"], target_an, animal)
            source_an = str(target_plan["source_anesthesia"])
            animals = tuple(str(x) for x in target_plan["source_animals"])
            pool_key = (source_an, animals)
            expected_pool_keys.add(pool_key)
            source_pool = source_pools.get(pool_key)
            stack = stacks_by_pool.get(pool_key)
            if source_pool is None or stack is None:
                raise ValueError("dual-AN reduced source pool lacks an independent B stack/model")
            a_unit = f"{animal}|{source_an}"
            a_unit_record = a_units.get(a_unit)
            if not isinstance(a_unit_record, Mapping):
                raise ValueError(f"immutable A unit is missing for reduced source: {a_unit}")
            a_model = (a_unit_record.get("models") or {}).get("X1_matched_eta0")
            b_model = (source_pool.get("models") or {}).get("X1")
            if not isinstance(a_model, Mapping) or not isinstance(b_model, Mapping):
                raise ValueError(f"A/B reduced X1 model missing for {pool_key}")
            a_fit_identity = str(a_model.get("fit_identity", ""))
            a_identity = a_model.get("identity_payload")
            b_fit_identity = str(b_model.get("fit_identity", ""))
            b_identity = b_model.get("identity_payload")
            if (not a_fit_identity or not isinstance(a_identity, Mapping)
                    or not b_fit_identity or not isinstance(b_identity, Mapping)
                    or a_model.get("failure") is not None):
                raise ValueError("reduced A/B shape records lack fit identity/payload")
            nested_ids: dict[str, str] = {}
            nested_records: dict[str, list[str]] = {}
            for source_animal in animals:
                nested_pool = tuple(x for x in animals if x != source_animal)
                nested_policy = policy_by_pool.get((source_an, nested_pool))
                if nested_policy is None:
                    raise ValueError("reduced source stack lacks its independently checked nested P policy")
                nested_ids[source_animal] = str(nested_policy["policy_identity"])
                nested_records[source_animal] = [
                    str(x) for x in a.gate4.old_data.pool_records(
                        dataset["tables"], source_an, [source_animal])
                ]
            if (str(b_identity.get("source_stack_identity")) != str(stack["identity"])
                    or [str(x) for x in b_identity.get("ordered_pool_animals", [])]
                       != list(animals)
                    or b_identity.get("source_policy_identities") != nested_ids
                    or b_identity.get("source_records_by_animal") != nested_records
                    or float(b_identity.get("eta")) != float(source_pool["eta_shape0"])):
                raise ValueError("reduced B X1 identity is not bound to rebuilt source lineage/shared eta")
            recomputed = a.verify_fit_identity(
                dataset, source_an, animals, "X1", float(b_identity["eta"]), stack,
                run_sha, model_sha, b_fit_identity, b_identity)
            if not recomputed.get("ok"):
                raise ValueError("pinned Gate4 shape-fit identity reconstruction rejects reduced B X1")
            if b_model.get("origin") == "matched_eta_X1_matched_eta0":
                if b_fit_identity != a_fit_identity:
                    raise ValueError("B labels an A reuse but does not retain the exact A fit identity")
                cache = a_model.get("cache")
                if (not isinstance(cache, Mapping)
                        or a_model.get("origin") != "fit_new_eta0"
                        or b_identity != a_identity
                        or canonical_json_sha256(b_model.get("parameters"))
                           != canonical_json_sha256(a_model.get("parameters"))
                        or b_model.get("failure") is not None
                        or b_model.get("status") not in {None, "ok"}):
                    raise ValueError(
                        "B A-reuse model differs from immutable A identity/parameters/origin")
                cache_path = _resolve_repo_file(
                    cache.get("path"), label="A matched shape cache", root=a.A_CARD_DIR)
                expected_cache_root = (a.A_CARD_DIR / "cache" / "shape").resolve()
                if (cache_path.parent != expected_cache_root
                        or cache_path.name != f"{a_fit_identity}.json"
                        or not cache_path.is_file()):
                    raise ValueError("A reuse cache is not the exact immutable shape-cache path")
                cache_sha = sha256_file(cache_path)
                if cache_sha != str(cache.get("sha256")):
                    raise ValueError("A reused shape-cache whole-file SHA differs from fit metadata")
                cache_payload = json.loads(cache_path.read_text(encoding="utf-8"))
                if (cache_payload.get("fit_identity") != a_fit_identity
                        or cache_payload.get("identity_payload") != a_identity
                        or float(cache_payload.get("eta")) != float(a_identity["eta"])
                        or cache_payload.get("arm") != "X1"
                        or canonical_json_sha256(cache_payload.get("parameters"))
                           != canonical_json_sha256(a_model.get("parameters"))):
                    raise ValueError("A exact cache payload differs from the released fit record")
                if b_model.get("status") is None:
                    statusless_ids.add(b_fit_identity)
                a_reuse_count += 1
                checks.append({
                    "target_unit": f"{animal}|{target_an}", "A_unit": a_unit,
                    "reuse_type": "exact_immutable_A",
                    "source_anesthesia": source_an, "source_animals": list(animals),
                    "fit_identity": b_fit_identity,
                    "cache_path": str(cache_path.relative_to(ROOT)),
                    "cache_sha256": cache_sha, "identity_recomputed": True,
                })
            else:
                if (b_model.get("origin") != "old_shape_selection"
                        or b_fit_identity != a_fit_identity
                        or b_identity != a_identity
                        or a_model.get("origin") != "reused_exact_identity"
                        or canonical_json_sha256(b_model.get("parameters"))
                           != canonical_json_sha256(a_model.get("parameters"))
                        or b_model.get("status") != "ok"
                        or b_model.get("failure") is not None
                        or not isinstance(b_model.get("parameters"), Mapping)):
                    raise ValueError(
                        "B old-shape reduced model differs from its exact immutable A legacy identity")
                old_cache_count += 1
                checks.append({
                    "target_unit": f"{animal}|{target_an}", "A_unit": a_unit,
                    "reuse_type": "exact_legacy_cache_identity",
                    "source_anesthesia": source_an, "source_animals": list(animals),
                    "fit_identity": b_fit_identity, "identity_recomputed": True,
                })
    if (len(expected_pool_keys) != 4 or len(checks) != 4
            or a_reuse_count != 2 or old_cache_count != 2
            or len(statusless_ids) not in {0, 1, 2}):
        raise ValueError(
            "dual-AN reduced pools must resolve to exactly two A reuses and two old-cache fits")
    if set(source_pools) & expected_pool_keys != expected_pool_keys:
        raise ValueError("one or more expected physical dual-AN reduced source pools is absent")
    return {
        "status": "two_exact_A_reuses_and_two_old_shape_fits_identity_checked",
        "A_reuse_count": a_reuse_count, "old_cache_fit_count": old_cache_count,
        "statusless_fit_identities": sorted(statusless_ids), "models": checks,
        "A_gate2_replay_release_sha256": A_REAL_RELEASE_RECEIPT_SHA256,
        "A_bundle_manifest_sha256": a_bundle["manifest_sha256"],
        "A_artifact_sha256": a_bundle["verified_files"],
    }


def _replay_new_full_outer_p_selectors(
    dataset: Mapping[str, Any],
    source_policy_records: Sequence[Mapping[str, Any]],
    load_cache: Any,
    *,
    synthetic_fixture: bool = False,
    atol: float = 1e-9, rtol: float = 1e-10,
) -> dict[str, Any]:
    """Independently replay new full/outer raw P CV cells from verified fits."""
    plan = enumerate_nested_transport_coverage(dataset["tables"])
    independent_plan_match = plan.get("status") == "ok"
    if not independent_plan_match and not synthetic_fixture:
        raise ValueError("independent source roster plan cannot enumerate full/outer P pools")
    if independent_plan_match:
        expected_by_kind: dict[str, set[tuple[str, tuple[str, ...]]]] = {
            "outer": {
                (str(item["source_anesthesia"]),
                 tuple(str(x) for x in item["pool_animals"]))
                for item in plan["candidate_fit_pools"]["exclude_1"]
            },
            "transport_full_source": {
                (str(item["source_anesthesia"]),
                 tuple(str(x) for x in item["pool_animals"]))
                for item in plan["selected_full_source_pools"]
            },
        }
    else:
        # The numbered synthetic fixture intentionally has a different roster.
        # Its policy cells remain a math smoke only; real mode never takes this branch.
        expected_by_kind = {
            kind: {
                (str(policy["anesthesia"]),
                 tuple(str(x) for x in policy["pool_animals"]))
                for policy in source_policy_records
                if str(policy.get("pool_kind")) == kind
            }
            for kind in ("outer", "transport_full_source")
        }
    expected_keys = {
        (kind, anesthesia, pool)
        for kind, pools in expected_by_kind.items()
        for anesthesia, pool in pools
    }
    expected_fold_count = sum(
        len(pool) for pools in expected_by_kind.values()
        for _, pool in pools)
    expected_score_cells = expected_fold_count * len(p_grid())
    if len(expected_keys) != 21 or expected_fold_count <= 0:
        raise ValueError("independent source roster plan does not yield 21 selector policies")
    details: list[dict[str, Any]] = []
    score_max = 0.0
    score_cells = 0
    fold_count = 0
    replayed_keys: set[tuple[str, str, tuple[str, ...]]] = set()
    nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] = {}
    for policy in source_policy_records:
        kind = str(policy["pool_kind"])
        if kind not in expected_by_kind:
            continue
        anesthesia = str(policy["anesthesia"])
        animals = tuple(str(x) for x in policy["pool_animals"])
        policy_key = (kind, anesthesia, animals)
        if policy_key not in expected_keys or policy_key in replayed_keys:
            raise ValueError("new full/outer P policy set differs from independently enumerated source pools")
        replayed_keys.add(policy_key)
        payloads_by_fit_pool: dict[
            tuple[str, ...], dict[tuple[float, float], Mapping[str, Any] | None]
        ] = {}
        jobs_by_validation: dict[str, list[str]] = {}
        for validation in animals:
            fit_pool = tuple(animal for animal in animals if animal != validation)
            cell_payloads: dict[tuple[float, float], Mapping[str, Any] | None] = {}
            job_keys: list[str] = []
            for rho, eta in p_grid():
                job = expected_p_fit_job(dataset, anesthesia, fit_pool, rho, eta)
                cell_payloads[(rho, eta)] = load_cache(job)["payload"]
                job_keys.append(str(job["key"]))
            payloads_by_fit_pool[fit_pool] = cell_payloads
            jobs_by_validation[validation] = job_keys
        replay = replay_p_policy_selection(
            dataset, anesthesia, animals, payloads_by_fit_pool,
            nuisance_cache=nuisance_cache)
        if replay.get("status") != "selected":
            raise ValueError("independent full/outer P selector replay was unavailable")
        stored_candidates = {
            (float(item["rho"]), float(item["eta"])): item
            for item in policy.get("candidate_scores", [])
        }
        if set(stored_candidates) != set(p_grid()):
            raise ValueError("saved full/outer P selector lacks the exact 25-cell grid")
        for cell, candidate in stored_candidates.items():
            stored_fold_scores = {
                str(item["validation_animal"]): float(item["raw_nll2"])
                for item in candidate.get("by_validation", [])
            }
            if set(stored_fold_scores) != set(animals):
                raise ValueError("saved P CV scores omit a validation animal")
            for validation in animals:
                independent = replay["folds"][validation]["scores_by_cell"][cell]
                score_max = max(score_max, _assert_numeric_close(
                    "full/outer P raw CV NLL2", stored_fold_scores[validation],
                    independent, atol=atol, rtol=rtol))
                score_cells += 1
        selected = replay["selection"]["selected"]
        actual_selected = _source_policy_selected(policy)
        if (float(selected["rho"]) != actual_selected["rho"]
                or float(selected["eta"]) != actual_selected["eta"]):
            raise ValueError("independent P selection differs from frozen full/outer policy")
        for fold in policy.get("folds", []):
            validation = str(fold["validation_animal"])
            if [str(x) for x in fold.get("candidate_job_keys", [])] \
                    != jobs_by_validation[validation]:
                raise ValueError("P selector fold job-key order differs from the frozen grid")
            expected_pool = [animal for animal in animals if animal != validation]
            if [str(x) for x in fold.get("fit_pool_animals", [])] != expected_pool:
                raise ValueError("P selector fold fit pool contains a wrong animal")
            fold_count += 1
        details.append({
            "pool_kind": str(policy["pool_kind"]),
            "source_anesthesia": anesthesia, "source_animals": list(animals),
            "selected": selected, "candidate_count": len(stored_candidates),
            "validation_fold_count": len(animals),
            "by_candidate": [
                {
                    "rho": float(rho), "eta": float(eta),
                    "mean_raw_nll2": float(
                        replay["selection"]["candidate_scores"][(rho, eta)]),
                    "by_validation_animal": [
                        {"animal": validation,
                         "raw_nll2": float(
                             replay["folds"][validation]["scores_by_cell"][(rho, eta)])}
                        for validation in animals
                    ],
                }
                for rho, eta in p_grid()
            ],
        })
    if replayed_keys != expected_keys:
        raise ValueError(
            "replayed full/outer P policies do not equal independently enumerated source pools")
    if (score_cells != expected_score_cells
            or fold_count != expected_fold_count
            or len(details) != len(expected_keys)):
        raise ValueError(
            f"expected {expected_score_cells} full/outer P CV cells, "
            f"{expected_fold_count} folds, {len(expected_keys)} policies; got "
            f"{score_cells}/{fold_count}/{len(details)}")
    return {
        "policies": details, "policy_count": len(details),
        "validation_fold_count": fold_count, "raw_score_cell_count": score_cells,
        "independently_expected_validation_fold_count": expected_fold_count,
        "independently_expected_raw_score_cell_count": expected_score_cells,
        "pool_set_matches_independent_source_roster_plan": True,
        "max_raw_NLL2_abs_diff": score_max,
    }


def audit_synthetic_transport_bundle(
    output_dir: Path, *, argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Full independent Gate3 synthetic replay; never accepts real-mode bundles."""
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    started = time.perf_counter()
    pin_hashes = verify_frozen_reference_pins()
    enforce_runtime_boundary()
    bundle = load_synthetic_transport_bundle(output_dir)
    dataset = build_synthetic_transport_dataset()
    if dataset["input_identity"] != str(bundle["smoke"]["input_identity"]):
        raise ValueError("reconstructed synthetic input identity differs from smoke manifest")
    fits = bundle["fits"]
    source_policy_records = fits.get("source_policies") or []
    if not source_policy_records:
        raise ValueError("synthetic fits artifact has no source P policies")
    pure_cache: dict[tuple[str, str], dict[str, Any]] = {}
    policy_by_pool: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    runtimes: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    summary_results: dict[str, Any] = {}
    policy_kinds: dict[str, int] = defaultdict(int)
    for raw_policy in source_policy_records:
        anesthesia = str(raw_policy["anesthesia"])
        pool = tuple(str(x) for x in raw_policy["pool_animals"])
        key = (anesthesia, pool)
        if key in policy_by_pool:
            raise ValueError("synthetic fits repeats a source P policy pool")
        internal, runtime = _policy_runtime_from_cache(
            dataset, raw_policy, bundle["attempt_root"], pure_cache)
        adapted = dict(raw_policy)
        adapted["_internal"] = internal
        policy_by_pool[key] = adapted
        runtimes[key] = runtime
        kind = str(raw_policy["pool_kind"])
        policy_kinds[kind] += 1
        summary_results[f"{anesthesia}:{','.join(pool)}"] = _check_serialized_policy_summary(
            raw_policy, atol=1e-9, rtol=1e-10)
    p_selection_replay = _replay_new_full_outer_p_selectors(
        dataset, source_policy_records,
        lambda job: _synthetic_pure_cache(
            bundle["attempt_root"], dataset, job, pure_cache),
        synthetic_fixture=True)
    p_selection_details = p_selection_replay["policies"]
    p_score_max = p_selection_replay["max_raw_NLL2_abs_diff"]
    p_score_cells = p_selection_replay["raw_score_cell_count"]
    p_fold_count = p_selection_replay["validation_fold_count"]

    stacks_by_pool, stack_report = _rebuild_synthetic_source_stacks(
        dataset, bundle, pure_cache, policy_by_pool, runtimes)
    stacks_by_identity = {
        str(stack["identity"]): stack for stack in stacks_by_pool.values()
    }
    shape_cv = _replay_synthetic_shape_cv(
        bundle, stacks_by_pool, stacks_by_identity)
    target_replay = _synthetic_target_score_replay(
        dataset, bundle, policy_by_pool, runtimes, stacks_by_identity)
    first_unit = next(
        item for item in target_replay["units"]
        if item["target_anesthesia"] == "0")
    prefix_plan = next(item for item in (
        {"unit": unit, "target_anesthesia": anesthesia,
         "target_animal": animal,
         **expected_transport_source_pool(dataset["tables"], anesthesia, animal)}
        for anesthesia in ("0", "1") for animal in groups_for_dataset(dataset)[anesthesia]
        for unit in [f"{animal}|{anesthesia}"])
        if item["unit"] == first_unit["unit"])
    prefix_pool_key = (str(prefix_plan["source_anesthesia"]),
                       tuple(str(x) for x in prefix_plan["source_animals"]))
    prefix_check = _synthetic_prefix_boundary_check(
        dataset, prefix_plan, policy_by_pool[prefix_pool_key]["_internal"],
        runtimes[prefix_pool_key],
        target_replay["predictions_by_unit"][first_unit["unit"]])
    elapsed = time.perf_counter() - started
    report = {
        "schema": "toyoshima_shape_generalization_transport_gate3_synthetic_reference_v1",
        "status": "synthetic_independent_numeric_replay_complete",
        "scientific_status": "NOT_ASSESSED",
        "real_payload_loaded": False,
        "real_feature_prediction_or_score_computed": False,
        "producer_fit_score_selector_modules_imported": False,
        "independence_boundary": (
            "Reuses the pinned Gate4 independent Gaussian/K2-density helpers and "
            "frozen legacy data/G/prefix/P-density primitives. No transport producer "
            "fit/score/selector implementation is imported. P and shape parameter "
            "fits are replayed from hash-verified saved payloads; no shape EM refit.")
        ,
        "execution": {
            "started_utc": started_utc,
            "wall_seconds": elapsed,
            "python_executable": sys.executable,
            "argv": list(argv if argv is not None else sys.argv),
            "process_exit": 0,
        },
        "bindings": {
            "reference_file_sha256_at_run": sha256_file(Path(__file__)),
            "frozen_reference_pins": pin_hashes,
            "transport_protocol_sha256": TRANSPORT_PROTOCOL_SHA256,
            "freeze_manifest_sha256": FREEZE_MANIFEST_SHA256,
            "smoke_expectations_sha256": SMOKE_EXPECTATIONS_SHA256,
            "main_disposition_sha256": MAIN_DISPOSITION_SHA256,
            "implementation_release_sha256": IMPLEMENTATION_RELEASE_SHA256,
            "A_execution_receipt_sha256": A_EXECUTION_RECEIPT_SHA256,
            "bundle_manifest_sha256": bundle["manifest_sha256"],
            "artifact_sha256": bundle["file_sha256"],
            "process_receipt_sha256": bundle["process_receipt_sha256"],
            "smoke_checks_sha256": bundle["smoke_sha256"],
            "producer_smoke_status": bundle["smoke"]["status"],
            "producer_smoke_failed_checks": bundle["smoke"].get("failed_check_names", []),
        },
        "coverage": {
            "source_policy_counts_by_kind": dict(sorted(policy_kinds.items())),
            "source_policy_summary_arithmetic_checks": {
                "count": sum(
                    result.get("status")
                    == "summary_arithmetic_checked_not_numerically_replayed"
                    for result in summary_results.values()),
                "numerical_fold_replay": False,
                "checks": summary_results,
            },
            "new_full_outer_P_selector_replay": {
                "policy_count": len(p_selection_details),
                "validation_fold_count": p_fold_count,
                "raw_score_cell_count": p_score_cells,
                "max_raw_NLL2_abs_diff": p_score_max,
                "policies": p_selection_details,
            },
            "source_OOF_replay": stack_report,
            "X0_eta_CV_replay": shape_cv,
            "target_prediction_scoring": {
                key: value for key, value in target_replay.items()
                if key not in {"predictions_by_unit", "final_models_by_pool"}
            },
            "prefix_future_suffix_missing_label_smoke": prefix_check,
            "pure_P_cache_payloads_hash_verified": len(pure_cache),
        },
        "disposition": (
            "This is an independent synthetic technical replay only. It is not "
            "the actual-data Gate3 numeric review and does not assign a scientific PASS.")
    }
    return report


def audit_real_transport_bundle(
    output_dir: Path, main_postrun_receipt: Path, *,
    argv: Sequence[str] | None = None,
    phase_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full independent real Gate3 replay after explicit Main release."""
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    started = time.perf_counter()
    bundle = load_real_transport_bundle(output_dir, main_postrun_receipt, phase_state)
    dataset = bundle["dataset"]
    fits = bundle["fits"]
    coverage = enumerate_nested_transport_coverage(dataset["tables"])
    if (coverage.get("status") != "ok"
            or int(fits.get("shape_fit_count", -1)) != len(fits.get("shape_fits") or [])):
        raise ValueError("real fits do not match complete nested coverage/shape-fit count metadata")
    shape_counts = fits.get("shape_fit_counts") or {}
    if (int(shape_counts.get("fresh_fits_this_process", -1)) != 80
            or int(shape_counts.get("reused_matched_eta_shape_fits", -1)) != 2
            or int(shape_counts.get("reused_old_shape_fits", -1)) != 181):
        raise ValueError(
            "real shape slots differ from frozen 80-new/2-A-reuse/181-old-cache counts")
    if int(fits.get("shape_fit_count", -1)) != 263:
        raise ValueError("real shape model slots do not total the observed 263")
    source_policy_records = list(fits.get("source_policies") or [])
    if len(source_policy_records) != 221:
        raise ValueError("real bundle lacks the complete 221 source-only P policy set")
    pure_cache: dict[tuple[str, str], dict[str, Any]] = {}
    policy_by_pool: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    runtimes: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    policy_kinds: dict[str, int] = defaultdict(int)
    summary_results: dict[str, Any] = {}
    for raw_policy in source_policy_records:
        anesthesia = str(raw_policy["anesthesia"])
        pool = tuple(str(x) for x in raw_policy["pool_animals"])
        key = (anesthesia, pool)
        if key in policy_by_pool:
            raise ValueError("real fits repeats a source P policy pool")
        internal, runtime = _policy_runtime_from_cache(
            dataset, raw_policy, None, pure_cache,
            cache_index=bundle["pure_cache_index"])
        adapted = dict(raw_policy)
        adapted["_internal"] = internal
        policy_by_pool[key] = adapted
        runtimes[key] = runtime
        kind = str(raw_policy["pool_kind"])
        policy_kinds[kind] += 1
        summary_results[f"{anesthesia}:{','.join(pool)}"] = _check_serialized_policy_summary(
            raw_policy, atol=1e-9, rtol=1e-10)
    checked_inner_summaries = sum(
        str(raw_policy["pool_kind"]) == "inner"
        and summary_results[
            f"{raw_policy['anesthesia']}:{','.join(raw_policy['pool_animals'])}"
        ].get("status") == "summary_arithmetic_checked_not_numerically_replayed"
        for raw_policy in source_policy_records)
    if checked_inner_summaries != 200:
        raise ValueError(
            f"expected arithmetic-only checks for 200 reused inner P summaries; "
            f"observed {checked_inner_summaries}")
    if dict(policy_kinds) != {"inner": 200, "outer": 19, "transport_full_source": 2}:
        raise ValueError(f"real P policy family counts differ from frozen plan: {policy_kinds}")
    p_selection_replay = _replay_new_full_outer_p_selectors(
        dataset, source_policy_records,
        lambda job: _real_pure_cache(
            dataset, job, bundle["pure_cache_index"], pure_cache))
    stacks_by_pool, stack_report = _rebuild_synthetic_source_stacks(
        dataset, bundle, pure_cache, policy_by_pool, runtimes)
    if phase_state is not None:
        phase_state["real_feature_prediction_or_score_computed"] = True
    stacks_by_identity = {
        str(stack["identity"]): stack for stack in stacks_by_pool.values()
    }
    a_reuse = _audit_reused_A_reduced_models(
        dataset, bundle, policy_by_pool, stacks_by_pool)
    allowed_statusless = set(a_reuse["statusless_fit_identities"])
    shape_cv = _replay_synthetic_shape_cv(
        bundle, stacks_by_pool, stacks_by_identity, allowed_statusless)
    target_replay = _synthetic_target_score_replay(
        dataset, bundle, policy_by_pool, runtimes, stacks_by_identity,
        allowed_statusless)
    if phase_state is not None:
        phase_state["target_prediction_and_score_computed"] = True
    by_target_an: dict[str, int] = defaultdict(int)
    for row in dataset["rows"]:
        by_target_an[str(row["anesthesia"])] += 1
    if dict(by_target_an) != {"0": 720, "1": 456}:
        raise ValueError(f"real target row partition differs from fixed AN support: {by_target_an}")
    if target_replay["row_count"] != EXPECTED_TARGET_ROWS \
            or target_replay["unit_count"] != 19 or target_replay["source_pool_count"] != 6:
        raise ValueError("real independent target replay lost registered rows, units or pools")
    for anesthesia, expected_mass in EXPECTED_TARGET_AN_MASSES.items():
        _assert_numeric_close(
            f"target AN{anesthesia} registered original weight mass",
            target_replay["target_AN_weight_masses"][anesthesia],
            expected_mass, atol=1e-15, rtol=0.0)
    first_unit = next(item for item in target_replay["units"]
                      if item["target_anesthesia"] == "0")
    prefix_plan = {
        "unit": first_unit["unit"],
        "target_anesthesia": first_unit["target_anesthesia"],
        "target_animal": first_unit["unit"].split("|", 1)[0],
        **expected_transport_source_pool(
            dataset["tables"], first_unit["target_anesthesia"],
            first_unit["unit"].split("|", 1)[0]),
    }
    prefix_key = (str(prefix_plan["source_anesthesia"]),
                  tuple(str(x) for x in prefix_plan["source_animals"]))
    prefix_check = _synthetic_prefix_boundary_check(
        dataset, prefix_plan, policy_by_pool[prefix_key]["_internal"],
        runtimes[prefix_key], target_replay["predictions_by_unit"][first_unit["unit"]])
    producer_process = bundle["process_receipt"]
    if (producer_process.get("status") != "passed"
            or producer_process.get("exit_code") != 0
            or producer_process.get("start_utc") != "2026-11-06T06:25:01Z"
            or producer_process.get("end_utc") != "2026-11-06T06:27:59Z"
            or float(producer_process.get("wall_seconds", -1)) != 177.89932703971863):
        raise ValueError("verified producer process receipt differs from Main's observed run")
    producer_captures: dict[str, Any] = {}
    for stream_name in ("stdout", "stderr"):
        capture_path = _resolve_repo_file(
            producer_process[f"{stream_name}_path"],
            label=f"producer {stream_name} capture")
        capture_sha = sha256_file(capture_path)
        if capture_sha != producer_process.get(f"{stream_name}_sha256"):
            raise ValueError(f"producer {stream_name} capture differs from process receipt")
        producer_captures[stream_name] = {
            "path": str(capture_path.relative_to(ROOT)),
            "sha256": capture_sha,
            "bytes": capture_path.stat().st_size,
        }
    producer_process_path = _resolve_repo_file(
        bundle["main_postrun_release"]["process_receipt_path"],
        label="released producer process receipt")
    elapsed = time.perf_counter() - started
    report = {
        "schema": "toyoshima_shape_generalization_transport_gate3_real_reference_v1",
        "status": "actual_data_independent_numeric_replay_complete",
        "scientific_status": "NOT_ASSESSED",
        "scientific_pass": False,
        "real_payload_loaded": True,
        "real_feature_prediction_or_score_computed": True,
        "producer_fit_score_selector_modules_imported": False,
        "independence_boundary": (
            "Reuses only pinned Gate4 Gaussian/K2-density and frozen legacy data/G/P "
            "primitives. The B producer fit/score/selector implementation is not imported. "
            "All 2,669 actual-use P cache payloads are whole-SHA checked; the 14,552-key "
            "nested universe is a planning closure, not a claim that every key was loaded. "
            "New full/outer P folds, all X0 eta scores, source OOF stacks, target "
            "features/means/raw NLL2 and weights are independently reconstructed from "
            "processed source bytes. Saved model parameters are parsed/validated; no EM refit."),
        "execution": {
            "started_utc": started_utc, "wall_seconds": elapsed,
            "python_executable": sys.executable,
            "argv": list(argv if argv is not None else sys.argv),
            "process_exit": 0,
            "producer_run": {
                "process_receipt_path": str(producer_process_path.relative_to(ROOT)),
                "process_receipt_sha256": bundle["process_receipt_sha256"],
                "argv": producer_process["argv"],
                "start_utc": producer_process["start_utc"],
                "end_utc": producer_process["end_utc"],
                "wall_seconds": producer_process["wall_seconds"],
                "python_exit_code": producer_process["exit_code"],
                "stdout": producer_captures["stdout"],
                "stderr": producer_captures["stderr"],
            },
        },
        "bindings": {
            "reference_file_sha256_at_run": sha256_file(Path(__file__)),
            "main_postrun_release_sha256": bundle["main_postrun_release_sha256"],
            "explicit_real_release_receipt_path": str(
                bundle["real_release_receipt_path"].relative_to(ROOT)),
            "real_release_receipt_sha256": bundle["real_release_receipt_sha256"],
            "process_receipt_sha256": bundle["process_receipt_sha256"],
            "transport_protocol_sha256": TRANSPORT_PROTOCOL_SHA256,
            "freeze_manifest_sha256": FREEZE_MANIFEST_SHA256,
            "main_disposition_sha256": MAIN_DISPOSITION_SHA256,
            "matched_eta_gate2_execution_receipt_sha256": A_EXECUTION_RECEIPT_SHA256,
            "source_plan_sha256": SOURCE_PLAN_SHA256,
            "processed_input_identity": INPUT_IDENTITY,
            "producer_code_sha256": bundle["main_postrun_release"]["producer_code_sha256"],
            "bundle_manifest_sha256": bundle["manifest_sha256"],
            "artifact_sha256": bundle["file_sha256"],
            "source_file_sha256_receipt": bundle["source_load_receipt"],
            "pure_cache_root": str(bundle["pure_cache_root"].relative_to(ROOT)),
        },
        "coverage": {
            "target_row_count": target_replay["row_count"],
            "target_unit_count": target_replay["unit_count"],
            "target_source_pool_count": target_replay["source_pool_count"],
            "target_row_count_by_anesthesia": dict(sorted(by_target_an.items())),
            "target_original_weight_mass_by_anesthesia":
                target_replay["target_AN_weight_masses"],
            "source_policy_counts_by_kind": dict(sorted(policy_kinds.items())),
            "reused_source_policy_summary_arithmetic_only": {
                "policy_count": sum(kind == "inner" for kind in
                                    (str(p["pool_kind"]) for p in source_policy_records)),
                "numerical_fold_replay": False,
                "checks": {
                    key: value for key, value in summary_results.items()
                    if value.get("status")
                    == "summary_arithmetic_checked_not_numerically_replayed"
                },
            },
            "new_full_outer_P_selector_numeric_replay": p_selection_replay,
            "source_OOF_replay": stack_report,
            "X0_eta_CV_numeric_replay": shape_cv,
            "reduced_shape_model_lineage": a_reuse,
            "actual_pure_cache_use": {
                "directed_access_records": 5304,
                "unique_jobs_loaded_or_fitted": 2669,
                "cache_reuses_this_process": 4388,
                "new_cache_jobs": 458,
                "prior_cache_jobs": 2211,
                "all_loaded_or_fitted_files_whole_sha_verified": True,
                "logical_planning_closure_unique_jobs": coverage["counts"][
                    "unique_pure_P_fit_jobs"],
                "logical_closure_is_not_a_claim_of_all_jobs_loaded": True,
            },
            "target_prediction_scoring": {
                key: value for key, value in target_replay.items()
                if key not in {"predictions_by_unit", "final_models_by_pool"}
            },
            "prefix_future_suffix_missing_label_smoke": prefix_check,
            "pure_P_cache_preflight": bundle["pure_cache_inventory"],
            "pure_P_cache_payloads_loaded_and_revalidated": len(pure_cache),
            "combinatorial_nested_plan": coverage["counts"],
        },
        "scientific_limits": [
            "This is an independent technical replay, not a scientific acceptance rule or PASS.",
            "The processed cohort was already exposed and its upstream temporal support is unknown; "
            "this is not online/causal/dynamical-law evidence or fresh replication.",
            "Source-only means fit/selection dependency boundaries; reading a legacy cache "
            "container that stores unused other-AN records does not itself leak source data.",
            "Matched-eta comparison changes the P mean; it is only a descriptive local "
            "comparison, and no unique causal attribution to eta is made.",
        ],
    }
    return report


def groups_for_dataset(dataset: Mapping[str, Any]) -> dict[str, list[str]]:
    groups = a.gate4.old_data.animal_an_groups(dataset["tables"])
    return {str(anesthesia): [str(animal) for animal in animals]
            for anesthesia, animals in groups.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true",
                        help="run only data-free transport math/boundary handchecks")
    parser.add_argument("--synthetic-bundle", type=Path,
                        help="independently replay a hash-verified numbered synthetic bundle")
    parser.add_argument("--real-bundle", type=Path,
                        help="real bundle path; accepted only with Main's postrun release receipt")
    parser.add_argument("--main-postrun-receipt", type=Path,
                        help="explicit Main Gate3 postrun release receipt; mandatory for real mode")
    parser.add_argument("--report", type=Path,
                        help="write the audit report to a new file under review/")
    args = parser.parse_args(argv)
    if args.self_check:
        if (args.synthetic_bundle or args.real_bundle or args.main_postrun_receipt or args.report):
            parser.error("--self-check cannot be combined with bundle/report options")
        enforce_runtime_boundary()
        print(json.dumps(synthetic_selfcheck(), sort_keys=True, ensure_ascii=False,
                         allow_nan=False))
        return 0
    if args.synthetic_bundle is not None:
        if args.real_bundle is not None or args.main_postrun_receipt is not None:
            parser.error("synthetic audit cannot be combined with real-mode release options")
        if args.report is None:
            parser.error("synthetic audit requires --report under review/")
        mode = "synthetic"
    elif args.real_bundle is not None:
        if args.main_postrun_receipt is None or args.report is None:
            parser.error("real audit requires --main-postrun-receipt and --report")
        mode = "real"
    else:
        parser.error("choose --self-check, --synthetic-bundle, or released --real-bundle")
    phase_state: dict[str, Any] = {}
    try:
        if mode == "synthetic":
            report = audit_synthetic_transport_bundle(args.synthetic_bundle, argv=argv)
        else:
            report = audit_real_transport_bundle(
                args.real_bundle, args.main_postrun_receipt,
                argv=argv, phase_state=phase_state)
        exit_code = 0
    except Exception as error:
        if mode == "synthetic":
            report = {
                "schema": "toyoshima_shape_generalization_transport_gate3_synthetic_reference_v1",
                "status": "synthetic_independent_numeric_replay_failed",
                "scientific_status": "NOT_ASSESSED",
                "real_payload_loaded": False,
                "argv": list(argv if argv is not None else sys.argv),
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        else:
            report = {
                "schema": "toyoshima_shape_generalization_transport_gate3_real_reference_v1",
                "status": "actual_data_independent_numeric_replay_failed",
                "scientific_status": "NOT_ASSESSED",
                "scientific_pass": False,
                "main_postrun_receipt_verified":
                    bool(phase_state.get("main_postrun_receipt_verified", False)),
                "real_payload_loaded":
                    bool(phase_state.get("processed_payload_loaded", False)),
                "real_feature_prediction_or_score_computed":
                    bool(phase_state.get("real_feature_prediction_or_score_computed", False)),
                "target_prediction_and_score_computed":
                    bool(phase_state.get("target_prediction_and_score_computed", False)),
                "execution": {
                    "started_utc": datetime.now(timezone.utc).isoformat(
                        timespec="seconds").replace("+00:00", "Z"),
                    "python_executable": sys.executable,
                    "argv": list(argv if argv is not None else sys.argv),
                    "process_exit": 2,
                },
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        exit_code = 2
    encoded = json.dumps(report, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, indent=2) + "\n"
    report_path = args.report.resolve()
    review_root = (ROOT / "experiments/toyoshima_shape_generalization_round/review").resolve()
    try:
        report_path.relative_to(review_root)
    except ValueError:
        parser.error("--report must be written under this card's review/ directory")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(encoded, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

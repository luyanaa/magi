"""Metadata-only preflight for the toyoshima mode-transition design.

``inventory`` (Stage A) reads the frozen metadata source plan, the
observable-state contract, the record manifest, and each cohort record's
literal channel-label text.  For a signal array it opens the ``.npy`` header
bytes and the file size only: the array payload is never read, ``numpy.load``
is never called, and no moments, features, response statistics, covariance,
fits, CV, lambda selection, predictions, or scores are computed.

``validate`` (Stage B) checks the frozen protocol's SHA-256 pins, all 20
literal-label/header/size records, the canonical geometry and 20-record ledger,
the fixed 19-record / 1,176-target / 17-animal / 19-unit support, same-AN outer
source groups, nested training-G cross-fit rosters, and fixed target-row
weights.  It is a technical metadata check only, not a scientific acceptance,
and it never reads or hashes signal payload bodies.

Both subcommands write create-only JSON next to this file (``inventory.json``
and ``metadata_preflight.json``) and record the command, UTC timing, input
hashes, checks, and failures.

Exit codes: 0 = every metadata check passed, 1 = at least one check failed,
2 = output already exists or bad arguments.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

SOURCE_PLAN = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
CONTRACT = ROOT / "experiments/toyoshima_observable_state/data_contract/contract.json"
MANIFEST = ROOT / "../data_ladder/c_elegans_salt/manifest.csv"
PROTOCOL = HERE / "protocol.json"
INVENTORY = HERE / "inventory.json"

COHORT_RECORD_IDS = (
    "1", "2", "4", "5", "6", "7", "9", "10", "11", "12", "13",
    "14", "15", "17", "18", "19", "20", "22", "23", "24",
)
EXPECTED_RECORDS = 20
EXPECTED_ANIMALS = 17
EXPECTED_ANIMAL_AN_UNITS = 19
LITERAL_PRIMARY = ("ASEL", "ASER", "BAGL", "BAGR")
PANEL_LABELS = ("RIMR", "RMED")
WARMUP_WINDOWS = 6
PIN_KEYS = (
    "source_plan_expected_and_actual_sha256",
    "signal_contract_actual_sha256_from_inventory_inputs",
    "record_manifest_actual_sha256_from_inventory_inputs",
    "metadata_inventory_actual_sha256",
)
NOMINAL_ROUNDING_TOLERANCE = 5e-4  # manifest nominal fields are rounded to <= 6 dp

_ITEMSIZE = {
    "f4": 4, "f8": 8,
    "i1": 1, "i2": 2, "i4": 4, "i8": 8,
    "u1": 1, "u2": 2, "u4": 4, "u8": 8,
    "b1": 1,
}
_DTYPE_NAME = {"f4": "float32", "f8": "float64"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_labels(path: Path) -> list[str]:
    """Return the stored literal labels in row order, one non-empty line each."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_npy_header(path: Path) -> dict[str, Any]:
    """Parse a ``.npy`` header without touching the array payload."""
    with path.open("rb") as handle:
        magic = handle.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: not a .npy file")
        version = handle.read(2)
        if len(version) != 2:
            raise ValueError(f"{path}: truncated .npy version")
        major = version[0]
        if major not in (1, 2, 3):
            raise ValueError(f"{path}: unsupported .npy format version {major}")
        length_format = "<H" if major == 1 else "<I"
        length_bytes = handle.read(struct.calcsize(length_format))
        if len(length_bytes) != struct.calcsize(length_format):
            raise ValueError(f"{path}: truncated .npy header length")
        header_length = struct.unpack(length_format, length_bytes)[0]
        header_bytes = handle.read(header_length)
        if len(header_bytes) != header_length:
            raise ValueError(f"{path}: truncated .npy header")
    header = ast.literal_eval(header_bytes.decode("latin1"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: .npy header is not a dict")
    descr = str(header["descr"])
    code = descr.lstrip("<>=|")
    if code not in _ITEMSIZE:
        raise ValueError(f"{path}: unsupported descr {descr!r}")
    shape = [int(dim) for dim in header["shape"]]
    return {
        "descr": descr,
        "dtype": _DTYPE_NAME.get(code, code),
        "fortran_order": bool(header["fortran_order"]),
        "shape": shape,
        "itemsize": _ITEMSIZE[code],
        "data_offset": 6 + 2 + struct.calcsize(length_format) + header_length,
        "file_bytes": path.stat().st_size,
    }


def record_common_panel(
    label_sets: Mapping[str, set[str]], record_ids: Sequence[str]
) -> list[str]:
    """Labels present in every one of ``record_ids`` (all-record intersection)."""
    if not record_ids:
        return []
    common = set(label_sets[record_ids[0]])
    for record_id in record_ids[1:]:
        common &= label_sets[record_id]
    return sorted(common)


def any_record_common_panel(
    label_sets: Mapping[str, set[str]], group_records: Mapping[str, Sequence[str]]
) -> list[str]:
    """Labels visible in at least one record of every group.

    Groups are physical animals or animal-AN units; a group's visible set is the
    union over its records, so the result can keep every group while individual
    records or conditions still lack a label.
    """
    if not group_records:
        return []
    visible = [set().union(*(label_sets[record_id] for record_id in records))
               for records in group_records.values()]
    return sorted(set.intersection(*visible))


def label_coverage(
    label: str,
    label_sets: Mapping[str, set[str]],
    record_ids: Sequence[str],
    group_records: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    present_records = [record_id for record_id in record_ids if label in label_sets[record_id]]
    present_groups = [
        group for group, records in group_records.items()
        if any(label in label_sets[record_id] for record_id in records)
    ]
    return {
        "record_count": len(present_records),
        "missing_records": [r for r in record_ids if r not in present_records],
        "group_count": len(present_groups),
        "missing_groups": [g for g in group_records if g not in present_groups],
    }


def _group_records(
    record_ids: Sequence[str], keys: Mapping[str, str]
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for record_id in record_ids:
        grouped.setdefault(keys[record_id], []).append(record_id)
    return grouped


def _ordered_unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def joint_support(
    labels_by_record: Mapping[str, set[str]],
    record_ids: Sequence[str],
    panel: Sequence[str] = PANEL_LABELS,
) -> dict[str, dict[str, Any]]:
    """Per-record joint support for a fixed ordered panel.

    A record supports the panel only when every panel label is an actual label
    of that record.  Marginal visibility of two labels in different records of
    the same animal is not joint support and must never be padded or
    concatenated into a panel vector.
    """
    rows: dict[str, dict[str, Any]] = {}
    for record_id in record_ids:
        present = [label for label in panel if label in labels_by_record[record_id]]
        missing = [label for label in panel if label not in labels_by_record[record_id]]
        rows[record_id] = {
            "supported": not missing,
            "present_labels": present,
            "missing_labels": missing,
        }
    return rows


def joint_supported_records(
    labels_by_record: Mapping[str, set[str]],
    record_ids: Sequence[str],
    panel: Sequence[str] = PANEL_LABELS,
) -> list[str]:
    """Records whose own label set contains every panel label."""
    return [record_id for record_id in record_ids
            if all(label in labels_by_record[record_id] for label in panel)]


def canonical_geometry(
    first_frame: float,
    half_period_frames: float,
    frames: int,
    N: int,
) -> dict[str, Any]:
    """Canonical per-record window table in exact half-open frame units.

    Boundaries use the fixed operation order
    ``floor(first_frame + ((24 + j) * half_period_frames) / 3.0)`` for
    ``j = 0..L``; no anchor accumulation and no rounded fps is used.  ``N`` is
    checked independently as ``floor((frames - first_frame) / (2P))``.

    ``L = 6 * (N - 4)`` windows run from cycle 4 onward; window ``j`` is the
    half-open interval ``[boundary(j), boundary(j + 1))``.  Prediction
    ``current=j`` runs ``j = 5..L-2`` with ``prefix_count=j+1`` windows
    ``0..j`` and future target window ``q=j+1``, giving ``T = L-6`` targets.
    Windows ``0..5`` are never future targets; the first current is index 5
    (prefix of 6 windows), and every current index satisfies ``j >= 5``.
    """
    first = float(first_frame)
    half_period = float(half_period_frames)
    if half_period <= 0:
        raise ValueError("half_period_frames must be positive")
    independent_N = math.floor((frames - first) / (2.0 * half_period))
    if independent_N != int(N):
        raise ValueError(
            f"source-plan N={N} disagrees with floor((frames-first)/(2P))={independent_N}"
        )
    L = 6 * (int(N) - 4)
    if L < 0:
        raise ValueError(f"N={N} gives no canonical windows from cycle 4")
    boundaries = [
        math.floor(first + ((24 + j) * half_period) / 3.0)
        for j in range(L + 1)
    ]
    windows = [
        {"index": j, "start": boundaries[j], "stop": boundaries[j + 1]}
        for j in range(L)
    ]
    predictions = [
        {"current": j, "prefix_count": j + 1, "target": j + 1}
        for j in range(WARMUP_WINDOWS - 1, L - 1)
    ]
    return {
        "N": int(N),
        "L": L,
        "T": len(predictions),
        "warmup_windows": WARMUP_WINDOWS,
        "boundary_formula": "floor(first_frame + ((24 + j) * half_period_frames) / 3.0), j=0..L",
        "boundaries": boundaries,
        "windows": windows,
        "predictions": predictions,
        "first_prediction_current": predictions[0]["current"] if predictions else None,
        "last_prediction_current": predictions[-1]["current"] if predictions else None,
        "half_open": True,
    }


def build_geometry_table(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """One canonical frame table per record.

    Folds must reference ``(record_id, window/prediction index)`` against this
    table instead of copying frame lists into each fold.
    """
    table: dict[str, dict[str, Any]] = {}
    for record in records:
        record_id = str(record["sample_id"])
        if record_id in table:
            raise ValueError(f"duplicate record_id {record_id} in geometry table")
        table[record_id] = canonical_geometry(
            record["first_frame"], record["half_period_frames"],
            record["frames"], record["N"],
        )
    return table


def source_transition_weights(
    records: Sequence[str],
    animal_of_record: Mapping[str, str],
    transition_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Animal-equal source weights split animal -> record -> transition."""
    records = list(records)
    animals = _ordered_unique(animal_of_record[record_id] for record_id in records)
    if not records:
        return {
            "animals": [], "records": [], "animal_weight": {}, "record_weight": {},
            "transition_weight": {}, "transition_count": 0,
            "sum_animal_weight": 0.0, "sum_record_weight": 0.0,
            "sum_transition_weight": 0.0,
            "formula": "animal 1/n_animals -> record /n_records(animal) -> transition /n_transitions(record)",
        }
    animal_weight = 1.0 / len(animals)
    records_by_animal = {
        animal: [record_id for record_id in records if animal_of_record[record_id] == animal]
        for animal in animals
    }
    record_weight: dict[str, float] = {}
    transition_weight: dict[str, float] = {}
    for animal, animal_records in records_by_animal.items():
        for record_id in animal_records:
            count = int(transition_counts[record_id])
            if count <= 0:
                raise ValueError(f"record {record_id} has no source transitions")
            record_weight[record_id] = animal_weight / len(animal_records)
            transition_weight[record_id] = record_weight[record_id] / count
    return {
        "animals": animals,
        "records": records,
        "animal_weight": {animal: animal_weight for animal in animals},
        "record_weight": record_weight,
        "transition_weight": transition_weight,
        "transition_count": sum(int(transition_counts[r]) for r in records),
        "sum_animal_weight": math.fsum(animal_weight for _ in animals),
        "sum_record_weight": math.fsum(record_weight.values()),
        "sum_transition_weight": math.fsum(
            transition_weight[r] * int(transition_counts[r]) for r in records
        ),
        "formula": "animal 1/n_animals -> record /n_records(animal) -> transition /n_transitions(record)",
    }


def target_aggregation_weights(
    target_records: Sequence[str],
    animal_of_record: Mapping[str, str],
    unit_of_record: Mapping[str, str],
    transition_counts: Mapping[str, int],
    *,
    expected_animals: Sequence[str],
    expected_units: Sequence[str],
    expected_records: Sequence[str],
    expected_transition_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Target record -> AN unit -> physical animal weights.

    Safe contract: the caller must supply the full expected primary roster
    (animals, AN units, records) and the frozen per-record target transition
    counts.  If anything is missing, unexpected, or has a different ``T_r``,
    ``complete`` is False and every primary weight map is ``None``; no
    subset-normalised weights are returned.  A missing AN unit of an animal
    that is otherwise present therefore cannot silently double the remaining
    unit's weight.

    When complete, animals share weight equally, records within an AN unit
    share equally, and ``target_row_weight[record] = record_weight / T_r`` so
    each target transition row is directly usable.  These are metadata
    weights, not scientific scores.
    """
    records = list(target_records)
    animals = _ordered_unique(animal_of_record[record_id] for record_id in records)
    units = _ordered_unique(unit_of_record[record_id] for record_id in records)
    expected_record_set = set(expected_records)

    missing_animals = [animal for animal in expected_animals if animal not in animals]
    missing_units = [unit for unit in expected_units if unit not in units]
    missing_records = [record_id for record_id in expected_records if record_id not in records]
    unexpected_records = [record_id for record_id in records if record_id not in expected_record_set]
    transition_count_mismatches: dict[str, dict[str, int | None]] = {}
    nonpositive_transition_records: list[str] = []
    for record_id in records:
        actual = int(transition_counts[record_id])
        expected = expected_transition_counts.get(record_id)
        if actual <= 0:
            nonpositive_transition_records.append(record_id)
        if expected is None or actual != int(expected):
            transition_count_mismatches[record_id] = {
                "actual": actual,
                "expected": None if expected is None else int(expected),
            }
    complete = (
        not missing_animals
        and not missing_units
        and not missing_records
        and not unexpected_records
        and not transition_count_mismatches
        and not nonpositive_transition_records
    )

    animal_weight: dict[str, float] | None = None
    unit_weight: dict[str, float] | None = None
    record_weight: dict[str, float] | None = None
    target_row_weight: dict[str, float] | None = None
    sums: dict[str, float | None] = {
        "sum_animal_weight": None,
        "sum_unit_weight": None,
        "sum_record_weight": None,
        "sum_target_row_weight": None,
    }
    if complete:
        unit_animal: dict[str, str] = {}
        for unit in units:
            unit_records = [r for r in records if unit_of_record[r] == unit]
            unit_animal[unit] = animal_of_record[unit_records[0]]
        weight_per_animal = 1.0 / len(animals)
        animal_weight = {animal: weight_per_animal for animal in animals}
        unit_weight = {}
        record_weight = {}
        for animal in animals:
            animal_units = [unit for unit in units if unit_animal[unit] == animal]
            for unit in animal_units:
                unit_weight[unit] = weight_per_animal / len(animal_units)
                unit_records = [r for r in records if unit_of_record[r] == unit]
                for record_id in unit_records:
                    record_weight[record_id] = unit_weight[unit] / len(unit_records)
        target_row_weight = {
            record_id: record_weight[record_id] / int(transition_counts[record_id])
            for record_id in records
        }
        sums = {
            "sum_animal_weight": math.fsum(animal_weight.values()),
            "sum_unit_weight": math.fsum(unit_weight.values()),
            "sum_record_weight": math.fsum(record_weight.values()),
            "sum_target_row_weight": math.fsum(
                target_row_weight[r] * int(transition_counts[r]) for r in records
            ),
        }
    return {
        "animals": animals,
        "units": units,
        "records": records,
        "animal_weight": animal_weight,
        "unit_weight": unit_weight,
        "record_weight": record_weight,
        "target_row_weight": target_row_weight,
        "target_transition_count": sum(int(transition_counts[r]) for r in records),
        "expected_animals": list(expected_animals),
        "missing_expected_animals": missing_animals,
        "expected_units": list(expected_units),
        "missing_expected_units": missing_units,
        "expected_records": list(expected_records),
        "missing_expected_records": missing_records,
        "unexpected_records": unexpected_records,
        "transition_count_mismatches": transition_count_mismatches,
        "nonpositive_transition_records": nonpositive_transition_records,
        **sums,
        "complete": complete,
        "formula": "animal 1/n_animals -> AN unit /n_units(animal) -> record /n_records(unit) -> row /T_r",
    }


def build_target_rosters(
    scorable_records: Sequence[str],
    animal_of_record: Mapping[str, str],
    unit_of_record: Mapping[str, str],
    anesthesia_of_record: Mapping[str, str],
    transition_counts: Mapping[str, int],
) -> dict[str, Any]:
    """AN-separated target rosters without feature values.

    For a target AN ``c`` the outer source is the same-AN ``c`` full-panel
    records whose physical animal is not the target animal; the target animal
    is excluded entirely, across every record and every AN.

    Four explicit cross-fit structures are emitted:

    - ``target_g_source_records`` = outer same-AN source ``S``;
    - ``outer_training_g_crossfit[a]`` = ``S - a`` with the training animal's
      records (whose prefixes are predicted) recorded explicitly;
    - ``validation_g_source_records`` = inner train ``S - v`` for held animal
      ``v``;
    - ``inner_training_g_crossfit[a]`` = ``S - v - a``.

    Every cross-fit entry records the training animal's records and the
    nuisance-G donor records/animals, so ``a``, ``v``, and the target animal
    are all verifiably excluded; a holdout list alone is not enough.
    """
    scorable = list(scorable_records)
    units = _ordered_unique(unit_of_record[record_id] for record_id in scorable)
    rosters: dict[str, Any] = {}
    for unit in units:
        target_records = [r for r in scorable if unit_of_record[r] == unit]
        target_animal = animal_of_record[target_records[0]]
        target_an = anesthesia_of_record[target_records[0]]
        if any(anesthesia_of_record[r] != target_an for r in target_records):
            raise ValueError(f"target unit {unit} mixes AN conditions")
        same_an_records = [
            r for r in scorable if anesthesia_of_record[r] == target_an
        ]
        source_records = [
            r for r in same_an_records if animal_of_record[r] != target_animal
        ]
        source_animals = _ordered_unique(animal_of_record[r] for r in source_records)
        source_weights = source_transition_weights(
            source_records, animal_of_record, transition_counts
        )
        outer_training_g_crossfit = []
        for training_animal in source_animals:
            training_records = [
                r for r in source_records if animal_of_record[r] == training_animal
            ]
            donor_g_animals = [
                animal for animal in source_animals if animal != training_animal
            ]
            donor_g_records = [
                r for r in source_records if animal_of_record[r] != training_animal
            ]
            outer_training_g_crossfit.append({
                "training_animal": training_animal,
                "training_records": training_records,
                "training_transition_count": sum(int(transition_counts[r]) for r in training_records),
                "donor_g_source_animals": donor_g_animals,
                "donor_g_source_records": donor_g_records,
                "donor_g_transition_count": sum(int(transition_counts[r]) for r in donor_g_records),
                "training_animal_in_donor_source": training_animal in donor_g_animals,
                "target_animal_in_donor_source": target_animal in donor_g_animals,
            })
        inner_folds = []
        for validation_animal in source_animals:
            validation_records = [
                r for r in source_records if animal_of_record[r] == validation_animal
            ]
            validation_g_animals = [
                animal for animal in source_animals if animal != validation_animal
            ]
            validation_g_records = [
                r for r in source_records
                if animal_of_record[r] != validation_animal
            ]
            inner_training_g_crossfit = []
            for training_animal in validation_g_animals:
                training_records = [
                    r for r in validation_g_records
                    if animal_of_record[r] == training_animal
                ]
                donor_g_animals = [
                    animal for animal in validation_g_animals
                    if animal != training_animal
                ]
                donor_g_records = [
                    r for r in validation_g_records
                    if animal_of_record[r] != training_animal
                ]
                inner_training_g_crossfit.append({
                    "training_animal": training_animal,
                    "training_records": training_records,
                    "training_transition_count": sum(int(transition_counts[r]) for r in training_records),
                    "donor_g_source_animals": donor_g_animals,
                    "donor_g_source_records": donor_g_records,
                    "donor_g_transition_count": sum(int(transition_counts[r]) for r in donor_g_records),
                    "training_animal_in_donor_source": training_animal in donor_g_animals,
                    "validation_animal_in_donor_source": validation_animal in donor_g_animals,
                    "target_animal_in_donor_source": target_animal in donor_g_animals,
                })
            inner_folds.append({
                "validation_animal": validation_animal,
                "validation_records": validation_records,
                "validation_transition_count": sum(int(transition_counts[r]) for r in validation_records),
                "validation_g_source_animals": validation_g_animals,
                "validation_g_source_records": validation_g_records,
                "validation_g_transition_count": sum(
                    int(transition_counts[r]) for r in validation_g_records
                ),
                "validation_overlap_validation_g": len(
                    set(validation_records) & set(validation_g_records)
                ),
                "target_animal_in_validation_g_source": (
                    target_animal in validation_g_animals
                ),
                "crossfit_count": len(inner_training_g_crossfit),
                "inner_training_g_crossfit": inner_training_g_crossfit,
            })
        rosters[unit] = {
            "target_animal": target_animal,
            "target_anesthesia": target_an,
            "target_records": target_records,
            "target_transition_count": sum(int(transition_counts[r]) for r in target_records),
            "same_an_eligible_record_count": len(same_an_records),
            "same_an_eligible_animal_count": len(
                _ordered_unique(animal_of_record[r] for r in same_an_records)
            ),
            "target_g_source_records": source_records,
            "target_g_source_animals": source_animals,
            "target_g_transition_count": sum(int(transition_counts[r]) for r in source_records),
            "source_weights": source_weights,
            "outer_training_g_crossfit": outer_training_g_crossfit,
            "inner_folds": inner_folds,
        }
    return {
        "unit_count": len(units),
        "units": units,
        "scorable_record_count": len(scorable),
        "rosters": rosters,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _path_text(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def build_inventory(argv: Sequence[str]) -> dict[str, Any]:
    started_utc = _utc_now()
    started = time.perf_counter()

    plan = read_json(SOURCE_PLAN)
    contract = read_json(CONTRACT)
    plan_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        manifest = {str(row["sample_id"]): row for row in csv.DictReader(handle)}

    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def check(name: str, ok: bool, observed: Any, expected: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "observed": observed, "expected": expected})
        if not ok:
            failures.append(name)

    cohort_ids = list(COHORT_RECORD_IDS)
    planned_ids = [str(record_id) for record_id in plan["cohort"]["record_ids"]]

    check("source_plan_schema", plan.get("schema") == "toyoshima_state_sufficiency_metadata_source_plan_v1",
          plan.get("schema"), "toyoshima_state_sufficiency_metadata_source_plan_v1")
    check("source_plan_status", plan.get("status") == "METADATA_ONLY_NO_Y_VALUES_NO_FEATURES",
          plan.get("status"), "METADATA_ONLY_NO_Y_VALUES_NO_FEATURES")
    check("cohort_record_ids", cohort_ids == planned_ids, cohort_ids, planned_ids)
    check("cohort_manifest_rows_present", all(record_id in manifest for record_id in cohort_ids),
          [record_id for record_id in cohort_ids if record_id not in manifest], [])
    check("cohort_plan_rows_present", all(record_id in plan_by_id for record_id in cohort_ids),
          [record_id for record_id in cohort_ids if record_id not in plan_by_id], [])

    dependency_rows: dict[str, Any] = {}
    declared_dependencies = plan["dependencies"]
    for name, path in (("signal_contract", CONTRACT), ("record_manifest", MANIFEST)):
        declared = declared_dependencies[name]["sha256"]
        actual = sha256_file(path)
        dependency_rows[name] = {
            "path": _path_text(path),
            "declared_sha256": declared,
            "actual_sha256": actual,
            "matches": actual == declared,
        }
    check("dependency_sha256", all(row["matches"] for row in dependency_rows.values()),
          {name: row["actual_sha256"] for name, row in dependency_rows.items()},
          {name: row["declared_sha256"] for name, row in dependency_rows.items()})

    records: list[dict[str, Any]] = []
    label_sets: dict[str, set[str]] = {}
    animal_keys: dict[str, str] = {}
    unit_keys: dict[str, str] = {}
    label_sha_mismatches: list[str] = []
    label_count_mismatches: list[str] = []
    non_unique_labels: list[str] = []
    payload_mismatches: list[str] = []
    geometry_mismatches: list[str] = []
    manifest_animal_mismatches: list[str] = []
    manifest_rounding_mismatches: list[str] = []
    frames_mismatches: list[str] = []
    literal_row_mismatches: list[str] = []

    for record_id in cohort_ids:
        plan_record = plan_by_id[record_id]
        man = manifest[record_id]
        labels_path = ROOT / plan_record["labels"]["path"]
        signal_path = ROOT / plan_record["signal"]["path"]
        labels = read_labels(labels_path)
        label_sets[record_id] = set(labels)
        label_sha = sha256_file(labels_path)
        if label_sha != plan_record["labels"]["sha256"]:
            label_sha_mismatches.append(record_id)
        signal = read_npy_header(signal_path)

        animal = str(man["animal"])
        anesthesia = int(man["anesthesia"])
        animal_key = animal
        unit_key = f"{animal}|{anesthesia}"
        animal_keys[record_id] = animal_key
        unit_keys[record_id] = unit_key

        if plan_record["labels"]["line_count"] != len(labels):
            label_count_mismatches.append(record_id)
        if signal["shape"] and signal["shape"][0] != len(labels):
            label_count_mismatches.append(record_id)
        if len(labels) != len(set(labels)):
            non_unique_labels.append(record_id)
        if str(plan_record["animal"]) != animal or int(plan_record["anesthesia"]) != anesthesia:
            manifest_animal_mismatches.append(record_id)
        if str(plan_record["animal_an_unit_id"]) != f"animal={animal}|AN={anesthesia}":
            manifest_animal_mismatches.append(record_id)
        if int(man["frames"]) != plan_record["frames"]:
            frames_mismatches.append(record_id)

        expected_nbytes = signal["shape"][0] * signal["shape"][1] * signal["itemsize"]
        payload_ok = (
            signal["dtype"] == plan_record["signal"]["dtype"]
            and signal["shape"] == list(plan_record["signal"]["shape"])
            and not signal["fortran_order"]
            and expected_nbytes == plan_record["signal"]["array_nbytes"]
            and signal["file_bytes"] == signal["data_offset"] + expected_nbytes
        )
        if not payload_ok:
            payload_mismatches.append(record_id)

        first_frame = float(plan_record["first_frame"])
        half_period = float(plan_record["half_period_frames"])
        frames = int(plan_record["frames"])
        derived_n = math.floor((frames - first_frame) / (2.0 * half_period)) if half_period > 0 else -1
        if derived_n != plan_record["N"]:
            geometry_mismatches.append(record_id)

        manifest_first = float(man["stimulus_first_frame"])
        manifest_half = float(man["stimulus_period_frames"])
        first_delta = first_frame - manifest_first
        half_delta = half_period - manifest_half
        if abs(first_delta) > NOMINAL_ROUNDING_TOLERANCE or abs(half_delta) > NOMINAL_ROUNDING_TOLERANCE:
            manifest_rounding_mismatches.append(record_id)

        literal_rows: dict[str, Any] = {}
        for literal in LITERAL_PRIMARY:
            declared = plan_record["labels"]["literal_primary_rows"][literal]
            actual_line = labels.index(literal) + 1 if literal in label_sets[record_id] else None
            actual_status = "present" if actual_line is not None else "missing_label"
            literal_rows[literal] = {
                "status": actual_status,
                "line_1based": actual_line,
                "declared_status": declared["status"],
                "declared_line_1based": declared["line_1based"],
                "agrees": actual_status == declared["status"] and actual_line == declared["line_1based"],
            }
            if not literal_rows[literal]["agrees"]:
                literal_row_mismatches.append(f"{record_id}:{literal}")

        records.append({
            "sample_id": record_id,
            "animal": animal,
            "anesthesia": anesthesia,
            "animal_an_unit": unit_key,
            "labels": {
                "path": plan_record["labels"]["path"],
                "sha256": label_sha,
                "declared_sha256": plan_record["labels"]["sha256"],
                "line_count": len(labels),
                "declared_line_count": plan_record["labels"]["line_count"],
                "unique": len(labels) == len(set(labels)),
                "ordered": labels,
                "literal_primary_rows": literal_rows,
            },
            "signal": {
                "path": plan_record["signal"]["path"],
                "declared_payload_sha256": plan_record["signal"]["sha256"],
                "payload_sha256_recomputed": False,
                "header": {
                    "dtype": signal["dtype"],
                    "descr": signal["descr"],
                    "shape": signal["shape"],
                    "fortran_order": signal["fortran_order"],
                    "data_offset": signal["data_offset"],
                    "itemsize": signal["itemsize"],
                },
                "file_bytes": signal["file_bytes"],
                "declared_array_nbytes": plan_record["signal"]["array_nbytes"],
                "header_only": True,
            },
            "geometry_source_plan_exact": {
                "frames": frames,
                "N": plan_record["N"],
                "first_frame": first_frame,
                "half_period_frames": half_period,
                "full_cycle_frames": 2.0 * half_period,
                "cycle_count_formula": plan["geometry"]["cycle_count_formula"],
            },
            "manifest_nominal": {
                "fps": float(man["fps"]),
                "rate_hz": float(man["rate_hz"]),
                "stimulus_first_frame": manifest_first,
                "stimulus_period_frames": manifest_half,
                "stimulus_period_frames_semantics": "half-switch; full nominal cycle = 2*stimulus_period_frames",
                "full_cycle_frames": 2.0 * manifest_half,
                "frames": int(man["frames"]),
            },
            "manifest_vs_source_plan": {
                "first_frame_delta": first_delta,
                "half_period_delta": half_delta,
                "within_nominal_rounding_tolerance": (
                    abs(first_delta) <= NOMINAL_ROUNDING_TOLERANCE
                    and abs(half_delta) <= NOMINAL_ROUNDING_TOLERANCE
                ),
            },
        })

    animal_records = _group_records(cohort_ids, animal_keys)
    unit_records = _group_records(cohort_ids, unit_keys)
    computed_animals = len(animal_records)
    computed_units = len(unit_records)

    universe = sorted(set().union(*label_sets.values()))
    coverage: dict[str, Any] = {}
    for label in universe:
        record_cov = label_coverage(label, label_sets, cohort_ids, animal_records)
        unit_cov = label_coverage(label, label_sets, cohort_ids, unit_records)
        coverage[label] = {
            "records": {"count": record_cov["record_count"], "missing": record_cov["missing_records"]},
            "animals": {"count": record_cov["group_count"], "missing": record_cov["missing_groups"]},
            "animal_an_units": {"count": unit_cov["group_count"], "missing": unit_cov["missing_groups"]},
        }

    record_common = record_common_panel(label_sets, cohort_ids)
    animal_common = any_record_common_panel(label_sets, animal_records)
    unit_common = any_record_common_panel(label_sets, unit_records)
    joint_records = [
        record_id for record_id in cohort_ids
        if all(literal in label_sets[record_id] for literal in LITERAL_PRIMARY)
    ]
    joint_record_set = set(joint_records)
    joint_animals = [animal for animal, records in animal_records.items()
                     if any(record_id in joint_record_set for record_id in records)]
    joint_units = [unit for unit, records in unit_records.items()
                   if any(record_id in joint_record_set for record_id in records)]

    def panel_entry(labels: Iterable[str], semantics: str, groups: Mapping[str, Sequence[str]],
                    group_name: str) -> dict[str, Any]:
        labels = list(labels)
        return {
            "semantics": semantics,
            "grouping": group_name,
            "labels": labels,
            "count": len(labels),
            "coverage": {label: coverage[label] for label in labels},
        }

    panels = {
        "record_common_all_records": panel_entry(
            record_common,
            "labels present in every one of the 20 records",
            {"records": cohort_ids}, "records",
        ),
        "animal_any_record_common": panel_entry(
            animal_common,
            "labels visible in at least one record of every physical animal; individual records/AN conditions may still lack a label",
            animal_records, "physical animals",
        ),
        "animal_an_any_record_common": panel_entry(
            unit_common,
            "labels visible in at least one record of every animal-AN unit; individual records may still lack a label",
            unit_records, "animal-AN units",
        ),
        "literal_primary_panel": {
            "declared_order": list(plan["cohort"]["literal_primary_order"]),
            "joint_complete": {
                "labels": list(LITERAL_PRIMARY),
                "semantics": "records carrying every literal primary label",
                "record_count": len(joint_records),
                "records": joint_records,
                "animal_count": len(joint_animals),
                "animals": joint_animals,
                "animal_an_unit_count": len(joint_units),
                "animal_an_units": joint_units,
            },
            "records": {
                literal: {
                    "record_count": coverage[literal]["records"]["count"],
                    "missing_records": coverage[literal]["records"]["missing"],
                    "animal_count": coverage[literal]["animals"]["count"],
                    "missing_animals": coverage[literal]["animals"]["missing"],
                    "animal_an_unit_count": coverage[literal]["animal_an_units"]["count"],
                    "missing_animal_an_units": coverage[literal]["animal_an_units"]["missing"],
                    "record_common": literal in record_common,
                    "animal_any_record_common": literal in animal_common,
                    "animal_an_any_record_common": literal in unit_common,
                }
                for literal in LITERAL_PRIMARY
            },
            "record_counts_match_source_plan": {
                literal: coverage[literal]["records"]["count"]
                == plan["cohort"]["record_label_counts"][literal]
                for literal in LITERAL_PRIMARY
            },
        },
        "coverage_table": {
            "universe_size": len(universe),
            "labels": coverage,
        },
    }

    check("cohort_counts", computed_animals == EXPECTED_ANIMALS
          and computed_units == EXPECTED_ANIMAL_AN_UNITS
          and len(cohort_ids) == EXPECTED_RECORDS,
          {"records": len(cohort_ids), "animals": computed_animals, "animal_an_units": computed_units},
          {"records": EXPECTED_RECORDS, "animals": EXPECTED_ANIMALS, "animal_an_units": EXPECTED_ANIMAL_AN_UNITS})
    check("plan_cohort_counts",
          int(plan["cohort"]["record_count"]) == len(cohort_ids)
          and int(plan["cohort"]["distinct_animals"]) == computed_animals
          and int(plan["cohort"]["animal_an_units"]) == computed_units,
          {"record_count": plan["cohort"]["record_count"],
           "distinct_animals": plan["cohort"]["distinct_animals"],
           "animal_an_units": plan["cohort"]["animal_an_units"]},
          {"record_count": len(cohort_ids), "distinct_animals": computed_animals,
           "animal_an_units": computed_units})
    check("record_identity_matches_source_plan", not manifest_animal_mismatches,
          manifest_animal_mismatches, [])
    check("manifest_frames_match_source_plan", not frames_mismatches, frames_mismatches, [])
    check("label_sha256_matches_source_plan", not label_sha_mismatches, label_sha_mismatches, [])
    check("label_line_count_matches_channel_count", not label_count_mismatches, label_count_mismatches, [])
    check("label_literals_unique_within_record", not non_unique_labels, non_unique_labels, [])
    check("signal_header_dtype_shape_fortran", not payload_mismatches, payload_mismatches,
          "float32, channel-first, C-contiguous, exact payload length")
    check("geometry_cycle_count_formula", not geometry_mismatches, geometry_mismatches, [])
    check("manifest_nominal_rounding", not manifest_rounding_mismatches, manifest_rounding_mismatches, [])
    check("literal_primary_rows_match_text", not literal_row_mismatches, literal_row_mismatches, [])
    check("literal_record_counts_match_source_plan",
          all(panels["literal_primary_panel"]["record_counts_match_source_plan"].values()),
          panels["literal_primary_panel"]["record_counts_match_source_plan"],
          {literal: int(plan["cohort"]["record_label_counts"][literal]) for literal in LITERAL_PRIMARY})
    check("record_common_panel_nonempty", bool(record_common), record_common, "at least one label")

    finished_utc = _utc_now()
    runtime_s = round(time.perf_counter() - started, 6)

    return {
        "schema": "toyoshima_mode_transition_inventory_v1",
        "stage": "A_METADATA_INVENTORY_ONLY",
        "status": "PASS" if not failures else "FAIL",
        "claims": {
            "metadata_only": True,
            "signal_payload_read": False,
            "np_load_called": False,
            "response_values_analyzed": False,
            "features_computed": False,
            "response_statistics_or_covariance_computed": False,
            "fit_cv_lambda_prediction_score_computed": False,
            "signal_hash_source": "declared in source_plan; not recomputed from payload",
            "label_text_read": True,
            "npy_access": "header bytes and file size only",
            "clock_note": "fps/frames and 60 s / 30 s halves are nominal; no measured clock was read",
        },
        "command": {
            "argv": list(argv),
            "cwd": str(Path.cwd()),
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "runtime_s": runtime_s,
            "exit_code": 0 if not failures else 1,
        },
        "contract": {
            "path": _path_text(CONTRACT),
            "sha256": dependency_rows["signal_contract"]["actual_sha256"],
            "schema": contract.get("schema"),
            "status": contract.get("status"),
            "label_identity_rule": contract.get("fields", {}).get("literal_neuron_labels", {}).get("identity_rule"),
        },
        "inputs": {
            "source_plan": {
                "path": _path_text(SOURCE_PLAN),
                "actual_sha256": sha256_file(SOURCE_PLAN),
                "declared_sha256": None,
                "note": "input pin for this inventory; not a source_plan self-declaration",
            },
            **dependency_rows,
        },
        "cohort": {
            "record_ids": cohort_ids,
            "record_count": len(cohort_ids),
            "animals": list(animal_records),
            "distinct_animals": computed_animals,
            "animal_an_units": list(unit_records),
            "animal_an_unit_count": computed_units,
            "records_by_animal": animal_records,
            "records_by_animal_an_unit": unit_records,
        },
        "records": records,
        "panels": panels,
        "checks": checks,
        "failures": failures,
    }


def run_inventory(args: argparse.Namespace) -> int:
    output: Path = args.output
    if output.exists() and not args.overwrite:
        print(f"refusing to overwrite existing {output} (use --overwrite)", file=sys.stderr)
        return 2
    inventory = build_inventory(sys.argv)
    exit_code = int(inventory["command"]["exit_code"])
    output.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output} ({inventory['status']}, {len(inventory['checks'])} checks, "
          f"{len(inventory['failures'])} failures)")
    return exit_code


def validate_sha256_pins(
    pins: Any,
    actual_pins: Mapping[str, str],
    pin_keys: Sequence[str] = PIN_KEYS,
) -> dict[str, Any]:
    """Fix the pin key set so missing/extra/empty declarations fail cleanly."""
    mapping_ok = isinstance(pins, Mapping)
    supplied = dict(pins) if mapping_ok else {}
    missing = [key for key in pin_keys if key not in supplied]
    extra = [key for key in supplied if key not in pin_keys]
    empty = [key for key in pin_keys if not str(supplied.get(key) or "").strip()]
    rows = {
        key: {
            "declared": supplied.get(key),
            "actual": actual_pins.get(key),
            "matches": bool(str(supplied.get(key) or "").strip())
            and supplied.get(key) == actual_pins.get(key),
        }
        for key in pin_keys
    }
    return {
        "mapping_ok": mapping_ok,
        "missing": missing,
        "extra": extra,
        "empty": empty,
        "rows": rows,
        "ok": mapping_ok and not missing and not extra and not empty
        and all(row["matches"] for row in rows.values()),
    }


def build_metadata_preflight(
    argv: Sequence[str],
    protocol_path: Path = PROTOCOL,
    inventory_path: Path = INVENTORY,
) -> dict[str, Any]:
    """Stage B metadata-only validation of the frozen protocol contract."""
    started_utc = _utc_now()
    started = time.perf_counter()
    protocol = read_json(protocol_path)
    inventory = read_json(inventory_path)
    plan = read_json(SOURCE_PLAN)
    contract = read_json(CONTRACT)
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        manifest = {str(row["sample_id"]): row for row in csv.DictReader(handle)}
    plan_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    protocol_sha = sha256_file(protocol_path)
    inventory_sha = sha256_file(inventory_path)

    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def check(name: str, ok: bool, observed: Any, expected: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "observed": observed, "expected": expected})
        if not ok:
            failures.append(name)

    def close(a: float, b: float, tolerance: float = 1e-12) -> bool:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)

    claims = protocol["authorization_and_boundary"]
    forbidden_flags = (
        "new_response_value_read", "new_feature_extraction",
        "new_fit_cv_prediction_or_score", "new_experiment_or_acquisition",
        "raw_YFP_CFP_or_movie_access", "old_experiments_mutated",
    )
    check(
        "protocol_metadata_boundary",
        all(claims.get(flag) is False for flag in forbidden_flags)
        and claims.get("design_requested") is True,
        {flag: claims.get(flag) for flag in forbidden_flags},
        "all False; design_requested True",
    )
    check(
        "protocol_schema",
        protocol.get("schema") == "toyoshima_mode_transition_design_protocol_v1",
        protocol.get("schema"),
        "toyoshima_mode_transition_design_protocol_v1",
    )

    pins = protocol["input_artifacts"].get("sha256_pins")
    actual_pins = {
        "source_plan_expected_and_actual_sha256": sha256_file(SOURCE_PLAN),
        "signal_contract_actual_sha256_from_inventory_inputs": sha256_file(CONTRACT),
        "record_manifest_actual_sha256_from_inventory_inputs": sha256_file(MANIFEST),
        "metadata_inventory_actual_sha256": inventory_sha,
    }
    pin_validation = validate_sha256_pins(pins, actual_pins)
    check(
        "metadata_sha256_pins",
        pin_validation["ok"],
        {
            "mapping_ok": pin_validation["mapping_ok"],
            "missing": pin_validation["missing"],
            "extra": pin_validation["extra"],
            "empty": pin_validation["empty"],
            "rows": pin_validation["rows"],
        },
        {
            "pin_keys": list(PIN_KEYS),
            "requirement": "exact non-empty key set; every declared pin equals actual metadata SHA-256",
        },
    )
    check(
        "stage_a_inventory_boundary",
        inventory.get("status") == "PASS"
        and inventory.get("claims", {}).get("signal_payload_read") is False
        and inventory.get("claims", {}).get("np_load_called") is False
        and inventory.get("claims", {}).get("signal_payload_sha256_recomputed", None) is not True,
        {
            "status": inventory.get("status"),
            "signal_payload_read": inventory.get("claims", {}).get("signal_payload_read"),
            "np_load_called": inventory.get("claims", {}).get("np_load_called"),
        },
        {"status": "PASS", "signal_payload_read": False, "np_load_called": False},
    )

    protocol_cohort = protocol["cohort_and_panel"]
    cohort_ids = [str(record_id) for record_id in protocol_cohort["record_ids"]]
    plan_ids = [str(record_id) for record_id in plan["cohort"]["record_ids"]]
    check("cohort_ids_match_protocol", cohort_ids == plan_ids, cohort_ids, plan_ids)
    animals = {record_id: str(plan_by_id[record_id]["animal"]) for record_id in cohort_ids}
    anesthesia = {record_id: str(plan_by_id[record_id]["anesthesia"]) for record_id in cohort_ids}
    unit_of = {record_id: f"{animals[record_id]}|{anesthesia[record_id]}" for record_id in cohort_ids}
    derived_units = _group_records(cohort_ids, unit_of)
    protocol_units = {
        str(unit): [str(record_id) for record_id in records]
        for unit, records in protocol_cohort["animal_an_unit_record_ids"].items()
    }
    check("unit_mapping_matches_protocol", derived_units == protocol_units,
          derived_units, protocol_units)
    check(
        "cohort_counts",
        len(cohort_ids) == int(protocol_cohort["record_count"]) == 20
        and len({animals[r] for r in cohort_ids}) == int(protocol_cohort["physical_animals"]) == 17
        and len(derived_units) == int(protocol_cohort["animal_an_units"]) == 19,
        {
            "records": len(cohort_ids),
            "animals": len({animals[r] for r in cohort_ids}),
            "animal_an_units": len(derived_units),
        },
        {"records": 20, "animals": 17, "animal_an_units": 19},
    )

    panel = tuple(protocol_cohort["panel_selection"]["selected_maximal_same_record_joint_panel"])
    check(
        "panel_order_fixed",
        bool(protocol_cohort["panel_selection"]["label_order_is_fixed"]) and panel == PANEL_LABELS,
        list(panel), list(PANEL_LABELS),
    )

    label_mismatches: list[str] = []
    header_mismatches: list[str] = []
    label_sets: dict[str, set[str]] = {}
    for record_id in cohort_ids:
        plan_record = plan_by_id[record_id]
        man = manifest[record_id]
        labels_path = ROOT / plan_record["labels"]["path"]
        signal_path = ROOT / plan_record["signal"]["path"]
        labels = read_labels(labels_path)
        label_sets[record_id] = set(labels)
        label_sha = sha256_file(labels_path)
        header = read_npy_header(signal_path)
        expected_nbytes = header["shape"][0] * header["shape"][1] * header["itemsize"]
        literal_ok = True
        for literal, declared in plan_record["labels"]["literal_primary_rows"].items():
            actual_line = labels.index(literal) + 1 if literal in label_sets[record_id] else None
            actual_status = "present" if actual_line is not None else "missing_label"
            if (actual_status, actual_line) != (declared["status"], declared["line_1based"]):
                literal_ok = False
        if not (
            label_sha == plan_record["labels"]["sha256"]
            and len(labels) == int(plan_record["labels"]["line_count"])
            and len(labels) == header["shape"][0]
            and len(labels) == len(set(labels))
            and literal_ok
            and int(man["frames"]) == int(plan_record["frames"])
        ):
            label_mismatches.append(record_id)
        if not (
            header["dtype"] == plan_record["signal"]["dtype"]
            and header["shape"] == list(plan_record["signal"]["shape"])
            and not header["fortran_order"]
            and expected_nbytes == int(plan_record["signal"]["array_nbytes"])
            and header["file_bytes"] == header["data_offset"] + expected_nbytes
        ):
            header_mismatches.append(record_id)
    check("literal_label_records_20", not label_mismatches, label_mismatches, [])
    check("signal_header_size_records_20", not header_mismatches, header_mismatches, [])

    unit_unions = {
        unit: set().union(*(label_sets[record_id] for record_id in records))
        for unit, records in derived_units.items()
    }
    unit_intersection = sorted(set.intersection(*unit_unions.values()))
    check(
        "panel_stage1_unit_union_intersection",
        unit_intersection == sorted(panel),
        unit_intersection, sorted(panel),
    )
    support = joint_support(label_sets, cohort_ids, panel=panel)
    supported = [record_id for record_id in cohort_ids if support[record_id]["supported"]]
    unsupported = [record_id for record_id in cohort_ids if not support[record_id]["supported"]]
    unit_supported = {
        unit: [record_id for record_id in records if support[record_id]["supported"]]
        for unit, records in derived_units.items()
    }
    check(
        "panel_stage2_same_record_all_units",
        len(unit_supported) == 19 and all(unit_supported.values()),
        {unit: len(records) for unit, records in unit_supported.items()},
        "every animal-AN unit has at least one same-record full-panel record",
    )

    geometry = build_geometry_table([
        {
            "sample_id": record_id,
            "first_frame": plan_by_id[record_id]["first_frame"],
            "half_period_frames": plan_by_id[record_id]["half_period_frames"],
            "frames": plan_by_id[record_id]["frames"],
            "N": plan_by_id[record_id]["N"],
        }
        for record_id in cohort_ids
    ])
    ledger = {
        str(entry["record_id"]): entry
        for entry in protocol["observable_and_time_geometry"]["record_geometry_expected_from_frozen_contract"]
    }
    ledger_mismatches: list[str] = []
    boundary_mismatches: list[str] = []
    origin_mismatches: list[str] = []
    warmup_windows = int(protocol["observable_and_time_geometry"]["warmup_and_target"]["warmup_windows"])
    for record_id in cohort_ids:
        record_geometry = geometry[record_id]
        plan_record = plan_by_id[record_id]
        expected_status = ("present" if support[record_id]["supported"]
                           else "unsupported_joint_panel_missing_RIMR")
        ledger_entry = ledger[record_id]
        if (
            record_geometry["N"] != int(ledger_entry["N"])
            or record_geometry["L"] != int(ledger_entry["L"])
            or record_geometry["T"] != int(ledger_entry["T"])
            or expected_status != ledger_entry["panel_status"]
        ):
            ledger_mismatches.append(record_id)
        first = float(plan_record["first_frame"])
        half_period = float(plan_record["half_period_frames"])
        reconstructed = [
            math.floor(first + ((24 + j) * half_period) / 3.0)
            for j in range(record_geometry["L"] + 1)
        ]
        boundaries = record_geometry["boundaries"]
        windows = record_geometry["windows"]
        if not (
            reconstructed == boundaries
            and len(boundaries) == record_geometry["L"] + 1
            and all(boundaries[j + 1] > boundaries[j] for j in range(record_geometry["L"]))
            and boundaries[-1] <= int(plan_record["frames"])
            and windows[0]["start"] == boundaries[0]
            and windows[-1]["stop"] == boundaries[-1]
        ):
            boundary_mismatches.append(record_id)
        predictions = record_geometry["predictions"]
        if not (
            record_geometry["warmup_windows"] == warmup_windows
            and predictions
            and predictions[0] == {"current": 5, "prefix_count": 6, "target": 6}
            and predictions[-1]["current"] == record_geometry["L"] - 2
            and predictions[-1]["target"] == record_geometry["L"] - 1
            and len(predictions) == record_geometry["T"] == record_geometry["L"] - 6
            and all(
                prediction["target"] == prediction["current"] + 1
                and prediction["prefix_count"] == prediction["current"] + 1
                and prediction["target"] >= warmup_windows
                and prediction["current"] >= warmup_windows - 1
                for prediction in predictions
            )
        ):
            origin_mismatches.append(record_id)
    check("geometry_ledger_20_records", not ledger_mismatches, ledger_mismatches, [])
    check("geometry_boundary_reconstruction", not boundary_mismatches, boundary_mismatches,
          "independent floor expression, positive adjacent half-open windows")
    check("geometry_warmup_origins_targets", not origin_mismatches, origin_mismatches,
          "warmup 6; first current 5/target 6; last current L-2/target L-1; T=L-6")

    registered_target_rows = int(
        protocol["observable_and_time_geometry"]["warmup_and_target"]["panel_supported_expected_target_rows"]
    )
    target_rows = sum(geometry[record_id]["T"] for record_id in supported)
    supported_states = sum(geometry[record_id]["L"] for record_id in supported)
    all_states = sum(geometry[record_id]["L"] for record_id in cohort_ids)
    check(
        "fixed_registered_support",
        target_rows == registered_target_rows
        and len(supported) == 19
        and len({animals[r] for r in supported}) == 17
        and len(unit_supported) == 19,
        {
            "panel_supported_records": len(supported),
            "animals": len({animals[r] for r in supported}),
            "animal_an_units": len(unit_supported),
            "target_rows": target_rows,
            "supported_states": supported_states,
            "all_geometry_states": all_states,
        },
        {
            "panel_supported_records": 19,
            "animals": 17,
            "animal_an_units": 19,
            "target_rows": registered_target_rows,
        },
    )

    record_24 = "24"
    record_23 = "23"
    record_24_geometry = geometry[record_24]
    check(
        "record24_unsupported_record23_eligible",
        unsupported == [record_24]
        and support[record_24]["missing_labels"] == ["RIMR"]
        and support[record_23]["supported"]
        and record_24_geometry["L"] == 60
        and record_24_geometry["T"] == 54
        and record_23 in unit_supported["23|0"],
        {
            "unsupported": unsupported,
            "record24_missing": support[record_24]["missing_labels"],
            "record24_L": record_24_geometry["L"],
            "record24_T": record_24_geometry["T"],
            "record23_supported": support[record_23]["supported"],
            "unit_23_0_supported": unit_supported["23|0"],
        },
        {
            "unsupported": [record_24],
            "record24_missing": ["RIMR"],
            "record24_L": 60,
            "record24_T": 54,
            "record23_supported": True,
        },
    )

    transition_counts = {record_id: geometry[record_id]["T"] for record_id in supported}
    rosters = build_target_rosters(supported, animals, unit_of, anesthesia, transition_counts)
    check(
        "roster_units",
        rosters["unit_count"] == 19 and set(rosters["units"]) == set(protocol_units),
        {"unit_count": rosters["unit_count"], "units": rosters["units"]},
        {"unit_count": 19, "units": list(protocol_units)},
    )

    minimum_source_donors = int(
        protocol["splits_weights_and_coverage"]["minimum_source_geometry"]["outer_source_donors_minimum"]
    )
    an_expected_counts = {
        "AN0": int(protocol["cohort_and_panel"]["anesthesia_units"]["AN0"]["joint_panel_animals"]) - 1,
        "AN1": int(protocol["cohort_and_panel"]["anesthesia_units"]["AN1"]["joint_panel_animals"]) - 1,
    }
    grouping_mismatches: list[str] = []
    donor_counts: dict[str, int] = {}
    for unit, roster in rosters["rosters"].items():
        target_animal = roster["target_animal"]
        target_an = roster["target_anesthesia"]
        expected_source = [
            record_id for record_id in supported
            if anesthesia[record_id] == target_an and animals[record_id] != target_animal
        ]
        donor_counts[unit] = len(roster["target_g_source_animals"])
        if not (
            roster["target_g_source_records"] == expected_source
            and all(anesthesia[record_id] == target_an
                    for record_id in roster["target_g_source_records"])
            and all(animals[record_id] != target_animal
                    for record_id in roster["target_g_source_records"])
            and donor_counts[unit] >= minimum_source_donors
        ):
            grouping_mismatches.append(unit)
    check("outer_same_an_source_grouping", not grouping_mismatches, grouping_mismatches,
          "target animal all records/AN excluded; same-AN source; donor count >= minimum")
    expected_donor_counts = {
        unit: an_expected_counts["AN0" if unit.endswith("|0") else "AN1"]
        for unit in rosters["units"]
    }
    check(
        "outer_source_donor_counts",
        donor_counts == expected_donor_counts,
        donor_counts,
        expected_donor_counts,
    )

    nested_mismatches: list[str] = []
    min_crossfit_donors = 10**9
    for unit, roster in rosters["rosters"].items():
        target_animal = roster["target_animal"]
        target_source = set(roster["target_g_source_records"])
        for entry in roster["outer_training_g_crossfit"]:
            training = set(entry["training_records"])
            donor = set(entry["donor_g_source_records"])
            if not (
                training.isdisjoint(donor)
                and training | donor == target_source
                and entry["training_animal"] not in entry["donor_g_source_animals"]
                and target_animal not in entry["donor_g_source_animals"]
            ):
                nested_mismatches.append(f"{unit}:outer:{entry['training_animal']}")
        for fold in roster["inner_folds"]:
            validation_animal = fold["validation_animal"]
            validation_g = set(fold["validation_g_source_records"])
            if not (
                set(fold["validation_records"]).isdisjoint(validation_g)
                and set(fold["validation_records"]) | validation_g == target_source
                and validation_animal not in fold["validation_g_source_animals"]
                and target_animal not in fold["validation_g_source_animals"]
                and fold["crossfit_count"] == len(fold["inner_training_g_crossfit"])
            ):
                nested_mismatches.append(f"{unit}:fold:{validation_animal}")
            for entry in fold["inner_training_g_crossfit"]:
                training = set(entry["training_records"])
                donor = set(entry["donor_g_source_records"])
                min_crossfit_donors = min(min_crossfit_donors, len(entry["donor_g_source_animals"]))
                if not (
                    training.isdisjoint(donor)
                    and training | donor == validation_g
                    and entry["training_animal"] not in entry["donor_g_source_animals"]
                    and validation_animal not in entry["donor_g_source_animals"]
                    and target_animal not in entry["donor_g_source_animals"]
                ):
                    nested_mismatches.append(
                        f"{unit}:crossfit:{validation_animal}:{entry['training_animal']}"
                    )
    check("nested_crossfit_rosters", not nested_mismatches, nested_mismatches,
          "outer S-a and inner S-v-a partitions exclude training/validation/target animals")
    check("crossfit_donor_minimum", min_crossfit_donors >= 2, min_crossfit_donors, ">= 2")

    source_weight_errors: list[str] = []
    for unit, roster in rosters["rosters"].items():
        source_records = roster["target_g_source_records"]
        donor_size = len(roster["target_g_source_animals"])
        for record_id in source_records:
            records_of_animal = sum(
                1 for other in source_records if animals[other] == animals[record_id]
            )
            expected_weight = 1.0 / (donor_size * records_of_animal * transition_counts[record_id])
            actual_weight = roster["source_weights"]["transition_weight"][record_id]
            if not close(actual_weight, expected_weight):
                source_weight_errors.append(f"{unit}:{record_id}")
        if not close(roster["source_weights"]["sum_transition_weight"], 1.0):
            source_weight_errors.append(f"{unit}:sum")
    check("source_weight_denominators", not source_weight_errors, source_weight_errors,
          "transition weight = 1/(D_s*R_a*T_r); unit sum = 1")

    expected_animals = _ordered_unique(animals[record_id] for record_id in supported)
    expected_units = list(protocol_units)
    target_weights = target_aggregation_weights(
        supported, animals, unit_of, transition_counts,
        expected_animals=expected_animals,
        expected_units=expected_units,
        expected_records=supported,
        expected_transition_counts=transition_counts,
    )
    unit_animal = {
        unit: animals[next(r for r in supported if unit_of[r] == unit)]
        for unit in expected_units
    }
    target_weight_errors: list[str] = []
    if target_weights["complete"]:
        for record_id in supported:
            animal = animals[record_id]
            unit = unit_of[record_id]
            units_of_animal = sum(1 for candidate in expected_units
                                  if unit_animal[candidate] == animal)
            records_of_unit = sum(1 for other in supported if unit_of[other] == unit)
            expected_weight = 1.0 / (
                len(expected_animals) * units_of_animal * records_of_unit
                * transition_counts[record_id]
            )
            actual_weight = target_weights["target_row_weight"][record_id]
            if not close(actual_weight, expected_weight):
                target_weight_errors.append(f"{unit}:{record_id}")
    check(
        "target_weight_denominators",
        bool(target_weights["complete"])
        and not target_weight_errors
        and close(target_weights["sum_target_row_weight"], 1.0)
        and target_weights["target_transition_count"] == registered_target_rows,
        {
            "complete": target_weights["complete"],
            "missing_expected_animals": target_weights["missing_expected_animals"],
            "missing_expected_units": target_weights["missing_expected_units"],
            "missing_expected_records": target_weights["missing_expected_records"],
            "unexpected_records": target_weights["unexpected_records"],
            "transition_count_mismatches": target_weights["transition_count_mismatches"],
            "weight_errors": target_weight_errors,
            "row_count": target_weights["target_transition_count"],
            "sum_row_weight": target_weights["sum_target_row_weight"],
        },
        "complete full 17/19/19 support; row weight = 1/(17*U_a*R_u*T_r); sum = 1",
    )

    finished_utc = _utc_now()
    runtime_s = round(time.perf_counter() - started, 6)

    return {
        "schema": "toyoshima_mode_transition_metadata_preflight_v1",
        "stage": "B_METADATA_ONLY_VALIDATION",
        "status": "PASS" if not failures else "FAIL",
        "technical_note": (
            "Technical metadata consistency only. Not a scientific/effect acceptance, "
            "not evidence of predictive gain, and not permission to fit."
        ),
        "claims": {
            "metadata_only": True,
            "signal_payload_read": False,
            "np_load_called": False,
            "signal_payload_sha256_recomputed": False,
            "payload_sha256_policy": protocol["input_artifacts"]["signal_payload_sha256_policy"],
            "response_values_analyzed": False,
            "features_computed": False,
            "response_statistics_or_covariance_computed": False,
            "fit_cv_lambda_prediction_score_computed": False,
            "npy_access": "header bytes and file size only",
        },
        "command": {
            "argv": list(argv),
            "cwd": str(Path.cwd()),
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "runtime_s": runtime_s,
            "exit_code": 0 if not failures else 1,
        },
        "protocol": {
            "path": _path_text(protocol_path),
            "actual_sha256": protocol_sha,
            "schema": protocol.get("schema"),
            "status": protocol.get("status"),
        },
        "inputs": {
            "source_plan": {
                "path": _path_text(SOURCE_PLAN),
                "actual_sha256": actual_pins["source_plan_expected_and_actual_sha256"],
            },
            "signal_contract": {
                "path": _path_text(CONTRACT),
                "actual_sha256": actual_pins["signal_contract_actual_sha256_from_inventory_inputs"],
            },
            "record_manifest": {
                "path": _path_text(MANIFEST),
                "actual_sha256": actual_pins["record_manifest_actual_sha256_from_inventory_inputs"],
            },
            "metadata_inventory": {
                "path": _path_text(inventory_path),
                "actual_sha256": inventory_sha,
            },
        },
        "evidence": {
            "inventory_cli": {
                "subcommand": "inventory",
                "status": inventory.get("status"),
                "artifact": _path_text(inventory_path),
                "sha256": inventory_sha,
            },
            "smoke": {
                "subcommand": "validate",
                "status": "PASS" if not failures else "FAIL",
                "checks": len(checks),
                "failures": len(failures),
                "exit_code": 0 if not failures else 1,
            },
        },
        "checks": checks,
        "failures": failures,
        "summary": {
            "panel": list(panel),
            "panel_order_fixed": bool(protocol_cohort["panel_selection"]["label_order_is_fixed"]),
            "panel_stage1_unit_intersection": unit_intersection,
            "supported_records": supported,
            "unsupported_records": unsupported,
            "panel_supported_record_count": len(supported),
            "animal_count": len({animals[r] for r in supported}),
            "animal_an_unit_count": len(unit_supported),
            "registered_target_rows": registered_target_rows,
            "computed_target_rows": target_rows,
            "supported_windows": supported_states,
            "all_geometry_windows": all_states,
            "record24": {
                "L": record_24_geometry["L"],
                "T": record_24_geometry["T"],
                "registered_target_rows": 0,
                "potential_targets": record_24_geometry["T"],
                "status": support[record_24]["missing_labels"],
            },
            "geometry": [
                {
                    "record_id": record_id,
                    "N": geometry[record_id]["N"],
                    "L": geometry[record_id]["L"],
                    "T": geometry[record_id]["T"],
                    "panel_status": ("present" if support[record_id]["supported"]
                                     else "unsupported_joint_panel_missing_RIMR"),
                    "registered_target_rows": (geometry[record_id]["T"]
                                               if support[record_id]["supported"] else 0),
                    "potential_targets": geometry[record_id]["T"],
                    "boundary_first": geometry[record_id]["boundaries"][0],
                    "boundary_last": geometry[record_id]["boundaries"][-1],
                }
                for record_id in cohort_ids
            ],
            "anesthesia_source_donor_counts": an_expected_counts,
            "source_donor_counts": donor_counts,
            "min_crossfit_donor_animals": min_crossfit_donors,
            "source_transition_weight_count": sum(len(r["target_g_source_records"])
                                                  for r in rosters["rosters"].values()),
            "target_row_weight_count": target_weights["target_transition_count"],
        },
    }


def run_validate(args: argparse.Namespace) -> int:
    output: Path = args.output
    if output.exists() and not args.overwrite:
        print(f"refusing to overwrite existing {output} (use --overwrite)", file=sys.stderr)
        return 2
    validation = build_metadata_preflight(sys.argv, args.protocol, args.inventory)
    exit_code = int(validation["command"]["exit_code"])
    output.write_text(
        json.dumps(validation, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output} ({validation['status']}, {len(validation['checks'])} checks, "
          f"{len(validation['failures'])} failures)")
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preflight.py",
        description="Metadata-only preflight for the toyoshima mode-transition design.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory = subparsers.add_parser(
        "inventory",
        help="inventory labels, signal headers, exact frame geometry, and common-label panels",
    )
    inventory.add_argument("--output", type=Path, default=HERE / "inventory.json",
                           help="create-only JSON output path (default: inventory.json here)")
    inventory.add_argument("--overwrite", action="store_true", help="allow replacing an existing output")
    inventory.set_defaults(handler=run_inventory)
    validate = subparsers.add_parser(
        "validate",
        help="Stage B metadata-only validation of the frozen protocol and fixed support",
    )
    validate.add_argument("--protocol", type=Path, default=PROTOCOL,
                          help="frozen protocol JSON (default: protocol.json here)")
    validate.add_argument("--inventory", type=Path, default=INVENTORY,
                          help="Stage A inventory JSON (default: inventory.json here)")
    validate.add_argument("--output", type=Path, default=HERE / "metadata_preflight.json",
                          help="create-only JSON output path (default: metadata_preflight.json here)")
    validate.add_argument("--overwrite", action="store_true", help="allow replacing an existing output")
    validate.set_defaults(handler=run_validate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())

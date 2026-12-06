"""Independent, metadata-only geometry and literal-label audit for Gate1.

This module intentionally has no NumPy or producer imports. It reads JSON
objects supplied by the caller and literal ``calcium_ids/<sample_id>.txt``
files only; it never opens a signal array or computes a signal-derived value.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Literal, Mapping, Sequence


METADATA_ONLY_PASS = "METADATA_ONLY_PASS"
METADATA_ONLY_SCOPE = "metadata_only_no_signal_arrays_no_features_no_outcomes"
LabelRowStatus = Literal["present", "missing_label", "duplicate_label"]


class MetadataAuditError(ValueError):
    """Raised when metadata, exact geometry, or literal-label checks disagree."""

    def __init__(self, errors: Sequence[str] | str) -> None:
        if isinstance(errors, str):
            normalized = (errors,)
        else:
            normalized = tuple(errors)
        self.errors = normalized
        super().__init__("Metadata-only audit failed:\n- " + "\n- ".join(normalized))


@dataclass(frozen=True)
class BlockGeometry:
    """One half-open cycle interval and its exact integer frame support."""

    cycle_interval: tuple[int, int]
    cycle_frame_bounds: tuple[tuple[int, int], ...]
    frame_bounds: tuple[int, int]

    def as_json(self) -> dict[str, object]:
        return {
            "cycle_interval": list(self.cycle_interval),
            "cycle_frame_bounds": [list(bounds) for bounds in self.cycle_frame_bounds],
            "frame_bounds": list(self.frame_bounds),
        }


@dataclass(frozen=True)
class AnchorGeometry:
    """P/H/C/F cycle and frame intervals for one zero-based anchor."""

    anchor_index: int
    H: BlockGeometry
    C: BlockGeometry
    F: BlockGeometry

    @property
    def H_bounds(self) -> tuple[int, int]:
        return self.H.frame_bounds

    @property
    def C_bounds(self) -> tuple[int, int]:
        return self.C.frame_bounds

    @property
    def F_bounds(self) -> tuple[int, int]:
        return self.F.frame_bounds


@dataclass(frozen=True)
class RecordGeometry:
    """Geometry recomputed from frames and pinned full-precision cycle values."""

    frames: int
    N: int
    first_frame: float
    half_period_frames: float
    last_cycle_boundary: int
    cycle_bounds: tuple[tuple[int, int], ...]
    P: BlockGeometry
    guard: BlockGeometry
    anchors: tuple[AnchorGeometry, ...]

    @property
    def anchor_count(self) -> int:
        return len(self.anchors)


@dataclass(frozen=True)
class LabelRow:
    """Primary-label row positions observed in the current literal ID file."""

    label: str
    status: LabelRowStatus
    line_1based: int | None
    matching_lines_1based: tuple[int, ...]


@dataclass(frozen=True)
class RecordAudit:
    """Metadata-only audit result for one source-plan record."""

    sample_id: str
    animal: str
    anesthesia: int
    geometry: RecordGeometry
    primary_label_rows: tuple[LabelRow, ...]
    labels_sha256: str
    F_equals_C_checks: int
    F_equals_H_checks: int


@dataclass(frozen=True)
class MetadataAuditReport:
    """Complete read-only metadata audit result; no signal-derived fields."""

    status: Literal["METADATA_ONLY_PASS"]
    scope: str
    records: tuple[RecordAudit, ...]
    distinct_animals: int
    animal_an_units: int
    total_anchors: int
    record_neuron_slots: int
    episode_neuron_slots: int
    fixed_animal_an_neuron_units: int
    fixed_an_neuron_strata: int
    record_label_counts: tuple[tuple[str, int], ...]


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetadataAuditError(f"{field} must be a finite JSON number")
    converted = float(value)
    if not math.isfinite(converted):
        raise MetadataAuditError(f"{field} must be finite")
    return converted


def _frame_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MetadataAuditError("frames must be a positive integer")
    return value


def _cycle_boundary(k: int, first_frame: float, half_period_frames: float) -> int:
    """Apply b(k)=floor(first_frame + 2*k*half_period) in stated order."""
    try:
        boundary_value = first_frame + 2 * k * half_period_frames
        if not math.isfinite(boundary_value):
            raise MetadataAuditError(f"cycle boundary b({k}) is not finite")
        return math.floor(boundary_value)
    except OverflowError as exc:
        raise MetadataAuditError(f"cycle boundary b({k}) overflowed binary64") from exc


def _block(boundaries: Sequence[int], start: int, stop: int) -> BlockGeometry:
    if start < 0 or stop <= start or stop >= len(boundaries):
        raise MetadataAuditError(f"invalid cycle interval [{start},{stop})")
    per_cycle = tuple((boundaries[k], boundaries[k + 1]) for k in range(start, stop))
    if any(left >= right for left, right in per_cycle):
        raise MetadataAuditError(f"cycle interval [{start},{stop}) has an empty frame cycle")
    return BlockGeometry(
        cycle_interval=(start, stop),
        cycle_frame_bounds=per_cycle,
        frame_bounds=(boundaries[start], boundaries[stop]),
    )


def build_record_geometry(
    frames: int, first_frame: float, half_period_frames: float
) -> RecordGeometry:
    """Recompute N, b(k), P/guard/H/C/F and anchors without any signal input.

    `first_frame` and `half_period_frames` are converted to Python binary64
    floats. Operation order follows the frozen formulas exactly:
    ``floor((frames-first_frame)/(2*half_period_frames))`` and
    ``floor(first_frame + 2*k*half_period_frames)``. Records with N < 12 are
    rejected because the specified N-12 anchor count would be negative; N=12
    is the valid short-record boundary and has zero anchors.
    """
    frame_total = _frame_count(frames)
    first = _finite_float(first_frame, "first_frame")
    half_period = _finite_float(half_period_frames, "half_period_frames")
    if first < 0:
        raise MetadataAuditError("first_frame must be nonnegative")
    if half_period <= 0:
        raise MetadataAuditError("half_period_frames must be positive")

    denominator = 2 * half_period
    if not math.isfinite(denominator) or denominator <= 0:
        raise MetadataAuditError("2*half_period_frames must be finite and positive")
    try:
        cycle_count = math.floor((frame_total - first) / denominator)
    except (OverflowError, ValueError) as exc:
        raise MetadataAuditError("cycle count is not representable") from exc
    if cycle_count < 12:
        raise MetadataAuditError(
            f"record has N={cycle_count}; at least N=12 is required for a nonnegative N-12 anchor count"
        )

    boundaries = tuple(
        _cycle_boundary(k, first, half_period) for k in range(cycle_count + 1)
    )
    if boundaries[0] < 0 or boundaries[-1] > frame_total:
        raise MetadataAuditError(
            f"cycle support [{boundaries[0]},{boundaries[-1]}) exceeds [0,{frame_total})"
        )
    if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
        raise MetadataAuditError("cycle boundaries must be strictly increasing")

    p = _block(boundaries, 0, 3)
    guard = _block(boundaries, 3, 4)
    anchors = tuple(
        AnchorGeometry(
            anchor_index=j,
            H=_block(boundaries, 4 + j, 7 + j),
            C=_block(boundaries, 7 + j, 10 + j),
            F=_block(boundaries, 10 + j, 13 + j),
        )
        for j in range(cycle_count - 12)
    )
    expected_anchor_count = cycle_count - 12
    if len(anchors) != expected_anchor_count:
        raise MetadataAuditError(
            f"anchor count {len(anchors)} does not equal N-12={expected_anchor_count}"
        )

    geometry = RecordGeometry(
        frames=frame_total,
        N=cycle_count,
        first_frame=first,
        half_period_frames=half_period,
        last_cycle_boundary=boundaries[-1],
        cycle_bounds=tuple(zip(boundaries, boundaries[1:])),
        P=p,
        guard=guard,
        anchors=anchors,
    )
    _validate_computed_cross_anchor_identities(geometry)
    return geometry


def _validate_computed_cross_anchor_identities(geometry: RecordGeometry) -> tuple[int, int]:
    anchors = {anchor.anchor_index: anchor for anchor in geometry.anchors}
    f_c_checks = 0
    f_h_checks = 0
    for j, anchor in anchors.items():
        if j + 3 in anchors:
            if anchor.F != anchors[j + 3].C:
                raise MetadataAuditError(f"computed cross-anchor identity F_{j}=C_{j + 3} failed")
            f_c_checks += 1
        if j + 6 in anchors:
            if anchor.F != anchors[j + 6].H:
                raise MetadataAuditError(f"computed cross-anchor identity F_{j}=H_{j + 6} failed")
            f_h_checks += 1
    return f_c_checks, f_h_checks


def _records_by_id(records: object, source_name: str, errors: list[str]) -> dict[str, Mapping[str, Any]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        errors.append(f"{source_name}.records must be a JSON array")
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            errors.append(f"{source_name}.records[{index}] must be an object")
            continue
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            errors.append(f"{source_name}.records[{index}].sample_id must be a nonempty string")
            continue
        if sample_id in indexed:
            errors.append(f"{source_name} has duplicate sample_id {sample_id}")
            continue
        indexed[sample_id] = record
    return indexed


def _verify_geometry_contract(
    source_plan: Mapping[str, Any], protocol: Mapping[str, Any], errors: list[str]
) -> None:
    source_geometry = source_plan.get("geometry")
    protocol_geometry = protocol.get("geometry")
    if not isinstance(source_geometry, Mapping):
        errors.append("source_plan.geometry must be an object")
        return
    if not isinstance(protocol_geometry, Mapping):
        errors.append("protocol.geometry must be an object")
        return

    count_formula = "N=floor((frames-first_frame)/(2*half_period_frames))"
    boundary_formula = "b(k)=floor(first_frame+2*k*half_period_frames)"
    if source_geometry.get("cycle_count_formula") != count_formula:
        errors.append("source_plan cycle_count_formula differs from the frozen formula")
    if source_geometry.get("boundary_formula") != boundary_formula:
        errors.append("source_plan boundary_formula differs from the frozen formula")
    if not str(protocol_geometry.get("cycle_count_formula", "")).startswith(count_formula):
        errors.append("protocol cycle_count_formula differs from the frozen formula")
    if not str(protocol_geometry.get("boundary_formula", "")).startswith(boundary_formula):
        errors.append("protocol boundary_formula differs from the frozen formula")

    source_blocks = source_geometry.get("blocks")
    protocol_blocks = protocol_geometry.get("blocks")
    expected_source_blocks = {
        "P": "[0,3)",
        "guard": "[3,4)",
        "H": "[4+j,7+j)",
        "C": "[7+j,10+j)",
        "F": "[10+j,13+j)",
        "anchor_j": "0..N-13 inclusive",
    }
    expected_protocol_blocks = {
        "P": "[0,3)",
        "unused_guard": "[3,4)",
        "H_j": "[4+j,7+j)",
        "C_j": "[7+j,10+j)",
        "F_j": "[10+j,13+j)",
        "anchor_j": "j=0,...,N-13 inclusive",
    }
    if source_blocks != expected_source_blocks:
        errors.append("source_plan geometry block definitions differ from the frozen blocks")
    if protocol_blocks != expected_protocol_blocks:
        errors.append("protocol geometry block definitions differ from the frozen blocks")


def _planned_block_matches(
    planned: object, expected: BlockGeometry, context: str, errors: list[str]
) -> None:
    if not isinstance(planned, Mapping):
        errors.append(f"{context} must be an object")
        return
    for key, expected_value in expected.as_json().items():
        if planned.get(key) != expected_value:
            errors.append(
                f"{context}.{key} mismatch: source_plan={planned.get(key)!r}, recomputed={expected_value!r}"
            )


def _plan_block_equal(left: object, right: object) -> bool:
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    fields = ("cycle_interval", "cycle_frame_bounds", "frame_bounds")
    return all(left.get(field) == right.get(field) for field in fields)


def _verify_planned_cross_anchor_identities(
    planned_anchors: object, geometry: RecordGeometry, context: str, errors: list[str]
) -> tuple[int, int]:
    if not isinstance(planned_anchors, Sequence) or isinstance(planned_anchors, (str, bytes)):
        errors.append(f"{context}.anchors must be an array")
        return 0, 0
    indexed: dict[int, Mapping[str, Any]] = {}
    for anchor in planned_anchors:
        if not isinstance(anchor, Mapping):
            continue
        index = anchor.get("anchor_index")
        if isinstance(index, int) and not isinstance(index, bool) and index not in indexed:
            indexed[index] = anchor
    f_c_checks = 0
    f_h_checks = 0
    for j, anchor in indexed.items():
        if j + 3 in indexed:
            if not _plan_block_equal(anchor.get("F"), indexed[j + 3].get("C")):
                errors.append(f"{context} cross-anchor identity F_{j}=C_{j + 3} failed")
            f_c_checks += 1
        if j + 6 in indexed:
            if not _plan_block_equal(anchor.get("F"), indexed[j + 6].get("H")):
                errors.append(f"{context} cross-anchor identity F_{j}=H_{j + 6} failed")
            f_h_checks += 1
    # Keep the checks anchored to the formula-derived range, not arbitrary extra
    # indices that might have appeared in malformed source metadata.
    expected_f_c, expected_f_h = _validate_computed_cross_anchor_identities(geometry)
    if (f_c_checks, f_h_checks) != (expected_f_c, expected_f_h):
        errors.append(f"{context} cross-anchor comparison coverage differs from recomputed geometry")
    return f_c_checks, f_h_checks


def _compare_record_metadata(
    source_record: Mapping[str, Any], window_record: Mapping[str, Any], geometry: RecordGeometry,
    context: str, errors: list[str]
) -> None:
    for field in ("frames", "first_frame", "half_period_frames"):
        try:
            source_value = source_record[field]
            window_value = window_record[field]
            if field == "frames":
                equal = _frame_count(source_value) == _frame_count(window_value)
            else:
                equal = _finite_float(source_value, f"{context}.source_plan.{field}") == _finite_float(
                    window_value, f"{context}.window_plan.{field}"
                )
        except (KeyError, MetadataAuditError) as exc:
            errors.append(f"{context} is missing or has invalid {field}: {exc}")
            continue
        if not equal:
            errors.append(f"{context}.{field} differs between source_plan and window_plan")

    for source_name, record in (("source_plan", source_record), ("window_plan", window_record)):
        planned_n = record.get("N")
        if isinstance(planned_n, bool) or not isinstance(planned_n, int) or planned_n != geometry.N:
            errors.append(f"{context}.{source_name}.N={planned_n!r}, recomputed N={geometry.N}")

    planned_count = source_record.get("anchor_count")
    if (
        isinstance(planned_count, bool)
        or not isinstance(planned_count, int)
        or planned_count != geometry.N - 12
        or planned_count != geometry.anchor_count
    ):
        errors.append(
            f"{context}.anchor_count={planned_count!r}, expected N-12={geometry.N - 12}"
        )

    animal = source_record.get("animal")
    anesthesia = source_record.get("anesthesia")
    if not isinstance(animal, str) or not animal:
        errors.append(f"{context}.animal must be a nonempty string")
    if isinstance(anesthesia, bool) or not isinstance(anesthesia, int) or anesthesia not in (0, 1):
        errors.append(f"{context}.anesthesia must be integer 0 or 1")
    for field in ("animal", "anesthesia"):
        if field in window_record and window_record.get(field) != source_record.get(field):
            errors.append(f"{context}.{field} differs between source_plan and window_plan")
    if isinstance(animal, str) and isinstance(anesthesia, int) and not isinstance(anesthesia, bool):
        expected_unit_id = f"animal={animal}|AN={anesthesia}"
        if source_record.get("animal_an_unit_id") != expected_unit_id:
            errors.append(
                f"{context}.animal_an_unit_id={source_record.get('animal_an_unit_id')!r}, "
                f"expected {expected_unit_id!r}"
            )


def _audit_literal_labels(
    source_record: Mapping[str, Any], sample_id: str, primary_labels: Sequence[str],
    literal_ids_dir: Path, context: str, errors: list[str]
) -> tuple[tuple[LabelRow, ...], str, int]:
    labels_metadata = source_record.get("labels")
    if not isinstance(labels_metadata, Mapping):
        errors.append(f"{context}.labels must be an object")
        return (), "", 0

    relative_label_path = labels_metadata.get("path")
    if not isinstance(relative_label_path, str):
        errors.append(f"{context}.labels.path must be a string")
    else:
        source_path = PurePosixPath(relative_label_path)
        if source_path.is_absolute() or source_path.parent.name != "calcium_ids" or source_path.name != f"{sample_id}.txt":
            errors.append(
                f"{context}.labels.path must identify calcium_ids/{sample_id}.txt, got {relative_label_path!r}"
            )

    labels_file = literal_ids_dir / f"{sample_id}.txt"
    try:
        raw = labels_file.read_bytes()
    except OSError as exc:
        errors.append(f"cannot read literal ID text file {labels_file}: {exc}")
        return (), "", 0
    digest = hashlib.sha256(raw).hexdigest()
    expected_digest = labels_metadata.get("sha256")
    if not isinstance(expected_digest, str) or digest != expected_digest:
        errors.append(
            f"{context}.labels.sha256 mismatch: source_plan={expected_digest!r}, actual={digest}"
        )
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        errors.append(f"{labels_file} is not UTF-8 text: {exc}")
        return (), digest, 0
    if any(line == "" for line in lines):
        errors.append(f"{context} literal ID file contains an empty label line")
    planned_line_count = labels_metadata.get("line_count")
    if (
        isinstance(planned_line_count, bool)
        or not isinstance(planned_line_count, int)
        or planned_line_count != len(lines)
    ):
        errors.append(
            f"{context}.labels.line_count={planned_line_count!r}, actual line count={len(lines)}"
        )

    expected_primary = labels_metadata.get("literal_primary_rows")
    if not isinstance(expected_primary, Mapping):
        errors.append(f"{context}.labels.literal_primary_rows must be an object")
        expected_primary = {}
    if set(expected_primary) != set(primary_labels):
        errors.append(f"{context}.labels.primary-label keys differ from protocol primary labels")

    observed: list[LabelRow] = []
    for label in primary_labels:
        matching_lines = tuple(index for index, line in enumerate(lines, start=1) if line == label)
        if len(matching_lines) == 1:
            status: LabelRowStatus = "present"
            line_1based: int | None = matching_lines[0]
        elif not matching_lines:
            status = "missing_label"
            line_1based = None
        else:
            status = "duplicate_label"
            line_1based = None
            errors.append(f"{context} literal label {label!r} occurs on multiple lines {matching_lines!r}")
        observed.append(LabelRow(label, status, line_1based, matching_lines))

        expected = expected_primary.get(label)
        if not isinstance(expected, Mapping):
            errors.append(f"{context}.labels.literal_primary_rows[{label!r}] must be an object")
            continue
        if expected.get("status") != status or expected.get("line_1based") != line_1based:
            errors.append(
                f"{context} literal primary row {label!r} disagrees with source_plan: "
                f"actual=({status},{line_1based}), "
                f"source_plan=({expected.get('status')},{expected.get('line_1based')})"
            )
    return tuple(observed), digest, len(lines)


def _verify_signal_metadata(
    source_record: Mapping[str, Any],
    source_contract: Mapping[str, Any],
    sample_id: str,
    frames: int,
    actual_label_count: int,
    context: str,
    errors: list[str],
) -> None:
    signal_template = source_contract.get("signal_path_template")
    labels_template = source_contract.get("labels_path_template")
    if not isinstance(signal_template, str) or not isinstance(labels_template, str):
        errors.append("source_plan.source_contract path templates must be strings")
        return
    try:
        expected_signal_path = signal_template.format(sample_id=sample_id)
        expected_labels_path = labels_template.format(sample_id=sample_id)
    except (IndexError, KeyError, ValueError) as exc:
        errors.append(f"source_plan.source_contract path template cannot format sample_id: {exc}")
        return

    signal = source_record.get("signal")
    labels = source_record.get("labels")
    if not isinstance(signal, Mapping):
        errors.append(f"{context}.signal must be an object")
        return
    if not isinstance(labels, Mapping):
        errors.append(f"{context}.labels must be an object")
        return
    if signal.get("path") != expected_signal_path:
        errors.append(
            f"{context}.signal.path={signal.get('path')!r}, expected source_contract template "
            f"{expected_signal_path!r}"
        )
    if labels.get("path") != expected_labels_path:
        errors.append(
            f"{context}.labels.path={labels.get('path')!r}, expected source_contract template "
            f"{expected_labels_path!r}"
        )

    if source_contract.get("dtype") != "float32":
        errors.append("source_plan.source_contract.dtype must be 'float32'")
    if signal.get("dtype") != "float32":
        errors.append(f"{context}.signal.dtype={signal.get('dtype')!r}, expected 'float32'")
    expected_shape = [actual_label_count, frames]
    shape = signal.get("shape")
    if (
        not isinstance(shape, Sequence)
        or isinstance(shape, (str, bytes))
        or len(shape) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in shape)
        or list(shape) != expected_shape
    ):
        errors.append(
            f"{context}.signal.shape={shape!r}, expected [actual ID line_count, frames]="
            f"{expected_shape!r}"
        )
    expected_nbytes = actual_label_count * frames * 4
    array_nbytes = signal.get("array_nbytes")
    if isinstance(array_nbytes, bool) or not isinstance(array_nbytes, int) or array_nbytes != expected_nbytes:
        errors.append(
            f"{context}.signal.array_nbytes={array_nbytes!r}, "
            f"expected {actual_label_count}*{frames}*4={expected_nbytes}"
        )


def _expected_an_counts(contract: Mapping[str, Any], errors: list[str]) -> dict[int, int] | None:
    expected = contract.get("record_anchor_count_by_an")
    if expected is None:
        return None
    if not isinstance(expected, Mapping):
        errors.append("protocol.data_and_unit_contract.record_anchor_count_by_an must be an object")
        return None
    normalized: dict[int, int] = {}
    for key, count in expected.items():
        if not isinstance(key, str) or not key.startswith("AN"):
            errors.append(f"invalid AN key in protocol record_anchor_count_by_an: {key!r}")
            continue
        try:
            anesthesia = int(key[2:])
        except ValueError:
            errors.append(f"invalid AN key in protocol record_anchor_count_by_an: {key!r}")
            continue
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            errors.append(f"invalid anchor count for {key}: {count!r}")
            continue
        normalized[anesthesia] = count
    return normalized

def _check_integer_count(
    metadata: Mapping[str, Any], key: str, expected: int, context: str, errors: list[str]
) -> None:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        errors.append(f"{context}.{key}={value!r}, recomputed={expected}")


def _verify_cohort_repeat_metadata(
    source_plan: Mapping[str, Any],
    source_records: Mapping[str, Mapping[str, Any]],
    primary_labels: Sequence[str],
    errors: list[str],
) -> Mapping[str, Any]:
    cohort = source_plan.get("cohort")
    if not isinstance(cohort, Mapping):
        errors.append("source_plan.cohort must be an object")
        return {}

    actual_ids = list(source_records)
    cohort_ids = cohort.get("record_ids")
    if (
        not isinstance(cohort_ids, Sequence)
        or isinstance(cohort_ids, (str, bytes))
        or list(cohort_ids) != actual_ids
    ):
        errors.append(
            f"source_plan.cohort.record_ids={cohort_ids!r}, records sample_id order={actual_ids!r}"
        )

    groups: dict[str, list[str]] = {}
    animal_ids: set[str] = set()
    animal_an_units: set[tuple[str, int]] = set()
    for sample_id, record in source_records.items():
        animal = record.get("animal")
        anesthesia = record.get("anesthesia")
        if (
            not isinstance(animal, str)
            or not animal
            or isinstance(anesthesia, bool)
            or not isinstance(anesthesia, int)
        ):
            continue
        group_id = f"{animal}|{anesthesia}"
        groups.setdefault(group_id, []).append(sample_id)
        animal_ids.add(animal)
        animal_an_units.add((animal, anesthesia))

    expected_groups = cohort.get("expected_record_repeats_by_animal_an")
    if not isinstance(expected_groups, Mapping):
        errors.append("source_plan.cohort.expected_record_repeats_by_animal_an must be an object")
    elif dict(expected_groups) != groups:
        errors.append(
            "source_plan.cohort.expected_record_repeats_by_animal_an "
            f"does not match record animal/AN membership: expected={dict(expected_groups)!r}, actual={groups!r}"
        )

    for sample_id, record in source_records.items():
        animal = record.get("animal")
        anesthesia = record.get("anesthesia")
        if (
            not isinstance(animal, str)
            or isinstance(anesthesia, bool)
            or not isinstance(anesthesia, int)
        ):
            continue
        expected_repeats = record.get("expected_repeats_record_ids")
        actual_repeats = groups.get(f"{animal}|{anesthesia}", [])
        if (
            not isinstance(expected_repeats, Sequence)
            or isinstance(expected_repeats, (str, bytes))
            or list(expected_repeats) != actual_repeats
        ):
            errors.append(
                f"source_plan record {sample_id}.expected_repeats_record_ids="
                f"{expected_repeats!r}, actual animal/AN membership={actual_repeats!r}"
            )

    for key, observed in (
        ("record_count", len(source_records)),
        ("distinct_animals", len(animal_ids)),
        ("animal_an_units", len(animal_an_units)),
    ):
        _check_integer_count(cohort, key, observed, "source_plan.cohort", errors)
    if cohort.get("literal_primary_order") != list(primary_labels):
        errors.append(
            "source_plan.cohort.literal_primary_order differs from protocol primary_literal_labels"
        )
    return cohort


def _verify_fixed_slot_counts(
    cohort: Mapping[str, Any],
    contract: Mapping[str, Any],
    primary_labels: Sequence[str],
    records: Sequence[RecordAudit],
    total_anchors: int,
    animal_an_units: int,
    anchor_count_by_an: Mapping[int, int],
    record_label_counts: Mapping[str, int],
    errors: list[str],
) -> tuple[int, int, int, int]:
    anesthesia_count = len({record.anesthesia for record in records})
    record_slots = len(records) * len(primary_labels)
    episode_slots = total_anchors * len(primary_labels)
    animal_an_neuron_units = animal_an_units * len(primary_labels)
    an_neuron_strata = anesthesia_count * len(primary_labels)
    protocol_names = (
        ("fixed_record_neuron_slots", record_slots),
        ("fixed_episode_neuron_slots", episode_slots),
        ("fixed_animal_an_neuron_units", animal_an_neuron_units),
        ("fixed_an_neuron_strata", an_neuron_strata),
    )
    for key, observed in protocol_names:
        _check_integer_count(contract, key, observed, "protocol.data_and_unit_contract", errors)

    cohort_names = (
        ("record_neuron_slots", record_slots),
        ("episode_neuron_slots", episode_slots),
        ("animal_an_neuron_units", animal_an_neuron_units),
        ("anesthesia_neuron_strata", an_neuron_strata),
    )
    for key, observed in cohort_names:
        _check_integer_count(cohort, key, observed, "source_plan.cohort", errors)
    _check_integer_count(cohort, "record_anchor_count", total_anchors, "source_plan.cohort", errors)

    cohort_anchor_counts = cohort.get("record_anchors_by_anesthesia")
    if isinstance(cohort_anchor_counts, Mapping):
        normalized_anchor_counts: dict[int, int] = {}
        for key, count in cohort_anchor_counts.items():
            try:
                anesthesia = int(key)
            except (TypeError, ValueError):
                errors.append(f"invalid source_plan.cohort.record_anchors_by_anesthesia key {key!r}")
                continue
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                errors.append(
                    f"invalid source_plan.cohort anchor count for AN{anesthesia}: {count!r}"
                )
                continue
            normalized_anchor_counts[anesthesia] = count
        if normalized_anchor_counts != dict(anchor_count_by_an):
            errors.append(
                "source_plan.cohort.record_anchors_by_anesthesia "
                f"{normalized_anchor_counts!r} != recomputed {dict(anchor_count_by_an)!r}"
            )
    else:
        errors.append("source_plan.cohort.record_anchors_by_anesthesia must be an object")

    cohort_label_counts = cohort.get("record_label_counts")
    if not isinstance(cohort_label_counts, Mapping) or dict(cohort_label_counts) != dict(record_label_counts):
        errors.append(
            "source_plan.cohort.record_label_counts "
            f"{cohort_label_counts!r} != actual literal-ID counts {dict(record_label_counts)!r}"
        )
    return record_slots, episode_slots, animal_an_neuron_units, an_neuron_strata


def audit_source_plan(
    source_plan: Mapping[str, Any],
    window_plan: Mapping[str, Any],
    protocol: Mapping[str, Any],
    literal_ids_dir: str | Path,
) -> MetadataAuditReport:
    """Audit frozen metadata and current literal IDs, without opening any `.npy`.

    `literal_ids_dir` is the directory containing `<sample_id>.txt` files, e.g.
    the repository's shared `../data_ladder/c_elegans_salt/calcium_ids` path.
    The JSON label path is checked to end in `calcium_ids/<sample_id>.txt`, but
    file access is rooted only at this explicit argument.
    """
    if not isinstance(source_plan, Mapping) or not isinstance(window_plan, Mapping) or not isinstance(protocol, Mapping):
        raise MetadataAuditError("source_plan, window_plan, and protocol must be parsed JSON objects")
    errors: list[str] = []
    _verify_geometry_contract(source_plan, protocol, errors)
    source_contract = source_plan.get("source_contract")
    if not isinstance(source_contract, Mapping):
        errors.append("source_plan.source_contract must be an object")
        source_contract = {}
    else:
        for key in ("signal_path_template", "labels_path_template"):
            if not isinstance(source_contract.get(key), str):
                errors.append(f"source_plan.source_contract.{key} must be a string")
        if source_contract.get("dtype") != "float32":
            errors.append("source_plan.source_contract.dtype must be 'float32'")
    source_records = _records_by_id(source_plan.get("records"), "source_plan", errors)
    window_records = _records_by_id(window_plan.get("records"), "window_plan", errors)
    if set(source_records) != set(window_records):
        errors.append(
            "source_plan/window_plan sample_id sets differ: "
            f"source-only={sorted(set(source_records) - set(window_records))}, "
            f"window-only={sorted(set(window_records) - set(source_records))}"
        )

    contract = protocol.get("data_and_unit_contract")
    if not isinstance(contract, Mapping):
        errors.append("protocol.data_and_unit_contract must be an object")
        contract = {}
    primary_labels = contract.get("primary_literal_labels")
    if (
        not isinstance(primary_labels, Sequence)
        or isinstance(primary_labels, (str, bytes))
        or not all(isinstance(label, str) and label for label in primary_labels)
        or len(set(primary_labels)) != len(primary_labels)
    ):
        errors.append("protocol primary_literal_labels must be unique nonempty strings")
        primary_labels = ()
    cohort = _verify_cohort_repeat_metadata(source_plan, source_records, primary_labels, errors)

    ids_root = Path(literal_ids_dir)
    record_results: list[RecordAudit] = []
    for sample_id, source_record in source_records.items():
        window_record = window_records.get(sample_id)
        if window_record is None:
            continue
        context = f"sample {sample_id}"
        try:
            frames_value = window_record["frames"]
            first_value = window_record["first_frame"]
            half_period_value = window_record["half_period_frames"]
            geometry = build_record_geometry(frames_value, first_value, half_period_value)
        except (KeyError, MetadataAuditError) as exc:
            errors.append(f"{context} cannot build geometry from window_plan: {exc}")
            continue

        _compare_record_metadata(source_record, window_record, geometry, context, errors)
        _planned_block_matches(source_record.get("P"), geometry.P, f"{context}.P", errors)
        _planned_block_matches(source_record.get("guard"), geometry.guard, f"{context}.guard", errors)
        planned_anchors = source_record.get("anchors")
        if not isinstance(planned_anchors, Sequence) or isinstance(planned_anchors, (str, bytes)):
            errors.append(f"{context}.anchors must be an array")
            planned_anchors = ()
        if len(planned_anchors) != geometry.anchor_count:
            errors.append(
                f"{context}.anchors has {len(planned_anchors)} entries, expected {geometry.N - 12}"
            )
        for position, (planned_anchor, expected_anchor) in enumerate(
            zip(planned_anchors, geometry.anchors)
        ):
            anchor_context = f"{context}.anchors[{position}]"
            if not isinstance(planned_anchor, Mapping):
                errors.append(f"{anchor_context} must be an object")
                continue
            if planned_anchor.get("anchor_index") != expected_anchor.anchor_index:
                errors.append(
                    f"{anchor_context}.anchor_index={planned_anchor.get('anchor_index')!r}, "
                    f"expected {expected_anchor.anchor_index}"
                )
            for block_name in ("H", "C", "F"):
                _planned_block_matches(
                    planned_anchor.get(block_name),
                    getattr(expected_anchor, block_name),
                    f"{anchor_context}.{block_name}",
                    errors,
                )
        f_c_checks, f_h_checks = _verify_planned_cross_anchor_identities(
            planned_anchors, geometry, context, errors
        )

        labels, label_digest, actual_label_count = _audit_literal_labels(
            source_record, sample_id, primary_labels, ids_root, context, errors
        )
        _verify_signal_metadata(
            source_record,
            source_contract,
            sample_id,
            geometry.frames,
            actual_label_count,
            context,
            errors,
        )
        animal = source_record.get("animal")
        anesthesia = source_record.get("anesthesia")
        if isinstance(animal, str) and isinstance(anesthesia, int) and not isinstance(anesthesia, bool):
            record_results.append(
                RecordAudit(
                    sample_id=sample_id,
                    animal=animal,
                    anesthesia=anesthesia,
                    geometry=geometry,
                    primary_label_rows=labels,
                    labels_sha256=label_digest,
                    F_equals_C_checks=f_c_checks,
                    F_equals_H_checks=f_h_checks,
                )
            )

    if len(source_records) != len(window_records):
        # The set mismatch above is already detailed; this catches incomplete lists
        # when malformed entries did not receive an indexable sample_id.
        errors.append("source_plan and window_plan record counts differ")

    record_count_expected = contract.get("source_plan_record_count")
    if isinstance(record_count_expected, int) and not isinstance(record_count_expected, bool):
        if len(source_records) != record_count_expected:
            errors.append(
                f"source_plan record count {len(source_records)} != protocol {record_count_expected}"
            )
    if len(record_results) != len(source_records):
        errors.append(f"only {len(record_results)} of {len(source_records)} source records were fully audited")

    total_anchors = sum(result.geometry.anchor_count for result in record_results)
    record_anchor_count_expected = contract.get("record_anchor_count")
    if isinstance(record_anchor_count_expected, int) and not isinstance(record_anchor_count_expected, bool):
        if total_anchors != record_anchor_count_expected:
            errors.append(
                f"total recomputed anchor count {total_anchors} != protocol {record_anchor_count_expected}"
            )
    observed_by_an: dict[int, int] = {}
    for result in record_results:
        observed_by_an[result.anesthesia] = observed_by_an.get(result.anesthesia, 0) + result.geometry.anchor_count
    expected_by_an = _expected_an_counts(contract, errors)
    if expected_by_an is not None and observed_by_an != expected_by_an:
        errors.append(
            f"recomputed anchor_count_by_AN={observed_by_an!r}, protocol={expected_by_an!r}"
        )

    distinct_animals = len({record.animal for record in record_results})
    animal_an_units = len({(record.animal, record.anesthesia) for record in record_results})
    for field, observed in (("distinct_animals", distinct_animals), ("animal_an_units", animal_an_units)):
        expected = contract.get(field)
        if isinstance(expected, int) and not isinstance(expected, bool) and observed != expected:
            errors.append(f"recomputed {field}={observed}, protocol={expected}")
    record_label_counts = {label: 0 for label in primary_labels}
    for record in record_results:
        for row in record.primary_label_rows:
            if row.status == "present":
                record_label_counts[row.label] += 1
    record_slots, episode_slots, animal_an_neuron_units, an_neuron_strata = _verify_fixed_slot_counts(
        cohort,
        contract,
        primary_labels,
        record_results,
        total_anchors,
        animal_an_units,
        observed_by_an,
        record_label_counts,
        errors,
    )

    if errors:
        raise MetadataAuditError(errors)
    return MetadataAuditReport(
        status=METADATA_ONLY_PASS,
        scope=METADATA_ONLY_SCOPE,
        records=tuple(record_results),
        distinct_animals=distinct_animals,
        animal_an_units=animal_an_units,
        total_anchors=total_anchors,
        record_neuron_slots=record_slots,
        episode_neuron_slots=episode_slots,
        fixed_animal_an_neuron_units=animal_an_neuron_units,
        fixed_an_neuron_strata=an_neuron_strata,
        record_label_counts=tuple((label, record_label_counts[label]) for label in primary_labels),
    )


def metadata_census(report: MetadataAuditReport) -> dict[str, object]:
    """Return JSON-ready metadata-only record/anchor census grouped by AN."""
    records_by_an: dict[int, list[dict[str, object]]] = {}
    anchor_count_by_an: dict[int, int] = {}
    for record in report.records:
        group = records_by_an.setdefault(record.anesthesia, [])
        group.append(
            {
                "sample_id": record.sample_id,
                "animal": record.animal,
                "anchor_count": record.geometry.anchor_count,
                "anchor_indices": [anchor.anchor_index for anchor in record.geometry.anchors],
            }
        )
        anchor_count_by_an[record.anesthesia] = (
            anchor_count_by_an.get(record.anesthesia, 0) + record.geometry.anchor_count
        )
    all_an = sorted(set(records_by_an) | set(anchor_count_by_an))
    return {
        "status": report.status,
        "scope": report.scope,
        "record_count": len(report.records),
        "distinct_animals": report.distinct_animals,
        "animal_an_units": report.animal_an_units,
        "total_anchor_count": report.total_anchors,
        "fixed_record_neuron_slots": report.record_neuron_slots,
        "fixed_episode_neuron_slots": report.episode_neuron_slots,
        "fixed_animal_an_neuron_units": report.fixed_animal_an_neuron_units,
        "fixed_an_neuron_strata": report.fixed_an_neuron_strata,
        "record_label_counts": dict(report.record_label_counts),
        "record_count_by_AN": {
            f"AN{anesthesia}": len(records_by_an.get(anesthesia, ())) for anesthesia in all_an
        },
        "anchor_count_by_AN": {
            f"AN{anesthesia}": anchor_count_by_an.get(anesthesia, 0) for anesthesia in all_an
        },
        "records_by_AN": {
            f"AN{anesthesia}": sorted(
                records_by_an.get(anesthesia, ()), key=lambda item: str(item["sample_id"])
            )
            for anesthesia in all_an
        },
    }

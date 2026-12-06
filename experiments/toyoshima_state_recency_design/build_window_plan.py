#!/usr/bin/env python3
"""Metadata-only builder for the E5 same-target window plan.

Reads the sealed dataset manifest geometry and the design protocol, then emits
the resolved per-record window plan and a structural validation receipt. It
never opens a neural array, reads Y, fits, scores, or inspects an outcome.

All geometry comes from protocol.json's E5.windows block through a closed
mapping from its declared expression tokens to one compiled arithmetic rule per
anchor. There is no eval/exec of protocol text and no second configuration
convention: if the protocol text changes, this builder fails loudly instead of
silently reinterpreting the design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

SCHEMA_PLAN = "toyoshima_state_recency_window_plan_v1"
SCHEMA_SPEC = "toyoshima_state_recency_window_spec_v1"
SCHEMA_VALIDATION = "toyoshima_state_recency_window_plan_validation_v1"
STATUS_PLAN = "METADATA_ONLY_NO_Y_NO_FIT_NO_SCORE"
STATUS_VALIDATION = "STRUCTURAL_VALIDATION_ONLY_NOT_SCIENTIFIC_ACCEPTANCE"

ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = ROOT / "protocol.json"
DEFAULT_DATASET_MANIFEST = ROOT.parent / "toyoshima_control_20261029" / "dataset" / "manifest.json"
DEFAULT_CASE_INDEX = ROOT.parent / "toyoshima_gain_kernel_20261030" / "reports" / "case_index.json"

# Closed token -> compiled rule binding. The keys are the only protocol
# expressions this builder accepts; the values are the single arithmetic rule
# each token means.
EARLY_TOKEN = "anchor_absolute_early"
MID_TOKEN = "anchor_midpoint_of_early_and_late"
LATE_TOKEN = "anchor_late_relative"

NOMINAL_FRAME_FLOOR = 100


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cycle_count(first_frame: float, half_period_frames: float, frames: int) -> int:
    return int(math.floor((frames - first_frame) / (2.0 * half_period_frames)))


def cycle_boundary(first_frame: float, half_period_frames: float, cycle: int) -> int:
    return int(math.floor(first_frame + cycle * 2.0 * half_period_frames))


def read_window_block(protocol: dict) -> dict:
    """Bind the protocol's canonical machine window_spec to compiled rules.

    protocol.json owns the geometry. This builder accepts only the closed id set
    it can execute directly and fails loudly on any drift; protocol text is
    never evaluated.
    """
    spec = protocol["E5"]["window_spec"]
    if spec.get("schema") != SCHEMA_SPEC:
        raise ValueError(f"unexpected window_spec schema: {spec.get('schema')!r}")
    if spec.get("cycle_unit") != "complete_cycles_zero_based_half_open":
        raise ValueError(f"unexpected cycle unit: {spec.get('cycle_unit')!r}")
    if spec.get("cycle_count") != {
        "formula_id": "complete_cycles_v1",
        "boundary_id": "cycle_boundary_v1",
    }:
        raise ValueError(f"unexpected cycle count contract: {spec.get('cycle_count')!r}")

    anchors = spec.get("anchors")
    if not isinstance(anchors, list) or [a.get("id") for a in anchors] != ANCHOR_ORDER:
        raise ValueError(f"window_spec anchors must be early/mid/late in order: {anchors!r}")
    by_id = {a["id"]: a for a in anchors}
    expected_anchor = {
        "early": {"expr_id": EARLY_TOKEN, "constant": 7},
        "mid": {"expr_id": MID_TOKEN},
        "late": {"expr_id": LATE_TOKEN, "offset_from_last_cycle": -2},
    }
    for anchor_id, required in expected_anchor.items():
        for field, value in required.items():
            if by_id[anchor_id].get(field) != value:
                raise ValueError(
                    f"window_spec anchor {anchor_id}.{field} changed: {by_id[anchor_id].get(field)!r}"
                )
    tokens = [EARLY_TOKEN, MID_TOKEN, LATE_TOKEN]

    if spec.get("assessment") != {"length_cycles": 2, "pairing": "T_j=[j,j+2)"}:
        raise ValueError(f"unexpected assessment contract: {spec.get('assessment')!r}")
    calibration = spec.get("calibration", {})
    if calibration.get("length_cycles") != 2:
        raise ValueError(f"unexpected calibration length: {calibration.get('length_cycles')!r}")
    if list(calibration.get("gap_cycles_from_cal_end_to_test_start", [])) != [1, 3, 5]:
        raise ValueError(f"unsupported calibration lag set: {calibration.get('gap_cycles_from_cal_end_to_test_start')!r}")
    if spec.get("onset_bridge") != {
        "id": "onset_bridge",
        "calibration": [0, 2],
        "scored_on": "identical_T_j",
    }:
        raise ValueError(f"unexpected onset bridge contract: {spec.get('onset_bridge')!r}")
    if spec.get("dedup") != {
        "rule": "exact_identical_cal_and_test",
        "anchor": "early",
        "ell": 5,
        "keep": "onset_bridge",
    }:
        raise ValueError(f"unexpected dedup contract: {spec.get('dedup')!r}")
    guard = spec.get("guard", {})
    if guard.get("cycles_after_calibration_end") != 1:
        raise ValueError(f"unexpected guard contract: {guard!r}")
    if int(spec.get("nominal_frame_floor", -1)) != NOMINAL_FRAME_FLOOR:
        raise ValueError(f"unexpected nominal frame floor: {spec.get('nominal_frame_floor')!r}")

    expected = spec.get("expected", {})
    expected_cells = int(expected.get("unique_cells_per_record", -1))
    expected_total = int(expected.get("total_cells", -1))
    if expected_cells != 11 or expected_total != 220:
        raise ValueError(
            f"protocol expectations changed ({expected_cells}/{expected_total}); "
            "builder must be revised before use"
        )

    return {
        "protocol_spec": spec,
        "tokens": tokens,
        "lags": [int(v) for v in calibration["gap_cycles_from_cal_end_to_test_start"]],
        "assessment_length_cycles": 2,
        "calibration_length_cycles": 2,
        "onset_calibration_cycles": [0, 2],
        "dedup": {"anchor": EARLY_TOKEN, "ell": 5, "keep": "onset_bridge"},
        "expected_unique_cells_per_record": expected_cells,
        "expected_total_cells": expected_total,
        "guard_cycles": 1,
        "nominal_frame_floor": NOMINAL_FRAME_FLOOR,
        "late_calibration_min_start_cycle": 4,
    }


def resolve_anchors(n_cycles: int, spec: dict) -> dict:
    """Single compiled rule per anchor token; no expression evaluation."""
    early = 7
    late = n_cycles - 2
    mid = (early + late) // 2
    out = {}
    for token in spec["tokens"]:
        if token == EARLY_TOKEN:
            out[token] = early
        elif token == MID_TOKEN:
            out[token] = mid
        elif token == LATE_TOKEN:
            out[token] = late
        else:  # pragma: no cover - guarded by read_window_block
            raise ValueError(token)
    return out


ANCHOR_IDS = {EARLY_TOKEN: "early", MID_TOKEN: "mid", LATE_TOKEN: "late"}
ANCHOR_ORDER = ["early", "mid", "late"]


def frame_span(row: dict, cycles: tuple[int, int]) -> list[int]:
    return [
        cycle_boundary(row["first_frame"], row["half_period_frames"], cycles[0]),
        cycle_boundary(row["first_frame"], row["half_period_frames"], cycles[1]),
    ]


def overlap_cycles(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def old_partition(n_cycles: int) -> dict:
    train_cycles = int(math.floor(2.0 * n_cycles / 3.0))
    return {
        "train_cycles": [0, train_cycles],
        "test_cycles": [train_cycles + 1, n_cycles],
    }


def build_record(row: dict, anchors: dict, spec: dict) -> dict:
    n_cycles = cycle_count(row["first_frame"], row["half_period_frames"], row["frames"])
    anchor_cycles = {ANCHOR_IDS[t]: c for t, c in anchors.items()}
    lags = spec["lags"]
    onset = tuple(spec["onset_calibration_cycles"])
    guard_cycles = spec["guard_cycles"]
    old = old_partition(n_cycles)

    raw_cells = []
    for anchor_id in ANCHOR_ORDER:
        j = anchor_cycles[anchor_id]
        raw_cells.append(
            {
                "anchor_id": anchor_id,
                "arm_id": "onset_bridge",
                "calibration_cycles": list(onset),
                "assessment_cycles": [j, j + spec["assessment_length_cycles"]],
            }
        )
        for ell in lags:
            raw_cells.append(
                {
                    "anchor_id": anchor_id,
                    "arm_id": f"ell{ell}",
                    "ell": ell,
                    "calibration_cycles": [j - ell - spec["calibration_length_cycles"], j - ell],
                    "assessment_cycles": [j, j + spec["assessment_length_cycles"]],
                }
            )

    cells, duplicates = [], []
    seen = {}
    for raw in raw_cells:
        key = (tuple(raw["calibration_cycles"]), tuple(raw["assessment_cycles"]))
        if key in seen:
            duplicates.append(
                {
                    "duplicate_cell": f"{row['sample_id']}|{raw['anchor_id']}|{raw['arm_id']}",
                    "kept_cell": seen[key],
                    "alias_of": seen[key],
                    "reason": "identical calibration and assessment cycle intervals",
                }
            )
            continue
        cell_id = f"{row['sample_id']}|{raw['anchor_id']}|{raw['arm_id']}"
        raw["cell_id"] = cell_id
        raw["target_key"] = f"{row['sample_id']}|{raw['anchor_id']}"
        seen[key] = cell_id
        cells.append(raw)

    test_by_anchor = {}
    for cell in cells:
        test_by_anchor.setdefault(cell["anchor_id"], tuple(cell["assessment_cycles"]))

    for cell in cells:
        cal = tuple(cell["calibration_cycles"])
        test = tuple(cell["assessment_cycles"])
        cal_frames = frame_span(row, cal)
        test_frames = frame_span(row, test)
        gap_frames = cycle_boundary(row["first_frame"], row["half_period_frames"], test[0]) - (
            cycle_boundary(row["first_frame"], row["half_period_frames"], cal[1])
        )
        gap_cycles = gap_frames / (2.0 * row["half_period_frames"])
        guard = (cal[1], cal[1] + guard_cycles)
        cell.update(
            {
                "calibration_frames": cal_frames,
                "assessment_frames": test_frames,
                "gap_cycles_intended": cell.get("ell"),
                "gap_cycles_actual": round(gap_cycles, 9),
                "gap_frames": gap_frames,
                "unused_gap_cycles": [cal[1], test[0]],
                "unused_gap_frames": frame_span(row, (cal[1], test[0])),
                "guard_cycles": list(guard),
                "guard_frames": frame_span(row, guard),
                "nominal_calibration_frames": cal_frames[1] - cal_frames[0],
                "nominal_assessment_frames": test_frames[1] - test_frames[0],
                "chronology": {
                    "calibration_precedes_guard": cal[1] <= guard[0],
                    "guard_precedes_assessment": guard[1] <= test[0],
                    "guard_inside_gap": cal[1] <= guard[0] and guard[1] <= test[0],
                    "calibration_before_assessment": cal[1] <= test[0],
                    "guard_cycles": guard_cycles,
                    "extra_gap_cycles_beyond_guard": (test[0] - cal[1]) - guard_cycles,
                },
                "old_partition_cycles": {
                    "calibration_in_old_train": overlap_cycles(cal, tuple(old["train_cycles"])),
                    "calibration_in_old_test": overlap_cycles(cal, tuple(old["test_cycles"])),
                    "assessment_in_old_train": overlap_cycles(test, tuple(old["train_cycles"])),
                    "assessment_in_old_test": overlap_cycles(test, tuple(old["test_cycles"])),
                },
            }
        )

    # Cross-cell chronological reuse: calibration of one cell against another
    # anchor's assessment window. Allowed and flagged, never treated as holdout.
    for cell in cells:
        cal = tuple(cell["calibration_cycles"])
        reuse = []
        for other in cells:
            if other["cell_id"] == cell["cell_id"]:
                continue
            other_test = tuple(other["assessment_cycles"])
            shared = overlap_cycles(cal, other_test)
            if shared > 0:
                reuse.append(
                    {
                        "other_cell_id": other["cell_id"],
                        "other_assessment_cycles": list(other_test),
                        "overlap_cycles": shared,
                        "exact_identical_interval": cal == other_test,
                    }
                )
        cell["cross_cell_reuse"] = reuse
        cell["uses_own_assessment_as_calibration"] = cal == tuple(cell["assessment_cycles"])

    calibration_blocks = {}
    for cell in cells:
        key = tuple(cell["calibration_frames"])
        block = calibration_blocks.setdefault(
            key,
            {
                "calibration_key": f"{key[0]}-{key[1]}",
                "calibration_cycles": cell["calibration_cycles"],
                "calibration_frames": list(key),
                "nominal_frames": key[1] - key[0],
                "used_by": [],
            },
        )
        block["used_by"].append(cell["cell_id"])

    test_windows = {}
    for cell in cells:
        key = tuple(cell["assessment_frames"])
        block = test_windows.setdefault(
            key,
            {
                "assessment_key": f"{key[0]}-{key[1]}",
                "assessment_cycles": cell["assessment_cycles"],
                "assessment_frames": list(key),
                "nominal_frames": key[1] - key[0],
                "cells": [],
            },
        )
        block["cells"].append(cell["cell_id"])

    boundary_n = cycle_boundary(row["first_frame"], row["half_period_frames"], n_cycles)
    targets = []
    for anchor_id in ANCHOR_ORDER:
        target_key = f"{row['sample_id']}|{anchor_id}"
        targets.append(
            {
                "target_key": target_key,
                "anchor_id": anchor_id,
                "anchor_cycle": anchor_cycles[anchor_id],
                "assessment_cycles": next(
                    c["assessment_cycles"] for c in cells if c["anchor_id"] == anchor_id
                ),
                "assessment_frames": next(
                    c["assessment_frames"] for c in cells if c["anchor_id"] == anchor_id
                ),
                "cells": [c["cell_id"] for c in cells if c["anchor_id"] == anchor_id],
                "aliases": [
                    {
                        "alias_cell_id": d["duplicate_cell"],
                        "canonical_cell_id": d["kept_cell"],
                        "note": "deduplicated alias; resolve to the canonical cell instead of scoring twice",
                    }
                    for d in duplicates
                    if d["duplicate_cell"].startswith(target_key + "|")
                ],
            }
        )
    return {
        "sample_id": row["sample_id"],
        "animal": row["animal"],
        "anesthesia": int(row["anesthesia"]),
        "fps": row["fps"],
        "first_frame": row["first_frame"],
        "half_period_frames": row["half_period_frames"],
        "frames": row["frames"],
        "N": n_cycles,
        "onset_delay_seconds": round(row["first_frame"] / row["fps"], 6),
        "onset_delay_note": "Row-clock inference from first_frame/fps. Metadata heterogeneity only, not a biological onset, drug onset, or causal label.",
        "prefix_stop_frame": min(int(math.floor(row["first_frame"])) - 1, int(math.floor(60.0 * row["fps"]))),
        "prefix_stop_seconds": round(
            min(int(math.floor(row["first_frame"])) - 1, int(math.floor(60.0 * row["fps"]))) / row["fps"], 6
        ),
        "prefix_stop_rule": "min(floor(first_frame)-1, floor(60*fps)) per the sealed prefix normalization rule; derived from metadata only",
        "last_cycle_boundary_frame": boundary_n,
        "tail_frames_outside_cycles": row["frames"] - boundary_n,
        "anchors": anchor_cycles,
        "targets": targets,
        "duplicates_removed": duplicates,
        "cells": cells,
        "unique_calibration_blocks": list(calibration_blocks.values()),
        "unique_assessment_windows": list(test_windows.values()),
        "old_partition_cycles": old,
        "counts": {
            "cells": len(cells),
            "unique_calibration_blocks": len(calibration_blocks),
            "unique_assessment_windows": len(test_windows),
        },
    }


def check_record(record: dict, spec: dict) -> dict:
    """Structural checks for one record. Returns status plus failed check ids."""
    failures = []
    n_cycles = record["N"]
    frames = record["frames"]
    ff = record["first_frame"]
    hp = record["half_period_frames"]

    if n_cycles < 13:
        failures.append("n_cycles_below_13")
    if record["counts"]["cells"] != spec["expected_unique_cells_per_record"]:
        failures.append("unexpected_cell_count")
    if record["counts"]["unique_assessment_windows"] != 3:
        failures.append("unexpected_assessment_window_count")
    if len(record["duplicates_removed"]) != 1:
        failures.append("unexpected_duplicate_count")
    if not any(d["duplicate_cell"].endswith("|early|ell5") for d in record["duplicates_removed"]):
        failures.append("duplicate_is_not_early_ell5")

    anchor_values = [record["anchors"][a] for a in ANCHOR_ORDER]
    if len(set(anchor_values)) != 3:
        failures.append("anchors_not_distinct")

    boundaries = [cycle_boundary(ff, hp, k) for k in range(n_cycles + 1)]
    if any(b < 0 or b > frames for b in boundaries):
        failures.append("cycle_boundary_out_of_bounds")
    if any(b2 <= b1 for b1, b2 in zip(boundaries, boundaries[1:])):
        failures.append("cycle_boundary_not_increasing")

    tests = sorted((tuple(w["assessment_cycles"]) for w in record["unique_assessment_windows"]))
    for left, right in zip(tests, tests[1:]):
        if left[1] > right[0]:
            failures.append("assessment_windows_overlap")

    calibration_length = spec["calibration_length_cycles"]
    assessment_length = spec["assessment_length_cycles"]
    by_id = {c["cell_id"]: c for c in record["cells"]}
    alias_by_cell = {d["duplicate_cell"]: d for d in record["duplicates_removed"]}

    for cell in record["cells"]:
        cal = cell["calibration_cycles"]
        test = cell["assessment_cycles"]
        if cal[0] < 0:
            failures.append("calibration_starts_before_record")
        if cal[1] - cal[0] != calibration_length:
            failures.append("calibration_not_two_cycles")
        if test[1] - test[0] != assessment_length:
            failures.append("assessment_not_two_cycles")
        if test[1] > n_cycles:
            failures.append("assessment_exceeds_cycles")
        chron = cell["chronology"]
        if not (chron["calibration_before_assessment"] and chron["guard_inside_gap"]):
            failures.append("cell_chronology_broken")
        if cell.get("uses_own_assessment_as_calibration"):
            failures.append("calibration_equals_own_assessment")
        if min(cell["nominal_calibration_frames"], cell["nominal_assessment_frames"]) < spec[
            "nominal_frame_floor"
        ]:
            failures.append("nominal_frame_floor_violated")

    # Real geometry over all nine local calibration-to-assessment edges per
    # record, including the deduplicated early ell=5 edge resolved through its
    # alias. The intended gap is an exact cycle identity; the native frame gap
    # may differ from 2*half_period*ell only by boundary floor rounding, i.e. at
    # most one frame plus float epsilon.
    local_edges = []
    for anchor_id in ANCHOR_ORDER:
        j = record["anchors"][anchor_id]
        for ell in spec["lags"]:
            cal = (j - ell - calibration_length, j - ell)
            test = (j, j + assessment_length)
            edge_id = f"{record['sample_id']}|{anchor_id}|ell{ell}"
            via_alias = edge_id not in by_id
            resolved = (
                alias_by_cell[edge_id]["kept_cell"] if via_alias and edge_id in alias_by_cell else edge_id
            )
            if via_alias:
                if edge_id not in alias_by_cell or resolved not in by_id:
                    failures.append("local_edge_alias_unresolved")
            gap_intended = test[0] - cal[1]
            if gap_intended != ell:
                failures.append("local_gap_intended_mismatch")
            if cal[0] < 0 or test[1] > n_cycles:
                failures.append("local_edge_out_of_bounds")
            native = cycle_boundary(ff, hp, test[0]) - cycle_boundary(ff, hp, cal[1])
            native_cycles = native / (2.0 * hp)
            err_frames = abs(native - 2.0 * hp * ell)
            if err_frames > 1.0 + 1e-9:
                failures.append("local_gap_frames_off_by_more_than_one")
            local_edges.append(
                {
                    "edge_id": edge_id,
                    "resolved_cell_id": resolved,
                    "via_alias": via_alias,
                    "anchor_cycle": j,
                    "ell": ell,
                    "calibration_cycles": list(cal),
                    "assessment_cycles": list(test),
                    "gap_cycles_intended": gap_intended,
                    "gap_cycles_native": round(native_cycles, 9),
                    "gap_error_cycles": round(abs(native_cycles - ell), 9),
                    "gap_frames_native": native,
                    "gap_frames_expected": 2.0 * hp * ell,
                    "gap_error_frames": round(err_frames, 9),
                }
            )
    if len(local_edges) != len(ANCHOR_ORDER) * len(spec["lags"]):
        failures.append("local_edge_count_unexpected")
    if not all(e["gap_cycles_intended"] == e["ell"] for e in local_edges):
        failures.append("local_gap_intended_not_exact")

    # Native bridge identities: late ell=1 reproduces recent->far, late onset
    # bridge reproduces early->far, both against the sealed old window rules.
    late = record["anchors"]["late"]
    recent = [n_cycles - 5, n_cycles - 3]
    far = [n_cycles - 2, n_cycles]
    early = [0, 2]
    late_ell1 = by_id.get(f"{record['sample_id']}|late|ell1")
    late_bridge = by_id.get(f"{record['sample_id']}|late|onset_bridge")
    bridge_recent = bool(
        late_ell1
        and late_ell1["calibration_cycles"] == recent
        and late_ell1["assessment_cycles"] == far
    )
    bridge_early = bool(
        late_bridge
        and late_bridge["calibration_cycles"] == early
        and late_bridge["assessment_cycles"] == far
    )
    if not bridge_recent:
        failures.append("native_recent_to_far_identity_broken")
    if not bridge_early:
        failures.append("native_early_to_far_identity_broken")

    # Same-target within contrast: every arm on one anchor shares identical
    # assessment bounds and identical old-partition context.
    same_target = True
    for anchor_id in ANCHOR_ORDER:
        group = [c for c in record["cells"] if c["anchor_id"] == anchor_id]
        bounds = {tuple(c["assessment_frames"]) for c in group}
        cycles = {tuple(c["assessment_cycles"]) for c in group}
        if len(bounds) != 1 or len(cycles) != 1:
            same_target = False
    if not same_target:
        failures.append("same_target_assessment_mismatch")

    late_cal_starts = [
        c["calibration_cycles"][0]
        for c in record["cells"]
        if c["anchor_id"] == "late" and c["arm_id"] != "onset_bridge"
    ]
    min_late_start = min(late_cal_starts) if late_cal_starts else None
    if min_late_start is not None and min_late_start < spec["late_calibration_min_start_cycle"]:
        failures.append("late_calibration_starts_too_early")

    gap_errors = [e["gap_error_cycles"] for e in local_edges]
    reuse_exact = sum(
        1
        for c in record["cells"]
        for r in c["cross_cell_reuse"]
        if r["exact_identical_interval"]
    )
    reuse_partial = sum(
        1
        for c in record["cells"]
        for r in c["cross_cell_reuse"]
        if not r["exact_identical_interval"]
    )
    distinct_exact = {
        (tuple(c["calibration_cycles"]), tuple(r["other_assessment_cycles"]))
        for c in record["cells"]
        for r in c["cross_cell_reuse"]
        if r["exact_identical_interval"]
    }
    distinct_partial = {
        (tuple(c["calibration_cycles"]), tuple(r["other_assessment_cycles"]))
        for c in record["cells"]
        for r in c["cross_cell_reuse"]
        if not r["exact_identical_interval"]
    }

    return {
        "sample_id": record["sample_id"],
        "N": n_cycles,
        "status": "VALID" if not failures else "REJECTED",
        "failed_checks": sorted(set(failures)),
        "min_nominal_window_frames": min(
            min(c["nominal_calibration_frames"], c["nominal_assessment_frames"])
            for c in record["cells"]
        ),
        "local_gap_edges": len(local_edges),
        "local_gap_edges_via_alias": sum(1 for e in local_edges if e["via_alias"]),
        "local_gap_alias_edges": [
            {
                "edge_id": e["edge_id"],
                "resolved_cell_id": e["resolved_cell_id"],
                "ell": e["ell"],
                "gap_cycles_intended": e["gap_cycles_intended"],
                "gap_error_frames": e["gap_error_frames"],
            }
            for e in local_edges
            if e["via_alias"]
        ],
        "local_gap_intended_exact": all(e["gap_cycles_intended"] == e["ell"] for e in local_edges),
        "max_gap_error_cycles": round(max(gap_errors), 9),
        "max_gap_error_frames": round(max(e["gap_error_frames"] for e in local_edges), 9),
        "native_bridge_recent_to_far": bridge_recent,
        "native_bridge_early_to_far": bridge_early,
        "dedup_alias_resolves": all(
            d["alias_of"] == d["kept_cell"]
            and any(c["cell_id"] == d["kept_cell"] for c in record["cells"])
            for d in record["duplicates_removed"]
        ),
        "cross_cell_reuse_exact_cell_test_events": reuse_exact,
        "cross_cell_reuse_partial_cell_test_events": reuse_partial,
        "cross_cell_reuse_exact_distinct_interval_pairs": len(distinct_exact),
        "cross_cell_reuse_partial_distinct_interval_pairs": len(distinct_partial),
        "late_calibration_min_start_cycle": min_late_start,
    }


def synthetic_anchor_probe(n_cycles: int, spec: dict) -> dict:
    """Evaluate the anchor rule at a boundary N without any record data."""
    anchors = resolve_anchors(n_cycles, spec)
    starts = [anchors[t] for t in (EARLY_TOKEN, MID_TOKEN, LATE_TOKEN)]
    tests = [(j, j + spec["assessment_length_cycles"]) for j in starts]
    ordered = sorted(tests)
    disjoint = all(left[1] <= right[0] for left, right in zip(ordered, ordered[1:]))
    distinct = len(set(starts)) == 3
    return {
        "synthetic_n_cycles": n_cycles,
        "anchor_cycles": {"early": starts[0], "mid": starts[1], "late": starts[2]},
        "assessment_cycles": [list(t) for t in tests],
        "anchors_distinct": distinct,
        "assessment_windows_disjoint": disjoint,
        "decision": "accepted" if (distinct and disjoint) else "rejected",
        "rejection_reason": None
        if (distinct and disjoint)
        else "three anchors cannot be placed with two-cycle disjoint assessment windows",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST)
    parser.add_argument("--case-index", type=Path, default=DEFAULT_CASE_INDEX)
    parser.add_argument("--plan-out", type=Path, default=ROOT / "window_plan.json")
    parser.add_argument("--validation-out", type=Path, default=ROOT / "design_validation.json")
    args = parser.parse_args(argv)

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    manifest = json.loads(args.dataset_manifest.read_text(encoding="utf-8"))
    case_index = json.loads(args.case_index.read_text(encoding="utf-8"))

    spec = read_window_block(protocol)
    e5_cohort = protocol["E5"]["cohort"]
    rows = {str(r["sample_id"]): r for r in manifest["records"]}

    primary_ids = [
        str(entry["case_key"]).split("/")[-1].removeprefix("sample_")
        for entry in case_index
        if str(entry["case_key"]).startswith("primary20/")
    ]
    excluded = [str(v) for v in protocol["evidence_boundary"]["primary20"]["excluded_sample_ids"]]
    expected_ids = sorted(k for k in rows if k not in excluded)
    if sorted(primary_ids) != expected_ids:
        raise ValueError("case_index primary20 ids do not match manifest ids minus protocol exclusions")

    records = []
    validations = []
    for sample_id in primary_ids:
        row = rows[sample_id]
        anchors = resolve_anchors(cycle_count(row["first_frame"], row["half_period_frames"], row["frames"]), spec)
        record = build_record(row, anchors, spec)
        records.append(record)
        validations.append(check_record(record, spec))

    n_values = [r["N"] for r in records]
    observed = {
        "records": len(records),
        "distinct_animals": len({r["animal"] for r in records}),
        "anesthesia0_records": sum(1 for r in records if r["anesthesia"] == 0),
        "anesthesia0_animals": len({r["animal"] for r in records if r["anesthesia"] == 0}),
        "anesthesia1_records": sum(1 for r in records if r["anesthesia"] == 1),
        "anesthesia1_animals": len({r["animal"] for r in records if r["anesthesia"] == 1}),
        "N_min_max": [min(n_values), max(n_values)],
        "total_cells": sum(v["status"] == "VALID" for v in validations) * spec["expected_unique_cells_per_record"],
        "unique_calibration_blocks": sum(r["counts"]["unique_calibration_blocks"] for r in records),
        "unique_assessment_windows": sum(r["counts"]["unique_assessment_windows"] for r in records),
    }

    declared_pairs = {
        "anesthesia0_records_animals": list(e5_cohort.get("an0_records_animals", [])),
        "anesthesia1_records_animals": list(e5_cohort.get("an1_records_animals", [])),
        "records": e5_cohort.get("records"),
        "distinct_animals": e5_cohort.get("distinct_animals"),
    }
    cohort_discrepancies = []
    if declared_pairs["anesthesia0_records_animals"] != [observed["anesthesia0_records"], observed["anesthesia0_animals"]]:
        cohort_discrepancies.append(
            {
                "field": "E5.cohort.an0_records_animals",
                "declared": declared_pairs["anesthesia0_records_animals"],
                "observed_metadata": [observed["anesthesia0_records"], observed["anesthesia0_animals"]],
                "note": "Manifest truth for the primary20 set; recorded, not silently corrected.",
            }
        )
    if declared_pairs["anesthesia1_records_animals"] != [observed["anesthesia1_records"], observed["anesthesia1_animals"]]:
        cohort_discrepancies.append(
            {
                "field": "E5.cohort.an1_records_animals",
                "declared": declared_pairs["anesthesia1_records_animals"],
                "observed_metadata": [observed["anesthesia1_records"], observed["anesthesia1_animals"]],
                "note": "Manifest truth for the primary20 set; recorded, not silently corrected.",
            }
        )
    if declared_pairs["records"] != observed["records"]:
        cohort_discrepancies.append(
            {"field": "E5.cohort.records", "declared": declared_pairs["records"], "observed_metadata": observed["records"]}
        )
    if declared_pairs["distinct_animals"] != observed["distinct_animals"]:
        cohort_discrepancies.append(
            {
                "field": "E5.cohort.distinct_animals",
                "declared": declared_pairs["distinct_animals"],
                "observed_metadata": observed["distinct_animals"],
            }
        )

    all_valid = all(v["status"] == "VALID" for v in validations)
    total_cells = sum(r["counts"]["cells"] for r in records)

    plan = {
        "schema": SCHEMA_PLAN,
        "status": STATUS_PLAN,
        "window_spec": {
            "schema": SCHEMA_SPEC,
            "source": "protocol.json E5.window_spec (canonical contract, emitted verbatim)",
            "protocol_spec": spec["protocol_spec"],
            "resolved_rules": {
                "early": "j=7",
                "mid": "j=(7+(N-2))//2 = (N+5)//2",
                "late": "j=N-2",
                "assessment": "T_j=[j,j+2)",
                "local_calibration": "C(j,ell)=[j-ell-2,j-ell) for ell in [1,3,5]",
                "onset_bridge": "C0=[0,2) on every T_j",
                "dedup": "early ell5 == onset_bridge on T_7; keep onset_bridge, record alias",
                "guard": "first cycle of the unused gap: [cal_end,cal_end+1)",
                "unused_gap": "[cal_end,test_start), fully excluded from calibration and assessment",
            },
            "cell_id_format": "sample_id|anchor_id|arm_id",
            "target_key_format": "sample_id|anchor_id",
            "arm_ids": ["onset_bridge", *[f"ell{v}" for v in spec["lags"]]],
            "contrast_keys": {
                "within_target": "all cells sharing one target_key",
                "R_same_target": "late ell5 vs late ell1 on identical assessment bounds",
                "D_same_target": "late ell1 and late ell5 on identical assessment bounds before arm-specific support",
                "native_bridges": ["late ell1 = recent->far", "late onset_bridge = early->far"],
            },
        },
        "inputs": {
            "protocol": str(args.protocol.relative_to(ROOT)),
            "protocol_sha256": sha256_file(args.protocol),
            "dataset_manifest": str(args.dataset_manifest.relative_to(ROOT.parent)),
            "dataset_manifest_sha256": sha256_file(args.dataset_manifest),
            "case_index": str(args.case_index.relative_to(ROOT.parent)),
            "case_index_sha256": sha256_file(args.case_index),
        },
        "cohort": observed,
        "onset_metadata": {
            "field": "onset_delay_seconds",
            "groups": {
                str(seconds): sorted(r["sample_id"] for r in records if r["onset_delay_seconds"] == seconds)
                for seconds in sorted({r["onset_delay_seconds"] for r in records})
            },
            "prefix_stop_frames_min_max": [
                min(r["prefix_stop_frame"] for r in records),
                max(r["prefix_stop_frame"] for r in records),
            ],
            "prefix_stop_seconds_min_max": [
                min(r["prefix_stop_seconds"] for r in records),
                max(r["prefix_stop_seconds"] for r in records),
            ],
            "note": "Nominal onset delay and prefix-stop length differ across records. This is row-clock metadata heterogeneity derived from first_frame and fps; it is not a biological onset measurement, not a drug or anesthesia effect, and must never be used to explain an N difference or a window result as causation.",
        },
        "records": records,
        "totals": {
            "records": len(records),
            "cells": total_cells,
            "unique_calibration_blocks": observed["unique_calibration_blocks"],
            "unique_assessment_windows": observed["unique_assessment_windows"],
            "duplicates_removed": sum(len(r["duplicates_removed"]) for r in records),
            "records_valid": sum(v["status"] == "VALID" for v in validations),
            "records_rejected": sum(v["status"] != "VALID" for v in validations),
        },
        "interpretation": [
            "Metadata and nominal row-clock geometry only; nominal frames are not channel valid support.",
            "Cross-cell chronological reuse is allowed and flagged; this plan is not a global holdout.",
            "Cells, windows, frames, and channels are not independent animals; animal is the reporting unit.",
            "No Y, fit, score, support mask, rank, or outcome was read or computed.",
        ],
    }

    checks = [
        {
            "id": "cohort_ids_exact",
            "passed": sorted(primary_ids) == sorted(k for k in rows if k not in excluded),
            "observed": len(primary_ids),
        },
        {
            "id": "records_all_valid",
            "passed": all_valid,
            "observed": f"{sum(v['status'] == 'VALID' for v in validations)}/{len(validations)}",
        },
        {
            "id": "cell_total_expected",
            "passed": total_cells == spec["expected_total_cells"],
            "observed": total_cells,
            "expected": spec["expected_total_cells"],
        },
        {
            "id": "per_record_cell_count",
            "passed": all(r["counts"]["cells"] == spec["expected_unique_cells_per_record"] for r in records),
            "observed": sorted({r["counts"]["cells"] for r in records}),
        },
        {
            "id": "assessment_windows_disjoint",
            "passed": all(
                all(
                    left[1] <= right[0]
                    for left, right in zip(
                        sorted(tuple(w["assessment_cycles"]) for w in r["unique_assessment_windows"]),
                        sorted(tuple(w["assessment_cycles"]) for w in r["unique_assessment_windows"])[1:],
                    )
                )
                for r in records
            ),
        },
        {
            "id": "all_boundaries_in_bounds",
            "passed": all(
                all(
                    0
                    <= cycle_boundary(r["first_frame"], r["half_period_frames"], k)
                    <= r["frames"]
                    for k in range(r["N"] + 1)
                )
                for r in records
            ),
        },
        {
            "id": "nominal_frame_floor",
            "passed": all(v["min_nominal_window_frames"] >= spec["nominal_frame_floor"] for v in validations),
            "observed_min": min(v["min_nominal_window_frames"] for v in validations),
            "threshold": spec["nominal_frame_floor"],
            "caveat": "Nominal row-clock frames only; channel valid support and rank are unchecked.",
        },
        {
            "id": "gap_equals_ell",
            "passed": all(
                v["local_gap_edges"] == len(ANCHOR_ORDER) * len(spec["lags"])
                and v["local_gap_intended_exact"]
                and v["max_gap_error_frames"] <= 1.0 + 1e-9
                for v in validations
            ),
            "observed_edges_per_record": sorted({v["local_gap_edges"] for v in validations}),
            "observed_edges_via_alias_per_record": sorted({v["local_gap_edges_via_alias"] for v in validations}),
            "observed_max_error_cycles": max(v["max_gap_error_cycles"] for v in validations),
            "observed_max_error_frames": max(v["max_gap_error_frames"] for v in validations),
            "note": "All nine local edges per record are checked, including the deduplicated early ell=5 edge resolved through its alias. The cycle gap test_start-cal_end must equal ell exactly; the native floor-boundary gap may differ from 2*half_period*ell by at most one frame.",
        },
        {
            "id": "native_bridge_identities",
            "passed": all(v["native_bridge_recent_to_far"] and v["native_bridge_early_to_far"] for v in validations),
        },
        {
            "id": "same_target_within_contrast",
            "passed": not any("same_target_assessment_mismatch" in v["failed_checks"] for v in validations),
            "note": "Identical assessment cycle and frame bounds for every arm sharing an anchor.",
        },
        {
            "id": "per_cell_chronology",
            "passed": not any("cell_chronology_broken" in v["failed_checks"] for v in validations),
        },
        {
            "id": "onset_duplicate_removed_once",
            "passed": all(len(r["duplicates_removed"]) == 1 for r in records),
        },
        {
            "id": "late_calibration_min_start",
            "passed": all(
                v["late_calibration_min_start_cycle"] is None
                or v["late_calibration_min_start_cycle"] >= spec["late_calibration_min_start_cycle"]
                for v in validations
            ),
            "observed_min": min(
                v["late_calibration_min_start_cycle"]
                for v in validations
                if v["late_calibration_min_start_cycle"] is not None
            ),
        },
        {
            "id": "dedup_alias_resolves_to_canonical_cell",
            "passed": all(v["dedup_alias_resolves"] for v in validations),
            "note": "The early ell5 duplicate stays addressable as an alias of the early onset_bridge cell so a diagnostic age comparison can resolve it without a second score.",
        },
        {
            "id": "onset_and_prefix_metadata_recorded",
            "passed": all(
                r["onset_delay_seconds"] > 0
                and 30 <= r["prefix_stop_frame"] < r["first_frame"]
                for r in records
            ),
            "observed_onset_delay_seconds": sorted({r["onset_delay_seconds"] for r in records}),
            "observed_prefix_stop_frames": [
                min(r["prefix_stop_frame"] for r in records),
                max(r["prefix_stop_frame"] for r in records),
            ],
            "note": "Metadata only; onset delay is inferred from the row clock and is not a biological onset or causal label.",
        },
        {
            "id": "target_keys_unique_and_three_per_record",
            "passed": all(
                len({t["target_key"] for t in r["targets"]}) == 3
                and all(t["cells"] for t in r["targets"])
                for r in records
            ),
        },
    ]

    synthetic = [synthetic_anchor_probe(13, spec), synthetic_anchor_probe(12, spec)]
    synthetic_checks = [
        {
            "id": "n13_three_disjoint_anchors",
            "passed": synthetic[0]["decision"] == "accepted",
            "observed": synthetic[0],
        },
        {
            "id": "n12_explicitly_rejected",
            "passed": synthetic[1]["decision"] == "rejected",
            "observed": synthetic[1],
            "note": "Records below the usable minimum must be rejected explicitly, never silently dropped.",
        },
    ]

    failed = [c["id"] for c in checks + synthetic_checks if not c["passed"]]
    validation = {
        "schema": SCHEMA_VALIDATION,
        "status": STATUS_VALIDATION,
        "inputs": plan["inputs"],
        "summary": {
            "records": len(records),
            "records_valid": sum(v["status"] == "VALID" for v in validations),
            "records_rejected": sum(v["status"] != "VALID" for v in validations),
            "cells": total_cells,
            "checks_total": len(checks) + len(synthetic_checks),
            "checks_failed": failed,
        },
        "checks": checks,
        "synthetic_boundary_cases": synthetic,
        "synthetic_boundary_checks": synthetic_checks,
        "cohort_declaration_cross_check": {
            "declared": declared_pairs,
            "observed_metadata": observed,
            "discrepancies": cohort_discrepancies,
        },
        "per_record_status": validations,
        "fractional_boundary_evidence": {
            "fps_range": [min(r["fps"] for r in records), max(r["fps"] for r in records)],
            "half_period_frames_range": [
                min(r["half_period_frames"] for r in records),
                max(r["half_period_frames"] for r in records),
            ],
            "max_gap_error_cycles": max(v["max_gap_error_cycles"] for v in validations),
            "max_gap_error_frames": max(v["max_gap_error_frames"] for v in validations),
            "rule": "b(k)=floor(first_frame+k*2*half_period_frames); cycle spans are non-integer, so floor rounding is applied per boundary.",
        },
        "cross_cell_reuse_policy": {
            "allowed": True,
            "not_a_global_holdout": True,
            "exact_distinct_interval_pairs": sum(
                v["cross_cell_reuse_exact_distinct_interval_pairs"] for v in validations
            ),
            "partial_distinct_interval_pairs": sum(
                v["cross_cell_reuse_partial_distinct_interval_pairs"] for v in validations
            ),
            "exact_cell_test_events": sum(
                v["cross_cell_reuse_exact_cell_test_events"] for v in validations
            ),
            "partial_cell_test_events": sum(
                v["cross_cell_reuse_partial_cell_test_events"] for v in validations
            ),
            "records_with_exact_reuse": sum(
                1 for v in validations if v["cross_cell_reuse_exact_distinct_interval_pairs"]
            ),
            "records_with_partial_reuse": sum(
                1 for v in validations if v["cross_cell_reuse_partial_distinct_interval_pairs"]
            ),
            "detail": "Calibration blocks may coincide with another anchor's assessment window. Cells are flagged, not removed, and must never be described as an independent holdout. An event counts one cell paired with one other cell's assessment window; a distinct interval pair collapses the arms that share a calibration block and the arms that share an assessment window.",
        },
        "unchecked_by_design": [
            "channel valid support per window",
            "arm-specific rank, variance, and estimability",
            "fit success, losses, gains, age contrasts",
            "noise floor and any biological or mechanistic claim",
        ],
        "non_claims": [
            "Structural validation only; not a scientific acceptance, preregistration, or hypothesis decision.",
            "Nominal frame floors do not imply usable channel support.",
            "The primary20 cohort is already exposed; any future fit remains exploratory follow-up.",
        ],
    }

    args.plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    args.validation_out.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(
        {
            "status": STATUS_VALIDATION,
            "plan": str(Path(args.plan_out).resolve().relative_to(ROOT.parent)),
            "validation": str(Path(args.validation_out).resolve().relative_to(ROOT.parent)),
            "records": len(records),
            "cells": total_cells,
            "checks_failed": failed,
            "cohort_discrepancies": [d["field"] for d in cohort_discrepancies],
        },
        indent=2,
    ))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

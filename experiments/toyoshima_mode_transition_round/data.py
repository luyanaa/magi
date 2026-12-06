"""Data, geometry, feature, cache and aggregation contract for the frozen
Toyoshima continuous RIMR/RMED mode-transition design.

This module is the execution-side half of the round.  It performs no model
fit and produces no scientific score.  It:

* verifies the frozen design manifest and every metadata pin;
* verifies complete processed-``.npy`` file bytes (header + array data)
  against ``source_plan.records[].signal.sha256`` before any response value is
  interpreted;
* reuses the frozen metadata-only preflight's pure geometry / panel / roster /
  weight functions instead of re-implementing them;
* extracts the fixed two-channel 10-second window means in float64;
* assembles the prediction rows and the five-column shared context
  (``g`` is supplied by the model backend's background observer);
* defines the deterministic fit-job / cache-key contract for the 83 unique
  two-held-out source pools and the 19 outer final pools;
* aggregates paired per-row scores on the fixed registered support without
  renormalising a missing row away.

All scientific constants come from the frozen protocol.  Nothing here may be
changed to fit the data.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import os
import types
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN_DIR = ROOT / "experiments" / "toyoshima_mode_transition_design"
PROTOCOL_PATH = FROZEN_DIR / "protocol.json"
DESIGN_PATH = FROZEN_DIR / "DESIGN.zh-CN.md"
FREEZE_MANIFEST_PATH = FROZEN_DIR / "freeze_manifest.json"
PREFLIGHT_PATH = FROZEN_DIR / "preflight.py"

SOURCE_PLAN_REL = "experiments/toyoshima_state_sufficiency/source_plan.json"
CONTRACT_REL = "experiments/toyoshima_observable_state/data_contract/contract.json"
RECORD_MANIFEST_REL = "../data_ladder/c_elegans_salt/manifest.csv"
INVENTORY_REL = "experiments/toyoshima_mode_transition_design/inventory.json"

# Frozen protocol file hash pinned by the freeze manifest.
FROZEN_PROTOCOL_SHA256 = "68375a5cdb915399c7b609a0732fcd680a105783549a3ca76a7989ecd3a46c49"
FROZEN_DESIGN_SHA256 = "e3e4bcb9cabfcefa04f32a8bd64b5065d9e75d239e94d4b79fa1cc8ce1e3a5ff"

PANEL_LABELS = ("RIMR", "RMED")

STATUS_OBSERVED = "observed"
STATUS_SCORED = "scored"
STATUS_UNSUPPORTED_PANEL = "unsupported_joint_panel_missing_RIMR"
STATUS_EMPTY_WINDOW = "empty_window"
STATUS_NONFINITE_WINDOW = "nonfinite_window"
STATUS_INSUFFICIENT_SOURCE = "insufficient_source_animals_for_nested_G_crossfit"
STATUS_G_FAILURE = "g_background_failure"
STATUS_NONFINITE_SOURCE_MOMENTS = "nonfinite_source_mean_or_variance"
STATUS_GMM_NO_VALID_START = "gmm_no_valid_start"
STATUS_INNER_CV_FAILURE = "inner_cv_failure"
STATUS_NONFINITE_LOG_DENSITY = "nonfinite_conditional_log_density"

# GMM policy fixed by the frozen protocol.
K_COMPONENTS = 2
GMM_SEEDS = tuple(range(8))
ETA_GRID = (0.05, 0.10, 0.25, 0.50, 1.00)
RHO_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)
EM_MAX_ITERATIONS = 500
EM_TOLERANCE = 1e-8
MIXTURE_WEIGHT_MIN = 0.05
MIXTURE_WEIGHT_MAX = 0.95

MODELS = ("Mb", "Mt", "P")
ANESTHESIA_STRATA = ("0", "1")


class PipelineError(RuntimeError):
    """A contract violation that must never be silently repaired."""


# ---------------------------------------------------------------------------
# I/O helpers and the frozen preflight module
# ---------------------------------------------------------------------------


def project_path(relative: str) -> Path:
    """Resolve a repo-root-relative path declared by the frozen contracts."""
    return (ROOT / relative).resolve()


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


@functools.lru_cache(maxsize=1)
def frozen_preflight() -> types.ModuleType:
    """Execute the frozen preflight source as a module without writing bytecode.

    Importing through a ``SourceFileLoader`` would create ``__pycache__`` inside
    the frozen design directory.  Compiling the exact source text keeps that
    directory byte-for-byte untouched while reusing its pure functions.
    """
    source = PREFLIGHT_PATH.read_text(encoding="utf-8")
    module = types.ModuleType("toyoshima_mode_transition_frozen_preflight")
    module.__file__ = str(PREFLIGHT_PATH)
    module.__dict__["__builtins__"] = __builtins__
    exec(compile(source, str(PREFLIGHT_PATH), "exec"), module.__dict__)
    return module


def sha256_file(path: Path) -> str:
    """SHA-256 over the complete file bytes (the frozen rule)."""
    return frozen_preflight().sha256_file(Path(path))


def read_labels(path: Path) -> list[str]:
    return frozen_preflight().read_labels(Path(path))


def write_create_only(path: Path, payload: Any, *, overwrite: bool = False) -> str:
    """Write canonical JSON, refusing to clobber an existing artifact."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise PipelineError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False,
                      allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Frozen design verification
# ---------------------------------------------------------------------------


def verify_frozen_design(protocol: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verify the freeze manifest, the frozen protocol hash and every pin.

    Returns a receipt-shaped dict.  Raises :class:`PipelineError` on any
    mismatch; a partially verified design is never usable.
    """
    manifest = read_json(FREEZE_MANIFEST_PATH)
    if manifest.get("schema") != "toyoshima_mode_transition_freeze_manifest_v1":
        raise PipelineError("unexpected freeze manifest schema")
    manifest_sha = sha256_file(FREEZE_MANIFEST_PATH)

    rows: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        path = project_path(str(entry["path"]))
        if not path.is_file():
            raise PipelineError(f"frozen artifact missing: {entry['path']}")
        actual = sha256_file(path)
        matched = actual == str(entry["sha256"])
        rows.append({
            "path": str(entry["path"]),
            "role": str(entry.get("role", "")),
            "declared_sha256": str(entry["sha256"]),
            "actual_sha256": actual,
            "matched": matched,
        })
        if not matched:
            raise PipelineError(f"frozen artifact hash mismatch: {entry['path']}")

    protocol_sha = sha256_file(PROTOCOL_PATH)
    if protocol_sha != FROZEN_PROTOCOL_SHA256:
        raise PipelineError(
            "frozen protocol sha256 mismatch: "
            f"{protocol_sha} != {FROZEN_PROTOCOL_SHA256}"
        )
    design_sha = sha256_file(DESIGN_PATH)
    if design_sha != FROZEN_DESIGN_SHA256:
        raise PipelineError("frozen design sha256 mismatch")
    declared_protocol_sha = str(manifest["protocol"]["frozen_file_sha256"])
    if declared_protocol_sha != protocol_sha:
        raise PipelineError("freeze manifest protocol hash disagrees with the file")

    if protocol is None:
        protocol = read_json(PROTOCOL_PATH)
    pins = protocol["input_artifacts"]["sha256_pins"]
    pin_paths = {
        "source_plan_expected_and_actual_sha256": SOURCE_PLAN_REL,
        "signal_contract_actual_sha256_from_inventory_inputs": CONTRACT_REL,
        "record_manifest_actual_sha256_from_inventory_inputs": RECORD_MANIFEST_REL,
        "metadata_inventory_actual_sha256": INVENTORY_REL,
    }
    if set(pins) != set(pin_paths):
        raise PipelineError(f"unexpected protocol pin key set: {sorted(pins)}")
    pin_rows: list[dict[str, Any]] = []
    for key, relative in pin_paths.items():
        path = project_path(relative)
        if not path.is_file():
            raise PipelineError(f"pinned input missing: {relative}")
        actual = sha256_file(path)
        matched = actual == str(pins[key])
        pin_rows.append({
            "pin": key,
            "path": relative,
            "declared_sha256": str(pins[key]),
            "actual_sha256": actual,
            "matched": matched,
        })
        if not matched:
            raise PipelineError(f"metadata pin mismatch: {key}")

    return {
        "schema": "toyoshima_mode_transition_round_design_verification_v1",
        "status": "verified",
        "frozen_utc": manifest.get("frozen_utc"),
        "freeze_manifest_sha256": manifest_sha,
        "freeze_manifest_note": (
            "The manifest's own completion/closure metadata may be updated by an "
            "external owner; this receipt records the exact manifest bytes read. "
            "Acceptance requires the 12 artifact pins, the frozen protocol hash and "
            "the scientific core comparison to stay unchanged."
        ),
        "protocol_sha256": protocol_sha,
        "design_sha256": design_sha,
        "freeze_manifest_files": rows,
        "freeze_manifest_file_count": len(rows),
        "metadata_pins": pin_rows,
        "metadata_pin_count": len(pin_rows),
        "note": (
            "Read-only verification of the frozen design; the metadata preflight's "
            "historical no-response-read flags are unchanged."
        ),
    }


# ---------------------------------------------------------------------------
# Input verification: complete .npy file bytes, then labels
# ---------------------------------------------------------------------------


def _load_source_plan() -> dict[str, Any]:
    plan = read_json(project_path(SOURCE_PLAN_REL))
    if plan.get("status") != "METADATA_ONLY_NO_Y_VALUES_NO_FEATURES":
        raise PipelineError("unexpected source-plan status")
    return plan


def _plan_records(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(record) for record in plan["records"]]


def verify_inputs(
    protocol: Mapping[str, Any],
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify every processed signal file end-to-end, then every label file.

    The complete ``.npy`` bytes (header *and* array data) are hashed and
    compared with ``source_plan.records[].signal.sha256``.  Only after all 20
    signals and all 20 label files match may the caller open the arrays.
    """
    if plan is None:
        plan = _load_source_plan()
    cohort = [str(record_id) for record_id in protocol["cohort_and_panel"]["record_ids"]]
    records = {str(record["sample_id"]): record for record in _plan_records(plan)}
    if sorted(records) != sorted(cohort):
        raise PipelineError("source-plan records disagree with the frozen cohort")

    signal_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for record_id in cohort:
        record = records[record_id]
        signal_path = project_path(str(record["signal"]["path"]))
        if not signal_path.is_file():
            raise PipelineError(f"signal missing for record {record_id}")
        actual_signal = sha256_file(signal_path)
        declared_signal = str(record["signal"]["sha256"])
        matched = actual_signal == declared_signal
        signal_rows.append({
            "record_id": record_id,
            "path": str(record["signal"]["path"]),
            "declared_sha256": declared_signal,
            "actual_sha256": actual_signal,
            "file_bytes": int(signal_path.stat().st_size),
            "matched": matched,
        })
        if not matched:
            raise PipelineError(f"signal full-file hash mismatch: record {record_id}")

        labels_path = project_path(str(record["labels"]["path"]))
        if not labels_path.is_file():
            raise PipelineError(f"labels missing for record {record_id}")
        actual_labels = sha256_file(labels_path)
        declared_labels = str(record["labels"]["sha256"])
        labels_matched = actual_labels == declared_labels
        labels = read_labels(labels_path)
        expected_lines = int(record["labels"]["line_count"])
        labels_ok = (
            labels_matched
            and len(labels) == expected_lines
            and len(set(labels)) == len(labels)
            and all(line != "" for line in labels)
        )
        label_rows.append({
            "record_id": record_id,
            "path": str(record["labels"]["path"]),
            "declared_sha256": declared_labels,
            "actual_sha256": actual_labels,
            "line_count": len(labels),
            "declared_line_count": expected_lines,
            "matched": labels_ok,
        })
        if not labels_ok:
            raise PipelineError(f"labels hash/count mismatch: record {record_id}")

    return {
        "schema": "toyoshima_mode_transition_round_input_receipt_v1",
        "status": "verified",
        "signal_file_count": len(signal_rows),
        "label_file_count": len(label_rows),
        "signals": signal_rows,
        "labels": label_rows,
        "policy": (
            "SHA-256 over complete .npy file bytes (header plus array data) before "
            "np.load; no raw movie/YFP/CFP access; historical metadata not-read flags "
            "are not rewritten."
        ),
    }


def _open_signal(record: Mapping[str, Any]) -> np.ndarray:
    path = project_path(str(record["signal"]["path"]))
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    declared = record["signal"]
    if str(array.dtype) != str(declared["dtype"]):
        raise PipelineError(f"signal dtype mismatch: record {record['sample_id']}")
    if list(array.shape) != [int(dim) for dim in declared["shape"]]:
        raise PipelineError(f"signal shape mismatch: record {record['sample_id']}")
    if array.ndim != 2:
        raise PipelineError(f"signal must be 2-D channel-first: record {record['sample_id']}")
    if array.shape[1] != int(record["frames"]):
        raise PipelineError(f"signal frame axis mismatch: record {record['sample_id']}")
    return array


# ---------------------------------------------------------------------------
# Cohort tables: labels, panel support, canonical geometry
# ---------------------------------------------------------------------------


def cohort_tables(
    protocol: Mapping[str, Any],
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the read-only metadata tables by reusing the frozen preflight."""
    pre = frozen_preflight()
    if plan is None:
        plan = _load_source_plan()
    cohort = [str(record_id) for record_id in protocol["cohort_and_panel"]["record_ids"]]
    records = {str(record["sample_id"]): record for record in _plan_records(plan)}
    if sorted(records) != sorted(cohort):
        raise PipelineError("cohort record ids disagree with the source plan")

    animals = {rid: str(records[rid]["animal"]) for rid in cohort}
    anesthesia = {rid: str(records[rid]["anesthesia"]) for rid in cohort}
    unit_of = {rid: f"{animals[rid]}|{anesthesia[rid]}" for rid in cohort}

    label_sets: dict[str, set[str]] = {}
    labels_by_record: dict[str, list[str]] = {}
    for rid in cohort:
        labels = read_labels(project_path(str(records[rid]["labels"]["path"])))
        labels_by_record[rid] = labels
        label_sets[rid] = set(labels)
        if len(labels) != int(records[rid]["labels"]["line_count"]):
            raise PipelineError(f"label count changed for record {rid}")

    panel = tuple(protocol["cohort_and_panel"]["panel_selection"]
                  ["selected_maximal_same_record_joint_panel"])
    if panel != PANEL_LABELS:
        raise PipelineError(f"unexpected frozen panel order: {panel}")

    support = pre.joint_support(label_sets, cohort, panel=panel)
    supported = [rid for rid in cohort if support[rid]["supported"]]
    unsupported = [rid for rid in cohort if not support[rid]["supported"]]

    geometry = pre.build_geometry_table([
        {
            "sample_id": rid,
            "first_frame": records[rid]["first_frame"],
            "half_period_frames": records[rid]["half_period_frames"],
            "frames": records[rid]["frames"],
            "N": records[rid]["N"],
        }
        for rid in cohort
    ])

    ledger = {
        str(entry["record_id"]): entry
        for entry in protocol["observable_and_time_geometry"]
        ["record_geometry_expected_from_frozen_contract"]
    }
    geometry_rows: list[dict[str, Any]] = []
    for rid in cohort:
        entry = ledger[rid]
        if support[rid]["supported"]:
            actual_status = "present"
        else:
            missing = support[rid]["missing_labels"]
            if not missing:
                raise PipelineError(f"unsupported record without missing labels: {rid}")
            actual_status = "unsupported_joint_panel_missing_" + "_".join(missing)
        if (geometry[rid]["N"] != int(entry["N"])
                or geometry[rid]["L"] != int(entry["L"])
                or geometry[rid]["T"] != int(entry["T"])):
            raise PipelineError(f"geometry ledger mismatch: record {rid}")
        if str(entry["panel_status"]) != actual_status:
            raise PipelineError(f"panel status ledger mismatch: record {rid}")
        geometry_rows.append({
            "record_id": rid,
            "animal": animals[rid],
            "anesthesia": anesthesia[rid],
            "unit": unit_of[rid],
            "N": int(geometry[rid]["N"]),
            "L": int(geometry[rid]["L"]),
            "T": int(geometry[rid]["T"]),
            "panel_status": actual_status,
        })

    # Structural checks that the frozen contract relies on, derived from the
    # ledger rows rather than hard-coded per-record counts.
    unit_records: dict[str, list[str]] = {}
    for rid in cohort:
        unit_records.setdefault(unit_of[rid], []).append(rid)
    if len(cohort) != len(records):
        raise PipelineError("duplicate cohort record id")
    if len({animals[rid] for rid in cohort}) != len({animals[rid] for rid in supported}):
        raise PipelineError("a physical animal lost all joint-panel support")
    for unit, unit_rids in unit_records.items():
        if not any(support[rid]["supported"] for rid in unit_rids):
            raise PipelineError(f"animal-AN unit without joint panel: {unit}")

    transition_counts = {rid: int(geometry[rid]["T"]) for rid in supported}
    return {
        "protocol": protocol,
        "plan": plan,
        "cohort": cohort,
        "records": records,
        "labels_by_record": labels_by_record,
        "animals": animals,
        "anesthesia": anesthesia,
        "unit_of": unit_of,
        "unit_records": unit_records,
        "support": support,
        "supported": supported,
        "unsupported": unsupported,
        "geometry": geometry,
        "geometry_rows": geometry_rows,
        "transition_counts": transition_counts,
        "panel_labels": panel,
    }


def registered_target_rows(tables: Mapping[str, Any]) -> int:
    return int(sum(tables["transition_counts"][rid] for rid in tables["supported"]))


# ---------------------------------------------------------------------------
# Window extraction
# ---------------------------------------------------------------------------


def window_means(
    series_by_label: Mapping[str, np.ndarray],
    boundaries: Sequence[int],
) -> tuple[np.ndarray, list[str]]:
    """Exact float64 window means for the ordered panel labels.

    ``boundaries`` has ``L + 1`` entries; window ``j`` is ``[a[j], a[j+1])``.
    An empty or non-finite window is recorded as a status, never bridged,
    filled or clipped.
    """
    if len(series_by_label) != len(PANEL_LABELS):
        raise PipelineError("window_means requires exactly the two panel labels")
    lengths = {int(np.asarray(series_by_label[label]).shape[0]) for label in PANEL_LABELS}
    if len(lengths) != 1:
        raise PipelineError("panel channels disagree on frame count")
    frame_count = lengths.pop()
    bounds = [int(value) for value in boundaries]
    if bounds[-1] > frame_count or any(b < 0 for b in bounds):
        raise PipelineError("window boundary outside the stored frame axis")
    L = len(bounds) - 1
    values = np.full((L, len(PANEL_LABELS)), np.nan, dtype=np.float64)
    statuses: list[str] = []
    for j in range(L):
        start, stop = bounds[j], bounds[j + 1]
        if stop <= start:
            statuses.append(STATUS_EMPTY_WINDOW)
            continue
        row: list[float] = []
        failed = None
        for label in PANEL_LABELS:
            chunk = np.asarray(series_by_label[label][start:stop], dtype=np.float64)
            if chunk.size == 0:
                failed = STATUS_EMPTY_WINDOW
                break
            mean = float(np.mean(chunk, dtype=np.float64))
            if not math.isfinite(mean):
                failed = STATUS_NONFINITE_WINDOW
                break
            row.append(mean)
        if failed is not None:
            statuses.append(failed)
            continue
        values[j, :] = row
        statuses.append(STATUS_OBSERVED)
    return values, statuses


def extract_states(
    tables: Mapping[str, Any],
    *,
    inputs_verified: bool,
) -> dict[str, dict[str, Any]]:
    """Extract every required window mean after full-file hash verification."""
    if not inputs_verified:
        raise PipelineError("refusing to load signals before full-file SHA-256 verification")
    states: dict[str, dict[str, Any]] = {}
    for rid in tables["cohort"]:
        record = tables["records"][rid]
        geometry = tables["geometry"][rid]
        if not tables["support"][rid]["supported"]:
            states[rid] = {
                "record_id": rid,
                "animal": tables["animals"][rid],
                "unit": tables["unit_of"][rid],
                "status": STATUS_UNSUPPORTED_PANEL,
                "Z": None,
                "window_status": None,
                "boundaries": list(geometry["boundaries"]),
            }
            continue
        labels = tables["labels_by_record"][rid]
        channel_of = {label: labels.index(label) for label in PANEL_LABELS}
        array = _open_signal(record)
        try:
            if array.shape[0] != len(labels):
                raise PipelineError(f"channel axis disagrees with labels: record {rid}")
            series = {
                label: np.asarray(array[channel_of[label], :], dtype=np.float64)
                for label in PANEL_LABELS
            }
            values, statuses = window_means(series, geometry["boundaries"])
        finally:
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
        record_status = STATUS_OBSERVED
        for status in statuses:
            if status != STATUS_OBSERVED:
                record_status = status
                break
        states[rid] = {
            "record_id": rid,
            "animal": tables["animals"][rid],
            "unit": tables["unit_of"][rid],
            "status": record_status,
            "Z": values,
            "window_status": statuses,
            "boundaries": list(geometry["boundaries"]),
        }
    return states


def prefix_means(states: np.ndarray) -> np.ndarray:
    """``mean(Z[0:j+1])`` for every observed window index ``j`` in float64."""
    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2:
        raise PipelineError("states must be a 2-D window-by-channel array")
    counts = np.arange(1, values.shape[0] + 1, dtype=np.float64)[:, None]
    return np.cumsum(values, axis=0, dtype=np.float64) / counts


def build_design_rows(tables: Mapping[str, Any], states: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prediction rows on the fixed cycle-4 domain support.

    ``Y = Z[j+1]``, current value ``Z[j]``, observed prefix mean over
    ``Z[0..j]`` (``n = j+1``), and the frozen target context.  ``prefix_status``
    describes only input windows ``0..j``; ``target_status`` describes the
    future label window ``q=j+1``.  A missing future label therefore never
    removes or changes the same origin's features.  Row weights are attached
    later from the frozen aggregation rule, not here.
    """
    rows: list[dict[str, Any]] = []
    for rid in tables["supported"]:
        state = states[rid]
        Z = state["Z"]
        if Z is None:
            raise PipelineError(f"supported record {rid} has no extracted states")
        statuses = state["window_status"]
        if len(statuses) != Z.shape[0]:
            raise PipelineError(f"window status length mismatch: record {rid}")
        prefix = prefix_means(Z)
        for prediction in tables["geometry"][rid]["predictions"]:
            j = int(prediction["current"])
            q = int(prediction["target"])
            if q != j + 1:
                raise PipelineError("target index must be current + 1")
            prefix_status = STATUS_OBSERVED
            for index in range(j + 1):
                if statuses[index] != STATUS_OBSERVED:
                    prefix_status = statuses[index]
                    break
            target_status = statuses[q]
            if prefix_status != STATUS_OBSERVED:
                status = prefix_status
            elif target_status != STATUS_OBSERVED:
                status = target_status
            else:
                status = STATUS_OBSERVED
            theta = 2.0 * math.pi * ((q + 0.5) % 6.0) / 6.0
            rows.append({
                "record_id": rid,
                "animal": tables["animals"][rid],
                "unit": tables["unit_of"][rid],
                "anesthesia": tables["anesthesia"][rid],
                "current": j,
                "target": q,
                "prefix_count": j + 1,
                "phase": q % 6,
                "theta": theta,
                "sin_phase": math.sin(theta),
                "cos_phase": math.cos(theta),
                "elapsed_cycle": (q + 0.5) / 6.0,
                "Y": Z[q].copy(),
                "current_value": Z[j].copy(),
                "prefix_mean": prefix[j].copy(),
                "prefix_status": prefix_status,
                "target_status": target_status,
                "status": status,
            })
    return rows


def design_matrices(
    rows: Sequence[Mapping[str, Any]],
    g_rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble ``X_b`` (5 columns), ``X_t`` (7 columns) and ``Y`` (2 columns).

    ``g_rows`` must be the source-frozen background observation for the same
    rows, one two-vector per row.  ``d = Z_j - g_j`` is the current
    prefix-background deviation.
    """
    g = np.asarray(g_rows, dtype=np.float64)
    if g.shape != (len(rows), len(PANEL_LABELS)):
        raise PipelineError("g rows must have shape (n_rows, 2)")
    if not rows:
        return {
            "X_b": np.zeros((0, 5), dtype=np.float64),
            "X_t": np.zeros((0, 7), dtype=np.float64),
            "Y": np.zeros((0, 2), dtype=np.float64),
            "d": np.zeros((0, 2), dtype=np.float64),
        }
    context = np.array(
        [[row["sin_phase"], row["cos_phase"], row["elapsed_cycle"]] for row in rows],
        dtype=np.float64,
    )
    current = np.array([row["current_value"] for row in rows], dtype=np.float64)
    target = np.array([row["Y"] for row in rows], dtype=np.float64)
    d = current - g
    X_b = np.concatenate([g, context], axis=1)
    X_t = np.concatenate([g, context, d], axis=1)
    return {"X_b": X_b, "X_t": X_t, "Y": target, "d": d}


# ---------------------------------------------------------------------------
# Rosters and weights (frozen preflight wrappers)
# ---------------------------------------------------------------------------


def target_weights(tables: Mapping[str, Any]) -> dict[str, Any]:
    """Fixed registered-support row weights ``1/(17*U_a*R_u*T_r)``."""
    pre = frozen_preflight()
    protocol = tables["protocol"]
    ledger = {
        str(entry["record_id"]): str(entry["panel_status"])
        for entry in protocol["observable_and_time_geometry"]
        ["record_geometry_expected_from_frozen_contract"]
    }
    if set(ledger) != set(tables["cohort"]):
        raise PipelineError("frozen geometry ledger does not cover the cohort")
    expected_records = [rid for rid in tables["cohort"] if ledger[rid] == "present"]
    unit_records = {
        str(unit): [str(rid) for rid in records]
        for unit, records in protocol["cohort_and_panel"]["animal_an_unit_record_ids"].items()
    }
    expected_units = [
        unit for unit, records in unit_records.items()
        if any(ledger[rid] == "present" for rid in records)
    ]
    expected_animals = list(dict.fromkeys(unit.split("|")[0] for unit in expected_units))
    return pre.target_aggregation_weights(
        tables["supported"],
        tables["animals"],
        tables["unit_of"],
        tables["transition_counts"],
        expected_animals=expected_animals,
        expected_units=expected_units,
        expected_records=expected_records,
        expected_transition_counts=tables["transition_counts"],
    )


def target_row_weights(tables: Mapping[str, Any]) -> dict[str, float]:
    """Per-row weights keyed by record id, requiring complete fixed support."""
    weights = target_weights(tables)
    if not weights["complete"] or weights["target_row_weight"] is None:
        raise PipelineError(
            "fixed target support is incomplete: "
            f"missing_animals={weights['missing_expected_animals']} "
            f"missing_units={weights['missing_expected_units']} "
            f"missing_records={weights['missing_expected_records']} "
            f"unexpected_records={weights['unexpected_records']} "
            f"T_mismatches={weights['transition_count_mismatches']}"
        )
    return dict(weights["target_row_weight"])


def source_weights(tables: Mapping[str, Any], records: Sequence[str]) -> dict[str, Any]:
    records = list(records)
    if not records:
        raise PipelineError("source fold has no records")
    counts = {rid: int(tables["transition_counts"][rid]) for rid in records}
    return frozen_preflight().source_transition_weights(
        records, tables["animals"], counts
    )


def rosters(tables: Mapping[str, Any]) -> dict[str, Any]:
    return frozen_preflight().build_target_rosters(
        tables["supported"],
        tables["animals"],
        tables["unit_of"],
        tables["anesthesia"],
        tables["transition_counts"],
    )


def registered_row_keys(tables: Mapping[str, Any]) -> list[tuple[str, str, str, int]]:
    keys: list[tuple[str, str, str, int]] = []
    for rid in tables["supported"]:
        for prediction in tables["geometry"][rid]["predictions"]:
            keys.append((
                tables["animals"][rid],
                tables["unit_of"][rid],
                rid,
                int(prediction["target"]),
            ))
    return keys


# ---------------------------------------------------------------------------
# Fit-job, pool and cache contract
# ---------------------------------------------------------------------------


def code_identity() -> dict[str, str]:
    """Hashes of the execution code that determines numeric fit results."""
    candidates = [
        HERE / "data.py",
        HERE / "runner.py",
        HERE / "background.py",
        HERE / "density.py",
    ]
    identity: dict[str, str] = {}
    for path in candidates:
        if path.is_file():
            identity[path.name] = sha256_file(path)
    return identity


def input_identity(receipt: Mapping[str, Any], design: Mapping[str, Any]) -> str:
    """Deterministic cache-invalidation identity over verified inputs and code.

    The digest covers whole-file checksums of the cohort inputs, so it is not
    "free of response-derived information" in a literal sense.  The checksums
    are used only as invalidation tokens: they never enter features, RNG
    streams, scaling, fitting, model selection or scoring.
    """
    payload = {
        "protocol_sha256": design["protocol_sha256"],
        "design_sha256": design["design_sha256"],
        "pins": [(row["pin"], row["actual_sha256"]) for row in design["metadata_pins"]],
        "signals": [(row["record_id"], row["actual_sha256"]) for row in receipt["signals"]],
        "labels": [(row["record_id"], row["actual_sha256"]) for row in receipt["labels"]],
        "code": code_identity(),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def animal_an_groups(tables: Mapping[str, Any]) -> dict[str, list[str]]:
    """Sorted physical animals available in each anesthesia stratum."""
    groups: dict[str, list[str]] = {an: [] for an in ANESTHESIA_STRATA}
    for rid in tables["supported"]:
        an = tables["anesthesia"][rid]
        animal = tables["animals"][rid]
        groups.setdefault(an, [])
        if animal not in groups[an]:
            groups[an].append(animal)
    for an in groups:
        groups[an].sort(key=lambda value: (int(value) if value.isdigit() else value))
    return groups


def two_held_out_pools(tables: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Unique inner-training source pools after holding out two animals.

    ``{t, v}`` and ``{v, t}`` give the same training pool, so each unordered
    pair is enumerated once.  The pool is the same-AN source animal set minus
    both held animals.
    """
    pools: list[dict[str, Any]] = []
    for an in ANESTHESIA_STRATA:
        animals = animal_an_groups(tables)[an]
        for held in itertools.combinations(animals, 2):
            pool = [animal for animal in animals if animal not in held]
            if len(pool) < 3:
                raise PipelineError(f"pool after holding {held} in AN{an} has < 3 animals")
            pools.append({
                "anesthesia": an,
                "held_out": list(held),
                "pool_animals": pool,
            })
    expected = sum(
        math.comb(len(animal_an_groups(tables)[an]), 2) for an in ANESTHESIA_STRATA
    )
    if len(pools) != expected:
        raise PipelineError("two-held-out pool enumeration is not injective")
    return pools


def outer_pools(tables: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One outer source pool per (animal, AN) target unit."""
    pools: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    roster_table = rosters(tables)["rosters"]
    for unit, roster in roster_table.items():
        an = roster["target_anesthesia"]
        animal = roster["target_animal"]
        key = (an, animal)
        if key in seen:
            continue
        seen.add(key)
        animals = animal_an_groups(tables)[an]
        pool = [candidate for candidate in animals if candidate != animal]
        pools.append({
            "anesthesia": an,
            "target_animal": animal,
            "target_units": sorted(
                unit_name for unit_name, entry in roster_table.items()
                if entry["target_animal"] == animal and entry["target_anesthesia"] == an
            ),
            "pool_animals": pool,
        })
    return pools


def pool_records(tables: Mapping[str, Any], anesthesia: str, animals: Iterable[str]) -> list[str]:
    wanted = set(animals)
    return [
        rid for rid in tables["supported"]
        if tables["anesthesia"][rid] == anesthesia and tables["animals"][rid] in wanted
    ]


def fit_jobs(
    tables: Mapping[str, Any],
    *,
    identity: str,
    code: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic inner-CV and outer fit job list with cache keys.

    83 two-held-out pools x 35 grid cells (5 Mb + 5 Mt + 25 P), plus 19 outer
    final pools x 3 selected-model fits.  Job keys are invalidation tokens over
    pool metadata, the exact ordered source-record tuple, the frozen grid,
    input checksums and code hashes; the record order is the actual training
    order used by the fit.  Checksums never enter features, RNG streams,
    fitting or selection.
    """
    if code is None:
        code = code_identity()
    jobs: list[dict[str, Any]] = []
    for pool in two_held_out_pools(tables):
        records = pool_records(tables, pool["anesthesia"], pool["pool_animals"])
        base = {
            "kind": "inner",
            "anesthesia": pool["anesthesia"],
            "pool_animals": list(pool["pool_animals"]),
            "held_out_animals": list(pool["held_out"]),
            "source_records": records,
        }
        for model in ("Mb", "Mt"):
            for eta in ETA_GRID:
                jobs.append(_job(tables, base, model, None, eta, identity, code))
        for rho in RHO_GRID:
            for eta in ETA_GRID:
                jobs.append(_job(tables, base, "P", rho, eta, identity, code))
    for pool in outer_pools(tables):
        records = pool_records(tables, pool["anesthesia"], pool["pool_animals"])
        base = {
            "kind": "outer",
            "anesthesia": pool["anesthesia"],
            "pool_animals": list(pool["pool_animals"]),
            "target_animal": pool["target_animal"],
            "target_units": list(pool["target_units"]),
            "source_records": records,
        }
        for model in MODELS:
            jobs.append(_job(tables, base, model, None, None, identity, code))
    return jobs


def _job(
    tables: Mapping[str, Any],
    base: Mapping[str, Any],
    model: str,
    rho: float | None,
    eta: float | None,
    identity: str,
    code: Mapping[str, str],
) -> dict[str, Any]:
    job = dict(base)
    job["model"] = model
    job["rho"] = None if rho is None else float(rho)
    job["eta"] = None if eta is None else float(eta)
    job["input_identity"] = identity
    job["code_identity"] = dict(code)
    job["key"] = job_key(job)
    return job


def job_key(job: Mapping[str, Any]) -> str:
    payload = {
        "kind": job["kind"],
        "anesthesia": job["anesthesia"],
        "pool_animals": sorted(job["pool_animals"]),
        "source_records": [str(record) for record in job["source_records"]],
        "model": job["model"],
        "rho": job["rho"],
        "eta": job["eta"],
        "input_identity": job["input_identity"],
        "code_identity": dict(sorted(job["code_identity"].items())),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FitCache:
    """Create-only JSON cache of fit results keyed by the frozen fit identity.

    A failed grid cell is stored with ``status`` = the protocol failure status
    and ``params`` = ``null``; callers must treat it as ``+inf`` for selection,
    never drop the cell.
    """

    SCHEMA = "toyoshima_mode_transition_round_fit_cache_v1"

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else HERE / "cache" / "fits"

    def path(self, job: Mapping[str, Any]) -> Path:
        return (self.root / f"AN{job['anesthesia']}" / job["key"][:2]
                / f"{job['key']}.json")

    def load(self, job: Mapping[str, Any]) -> dict[str, Any] | None:
        path = self.path(job)
        if not path.is_file():
            return None
        payload = read_json(path)
        if payload.get("key") != job["key"]:
            raise PipelineError(f"cache key mismatch at {path}")
        return payload

    def store(self, job: Mapping[str, Any], payload: Mapping[str, Any]) -> Path:
        path = self.path(job)
        if path.is_file():
            existing = self.load(job)
            if existing is not None and existing.get("status") is not None:
                return path
        record = {
            "schema": self.SCHEMA,
            "key": job["key"],
            "model": job["model"],
            "anesthesia": job["anesthesia"],
            "pool_animals": list(job["pool_animals"]),
            "source_records": [str(record) for record in job["source_records"]],
            "rho": job["rho"],
            "eta": job["eta"],
            "input_identity": job["input_identity"],
            "code_identity": dict(job["code_identity"]),
            **dict(payload),
        }
        write_create_only(path, record)
        return path


# ---------------------------------------------------------------------------
# Aggregation on the fixed registered support
# ---------------------------------------------------------------------------


def _row_lookup(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str, int], int]:
    lookup: dict[tuple[str, str, str, int], int] = {}
    for index, row in enumerate(rows):
        key = (str(row["animal"]), str(row["unit"]), str(row["record_id"]), int(row["target"]))
        if key in lookup:
            raise PipelineError(f"duplicate target row: {key}")
        lookup[key] = index
    return lookup


def _support_report(
    expected: Sequence[tuple[str, str, str, int]],
    lookup: Mapping[tuple[str, str, str, int], int],
    values: Sequence[float],
) -> dict[str, Any]:
    missing = [key for key in expected if key not in lookup]
    nonfinite = [
        key for key in expected
        if key in lookup and not math.isfinite(float(values[lookup[key]]))
    ]
    return {
        "expected_rows": len(expected),
        "missing_rows": len(missing),
        "nonfinite_rows": len(nonfinite),
        "missing_keys": missing,
        "nonfinite_keys": nonfinite,
    }


def paired_difference(
    rows: Sequence[Mapping[str, Any]],
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    expected_keys: Sequence[tuple[str, str, str, int]],
    row_weight_by_record: Mapping[str, float],
    require_full_support: bool = True,
) -> dict[str, Any]:
    """Animal-equal paired mean of ``a - b`` on the fixed support.

    With ``require_full_support=True`` a single missing or non-finite pair makes
    the estimand unavailable; no renormalisation of the remaining rows is ever
    returned as the primary number.
    """
    if len(values_a) != len(rows) or len(values_b) != len(rows):
        raise PipelineError("score vectors must align with rows")
    lookup = _row_lookup(rows)
    report_a = _support_report(expected_keys, lookup, values_a)
    report_b = _support_report(expected_keys, lookup, values_b)
    support = {
        "expected_rows": len(expected_keys),
        "support_a": report_a,
        "support_b": report_b,
    }
    if require_full_support and (
        report_a["missing_rows"] or report_a["nonfinite_rows"]
        or report_b["missing_rows"] or report_b["nonfinite_rows"]
    ):
        return {
            "status": "unavailable_full_support",
            "value": None,
            "support": support,
            "note": "a technical missing/non-finite pair makes the registered-support mean unavailable",
        }

    per_animal: dict[str, list[tuple[float, float]]] = {}
    for key in expected_keys:
        index = lookup.get(key)
        if index is None:
            continue
        delta = float(values_a[index]) - float(values_b[index])
        if not math.isfinite(delta):
            continue
        weight = float(row_weight_by_record[str(key[2])])
        per_animal.setdefault(str(key[0]), []).append((weight, delta))
    animal_means: dict[str, float] = {}
    animal_weights: dict[str, float] = {}
    for animal, pairs in per_animal.items():
        total_weight = math.fsum(weight for weight, _ in pairs)
        if total_weight <= 0:
            raise PipelineError(f"animal {animal} has no positive target weight")
        animal_means[animal] = math.fsum(w * d for w, d in pairs) / total_weight
        animal_weights[animal] = total_weight
    if not animal_means:
        return {"status": "unavailable_full_support", "value": None, "support": support}
    value = math.fsum(animal_means.values()) / len(animal_means)
    return {
        "status": "defined",
        "value": float(value),
        "animal_count": len(animal_means),
        "animal_means": animal_means,
        "animal_weight_sums": animal_weights,
        "support": support,
        "note": "animal-equal paired mean; weights are fixed before scoring",
    }


def phase_differences(
    rows: Sequence[Mapping[str, Any]],
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    row_weight_by_record: Mapping[str, float],
) -> dict[str, Any]:
    """Animal-equal paired NLL differences within each of the six phases."""
    if len(values_a) != len(rows) or len(values_b) != len(rows):
        raise PipelineError("score vectors must align with rows")
    by_phase: dict[int, dict[str, list[tuple[float, float]]]] = {}
    for index, row in enumerate(rows):
        a = float(values_a[index])
        b = float(values_b[index])
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        weight = float(row_weight_by_record[str(row["record_id"])])
        by_phase.setdefault(int(row["phase"]), {}).setdefault(str(row["animal"]), []).append(
            (weight, a - b)
        )
    result: dict[str, Any] = {}
    for phase in range(6):
        animal_means: dict[str, float] = {}
        for animal, pairs in by_phase.get(phase, {}).items():
            total = math.fsum(weight for weight, _ in pairs)
            if total > 0:
                animal_means[animal] = math.fsum(w * d for w, d in pairs) / total
        result[str(phase)] = {
            "value": (math.fsum(animal_means.values()) / len(animal_means)
                      if animal_means else None),
            "animal_count": len(animal_means),
            "animal_means": animal_means,
        }
    return result


def _indicator_group(
    keys: Sequence[tuple[str, str, str, int]],
    lookup: Mapping[tuple[str, str, str, int], int],
    values: np.ndarray,
    unknown_reason: str,
    group_index: int,
) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for key in keys:
        group = str(key[group_index])
        entry = groups.setdefault(group, {
            "required_count": 0,
            "valid_count": 0,
            "covered_count": 0,
            "missing_count": 0,
            "missing_rows": [],
        })
        entry["required_count"] += 1
        if key not in lookup:
            entry["missing_count"] += 1
            entry["missing_rows"].append({
                "key": list(key), "reason": "registered_row_absent"})
            continue
        value = float(values[lookup[key]])
        if not math.isfinite(value):
            entry["missing_count"] += 1
            entry["missing_rows"].append({
                "key": list(key), "reason": unknown_reason})
            continue
        if value not in (0.0, 1.0):
            raise PipelineError(f"indicator must be 0/1 after support check: {value!r}")
        entry["valid_count"] += 1
        entry["covered_count"] += int(value)
    return groups


def pooled_indicator(
    rows: Sequence[Mapping[str, Any]],
    indicators: Sequence[float | bool | None],
    *,
    expected_keys: Sequence[tuple[str, str, str, int]],
    row_weight_by_record: Mapping[str, float],
    unknown_reason: str = "coverage_not_constructed",
) -> dict[str, Any]:
    """Pooled coverage plus per-animal/unit counts and missing reasons.

    An indicator row that was never constructed, or is ``None``/NaN, is an
    unknown, not a failure and not a success.  Any unknown or missing
    registered row makes the full-support coverage unavailable.  Counts are
    raw row counts; the pooled value is the fixed-weight estimate.
    """
    values = np.asarray(indicators, dtype=np.float64)
    if values.shape != (len(rows),):
        raise PipelineError("indicators must align with rows")
    lookup = _row_lookup(rows)
    missing = [key for key in expected_keys if key not in lookup]
    unknown = [
        key for key in expected_keys
        if key in lookup and not math.isfinite(float(values[lookup[key]]))
    ]
    support = {
        "expected_rows": len(expected_keys),
        "missing_rows": len(missing),
        "unknown_rows": len(unknown),
        "missing_keys": missing,
        "unknown_keys": unknown,
    }
    by_animal = _indicator_group(expected_keys, lookup, values, unknown_reason, 0)
    by_unit = _indicator_group(expected_keys, lookup, values, unknown_reason, 1)
    result = {
        "status": ("unavailable_full_support" if missing or unknown else "defined"),
        "value": None,
        "support": support,
        "by_animal": by_animal,
        "by_unit": by_unit,
        "value_kind": "fixed-weight pooled indicator; counts are unweighted rows",
    }
    if missing or unknown:
        result["note"] = "an unconstructed or unknown indicator is never a zero indicator"
        return result
    total = 0.0
    weight_sum = 0.0
    for key in expected_keys:
        index = lookup[key]
        value = float(values[index])
        if value not in (0.0, 1.0):
            raise PipelineError(f"indicator must be 0/1 after support check: {value!r}")
        weight = float(row_weight_by_record[str(key[2])])
        total += weight * value
        weight_sum += weight
    if weight_sum <= 0:
        raise PipelineError("zero total indicator weight")
    result["value"] = total / weight_sum
    result["weight_sum"] = weight_sum
    return result


def record_ledger(
    tables: Mapping[str, Any],
    rows_by_record: Mapping[str, Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    """One traceable slot per frozen cohort record (19 supported + record 24).

    The per-record row weight and its ``17 * U_a * R_u * T_r`` denominator are
    explicit, so record 23's weight is never inferred from the cohort totals
    and record 24 stays a visible unsupported slot.
    """
    protocol = tables["protocol"]
    units_all = {
        str(unit): [str(rid) for rid in records]
        for unit, records in protocol["cohort_and_panel"]["animal_an_unit_record_ids"].items()
    }
    supported_units = [
        unit for unit, records in units_all.items()
        if any(tables["support"][rid]["supported"] for rid in records)
    ]
    units_per_animal: dict[str, int] = {}
    for unit in supported_units:
        animal = unit.split("|")[0]
        units_per_animal[animal] = units_per_animal.get(animal, 0) + 1
    records_per_unit = {
        unit: [rid for rid in records if tables["support"][rid]["supported"]]
        for unit, records in units_all.items()
    }
    weights = target_weights(tables)
    animal_count = len({
        tables["animals"][rid] for rid in tables["supported"]})
    ledger: list[dict[str, Any]] = []
    for rid in tables["cohort"]:
        geometry = tables["geometry"][rid]
        unit = tables["unit_of"][rid]
        animal = tables["animals"][rid]
        supported = bool(tables["support"][rid]["supported"])
        missing = tables["support"][rid]["missing_labels"]
        status = "present" if supported else (
            "unsupported_joint_panel_missing_" + "_".join(missing))
        entry: dict[str, Any] = {
            "record_id": rid,
            "animal": animal,
            "anesthesia": tables["anesthesia"][rid],
            "unit": unit,
            "N": int(geometry["N"]),
            "L": int(geometry["L"]),
            "T": int(geometry["T"]),
            "panel_status": status,
            "unit_count_U_a": units_per_animal.get(animal, 0),
            "records_in_unit_R_u": len(records_per_unit.get(unit, [])),
            "expected_prediction_rows": int(geometry["T"]) if supported else 0,
            "prediction_rows": (
                len(rows_by_record.get(rid, [])) if rows_by_record is not None
                else (int(geometry["T"]) if supported else 0)
            ),
        }
        if supported and weights["complete"]:
            denominator = (
                animal_count
                * units_per_animal.get(animal, 0)
                * len(records_per_unit.get(unit, []))
                * int(geometry["T"])
            )
            entry["target_row_weight"] = float(weights["target_row_weight"][rid])
            entry["weight_denominator"] = {
                "animals": animal_count,
                "units_of_animal": units_per_animal.get(animal, 0),
                "records_in_unit": len(records_per_unit.get(unit, [])),
                "target_rows_T": int(geometry["T"]),
                "product": int(denominator),
            }
            entry["weight_formula"] = "1/(animals*units_of_animal*records_in_unit*T)"
        else:
            entry["target_row_weight"] = None
            entry["weight_denominator"] = None
            entry["missing_reason"] = status
        ledger.append(entry)
    return ledger


def conditional_mean_mse(rows: Sequence[Mapping[str, Any]], means: np.ndarray) -> np.ndarray:
    """``||Y - m_q(X)||^2 / 2`` in raw coordinate units, no sampling."""
    predicted = np.asarray(means, dtype=np.float64)
    if predicted.shape != (len(rows), len(PANEL_LABELS)):
        raise PipelineError("conditional means must have shape (n_rows, 2)")
    target = np.array([row["Y"] for row in rows], dtype=np.float64)
    return 0.5 * np.sum((target - predicted) ** 2, axis=1)

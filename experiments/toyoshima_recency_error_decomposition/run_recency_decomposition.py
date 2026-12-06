#!/usr/bin/env python3
"""Exact same-target MSE accounting for the frozen Toyoshima E5 vectors.

This runner never fits a model or creates a prediction. ``preflight`` verifies
provenance, masks, and the already-reported E5 loss/R bridge only. The
component calculation is reachable only through ``run --go`` after the parent
has reviewed and frozen this protocol, code, schema, and input set.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"
import numpy as np

EXPERIMENT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_ROOT.parent.parent
PROTOCOL_PATH = EXPERIMENT_ROOT / "protocol.json"
CARD_PATH = EXPERIMENT_ROOT / "CARD.md"
SCHEMA_PATH = EXPERIMENT_ROOT / "result_schema.json"
FREEZE_PATH = EXPERIMENT_ROOT / "freeze_manifest.json"
PREFLIGHT_PATH = EXPERIMENT_ROOT / "preflight_report_latest.json"
SMOKE_PATH = EXPERIMENT_ROOT / "smoke_results.json"
RESULTS_PATH = EXPERIMENT_ROOT / "results.json"
INDEPENDENT_PLAN_PATH = EXPERIMENT_ROOT / "independent" / "audit_plan.json"
ARCHIVE_RELATIVE_PATH = "experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz"
RECEIPT_RELATIVE_PATH = "experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_evidence_receipt.json"
RUN_MANIFEST_MEMBER = "run_manifest.json"
ROLLUP_MEMBER = "animal_rollups.json"
RUN_STATE_MEMBER = "run_state.json"
SENSORY_CHANNELS = ("ASEL", "ASER", "BAGL", "BAGR")
FIT_ARMS = (
    "offset_only",
    "input_gain_primary",
    "drift_nuisance_control",
    "phase_template_control",
    "five_coefficient_flexibility_reference",
)
ARM_INDEX = {name: i for i, name in enumerate(FIT_ARMS)}
RUN_ARMS = ("input_gain_primary", "phase_template_control", "offset_only")
SMOKE_SAMPLE_IDS = ("9", "1", "23", "24")
TOLERANCE = {"atol": 1e-9, "rtol": 1e-12}
MINIMUM_TARGET_ROWS = 100
RAW_FIELDS = ("L5", "L1", "DeltaL", "Cmean", "Ccenter")


class DecompositionError(RuntimeError):
    """An input, support, provenance, or numerical-contract failure."""


class ReadOnlyTar:
    """Read named regular members without extraction or writes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.tar: tarfile.TarFile | None = None

    def __enter__(self) -> "ReadOnlyTar":
        self.tar = tarfile.open(self.path, mode="r:*")
        return self

    def __exit__(self, *_: Any) -> None:
        if self.tar is not None:
            self.tar.close()
            self.tar = None

    def names(self) -> list[str]:
        if self.tar is None:
            raise DecompositionError("archive is not open")
        return [item.name for item in self.tar.getmembers() if item.isfile()]

    def bytes(self, member: str) -> bytes:
        if self.tar is None:
            raise DecompositionError("archive is not open")
        try:
            item = self.tar.getmember(member)
        except KeyError as error:
            raise DecompositionError(f"frozen archive member is missing: {member}") from error
        if not item.isfile():
            raise DecompositionError(f"archive member is not a regular file: {member}")
        stream = self.tar.extractfile(item)
        if stream is None:
            raise DecompositionError(f"archive member cannot be read: {member}")
        with stream:
            return stream.read()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DecompositionError(f"expected JSON object: {path}")
    return value


def json_from_bytes(payload: bytes, label: str) -> dict[str, Any]:
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise DecompositionError(f"expected JSON object: {label}")
    return value


def write_json_new(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError as error:
        raise DecompositionError(f"refusing to overwrite existing output: {path}") from error
def write_preflight_report(path: Path, value: dict[str, Any]) -> None:
    if not path.exists():
        write_json_new(path, value)
        return
    if path.resolve() != PREFLIGHT_PATH.resolve() or FREEZE_PATH.exists():
        raise DecompositionError(f"refusing to overwrite a non-latest or frozen preflight report: {path}")
    prior = read_json(path)
    if (prior.get("schema") != "toyoshima_recency_error_decomposition_preflight_v1"
            or prior.get("status") != "PREFLIGHT_PASSED_UNFROZEN"
            or prior.get("no_decomposition_scores_computed") is not True):
        raise DecompositionError("refusing to replace an unrecognized or score-bearing preflight artifact")
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def relative_input_path(relative: str) -> Path:
    path = REPO_ROOT / relative
    if not path.is_file():
        raise DecompositionError(f"required frozen input is missing or not a file: {relative}")
    return path


def protocol() -> dict[str, Any]:
    result = read_json(PROTOCOL_PATH)
    if result.get("schema") != "toyoshima_recency_error_decomposition_protocol_v1":
        raise DecompositionError("unexpected protocol schema")
    return result


def runtime_descriptor() -> dict[str, Any]:
    return {
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "byteorder": sys.byteorder,
        "python_dont_write_bytecode": sys.dont_write_bytecode,
        "thread_environment": {
            key: os.environ.get(key) for key in (
                "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )
        },
    }


def frozen_source_hashes(spec: dict[str, Any]) -> dict[str, str]:
    raw = spec.get("frozen_evidence_inputs", {}).get("sha256")
    if not isinstance(raw, dict) or not raw:
        raise DecompositionError("protocol has no frozen E5 source digest table")
    result: dict[str, str] = {}
    for label, entry in raw.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("sha256"), str):
            raise DecompositionError(f"malformed frozen input digest entry: {label}")
        path = relative_input_path(entry["path"])
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise DecompositionError(f"frozen input digest mismatch: {label}")
        result[entry["path"]] = actual
    return result


def local_source_hashes() -> dict[str, str]:
    paths = {
        "experiments/toyoshima_recency_error_decomposition/CARD.md": CARD_PATH,
        "experiments/toyoshima_recency_error_decomposition/protocol.json": PROTOCOL_PATH,
        "experiments/toyoshima_recency_error_decomposition/result_schema.json": SCHEMA_PATH,
        "experiments/toyoshima_recency_error_decomposition/run_recency_decomposition.py": Path(__file__),
        "experiments/toyoshima_recency_error_decomposition/test_recency_decomposition.py": EXPERIMENT_ROOT / "test_recency_decomposition.py",
        "experiments/toyoshima_recency_error_decomposition/independent/audit_plan.json": INDEPENDENT_PLAN_PATH,
    }
    result: dict[str, str] = {}
    for relative, path in paths.items():
        if not path.is_file():
            raise DecompositionError(f"required frozen workstream file is missing: {relative}")
        result[relative] = sha256_file(path)
    return result

def preflight_snapshot(spec: dict[str, Any]) -> dict[str, Any]:
    sources = frozen_source_hashes(spec)
    locals_ = local_source_hashes()
    runtime = runtime_descriptor()
    return {
        "source_hashes": sources,
        "workstream_hashes": locals_,
        "independent_audit_plan_sha256": locals_["experiments/toyoshima_recency_error_decomposition/independent/audit_plan.json"],
        "runtime": runtime,
        "runtime_sha256": sha256_bytes(canonical_json_bytes(runtime)),
        "archive_sha256": sources[ARCHIVE_RELATIVE_PATH],
        "receipt_sha256": sources[RECEIPT_RELATIVE_PATH],
    }


def assert_independent_plan_final() -> None:
    state = read_json(INDEPENDENT_PLAN_PATH).get("state")
    if (not isinstance(state, str)
            or "MUTABLE" in state.upper()
            or "CANDIDATE" in state.upper()):
        raise DecompositionError("official freeze requires the independent audit plan to be finalized")


def expected_freeze_descriptor(spec: dict[str, Any], snapshot: dict[str, Any],
                               preflight_sha256: str) -> dict[str, Any]:
    assert_independent_plan_final()
    return {
        "schema": "toyoshima_recency_error_decomposition_freeze_v1",
        "status": "FROZEN_AWAITING_PARENT_GO",
        "parent_freeze_approval_acknowledged": True,
        "authorization": "Parent GO is required before saved-vector component calculations; no new fits, predictions, normalization, or noise/state estimation are in scope.",
        "no_decomposition_scores_computed": True,
        "protocol_schema": spec["schema"],
        "preflight_report_sha256": preflight_sha256,
        "preflight_snapshot_sha256": sha256_bytes(canonical_json_bytes(snapshot)),
        "preflight_snapshot": snapshot,
        "source_hashes": snapshot["source_hashes"],
        "workstream_hashes": snapshot["workstream_hashes"],
        "independent_audit_plan_sha256": snapshot["independent_audit_plan_sha256"],
        "runtime": snapshot["runtime"],
        "runtime_sha256": snapshot["runtime_sha256"],
        "input_archive": ARCHIVE_RELATIVE_PATH,
        "archive_sha256": snapshot["archive_sha256"],
        "receipt": RECEIPT_RELATIVE_PATH,
        "receipt_sha256": snapshot["receipt_sha256"],
        "fixed_scope": {
            "sample_ids": list(spec["cohort"]["sample_ids"]),
            "primary_group": "prespecified_sensory",
            "channels": list(SENSORY_CHANNELS),
            "arms": list(RUN_ARMS),
            "core_record_arm_cases": 60,
            "additional_gain_e5_r_bridge_pairs": 20,
            "no_component_results_in_freeze": True,
        },
    }


def freeze_command(preflight_path: Path, output_path: Path,
                   parent_approved: bool) -> dict[str, Any]:
    if not parent_approved:
        raise DecompositionError("official freeze requires explicit parent freeze approval")
    spec = protocol()
    preflight = read_json(preflight_path)
    if preflight.get("status") != "PREFLIGHT_PASSED_UNFROZEN":
        raise DecompositionError("official freeze requires a passing unfrozen preflight report")
    if preflight.get("no_decomposition_scores_computed") is not True:
        raise DecompositionError("preflight report does not certify that no decomposition scores were computed")
    snapshot = preflight.get("input_snapshot")
    if not isinstance(snapshot, dict):
        raise DecompositionError("preflight report has no input hash snapshot")
    snapshot_sha = sha256_bytes(canonical_json_bytes(snapshot))
    if preflight.get("input_snapshot_sha256") != snapshot_sha:
        raise DecompositionError("preflight input snapshot digest is inconsistent")
    if preflight_snapshot(spec) != snapshot:
        raise DecompositionError("preflight snapshot is stale; rerun the preflight after reviewed inputs are final")
    preflight_sha = sha256_file(preflight_path)
    descriptor = expected_freeze_descriptor(spec, snapshot, preflight_sha)
    write_json_new(output_path, descriptor)
    return descriptor


def verify_freeze(freeze_path: Path, expected_sha256: str | None = None,
                  preflight_path: Path = PREFLIGHT_PATH) -> tuple[dict[str, Any], str]:
    freeze = read_json(freeze_path)
    actual_sha = sha256_file(freeze_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise DecompositionError("freeze manifest SHA-256 does not match the supplied frozen value")
    preflight_sha = sha256_file(preflight_path)
    if freeze.get("preflight_report_sha256") != preflight_sha:
        raise DecompositionError("freeze manifest does not bind the supplied preflight report")
    preflight = read_json(preflight_path)
    if (preflight.get("status") != "PREFLIGHT_PASSED_UNFROZEN"
            or preflight.get("no_decomposition_scores_computed") is not True):
        raise DecompositionError("preflight report is not a passing no-score preflight")
    snapshot = preflight.get("input_snapshot")
    if not isinstance(snapshot, dict) or preflight.get("input_snapshot_sha256") != sha256_bytes(canonical_json_bytes(snapshot)):
        raise DecompositionError("preflight report input snapshot is malformed")
    spec = protocol()
    if preflight_snapshot(spec) != snapshot:
        raise DecompositionError("preflight snapshot no longer matches current workstream, E5 inputs, and runtime")
    expected = expected_freeze_descriptor(spec, snapshot, preflight_sha)
    if freeze != expected:
        raise DecompositionError("freeze manifest does not match current workstream, preflight, E5 inputs, or runtime")
    return freeze, actual_sha


def check_close(actual: float, expected: float, scale_values: Iterable[float], label: str, dimensionless: bool = False) -> float:
    if dimensionless:
        scale = max(abs(float(actual)), abs(float(expected)))
    else:
        values = [abs(float(value)) for value in scale_values if math.isfinite(float(value))]
        scale = max(values, default=0.0)
    tolerance = TOLERANCE["atol"] + TOLERANCE["rtol"] * scale
    if not math.isfinite(float(actual)) or not math.isfinite(float(expected)) or abs(float(actual) - float(expected)) > tolerance:
        unit = "dimensionless" if dimensionless else "raw MSE/component"
        raise DecompositionError(f"{label} mismatch exceeds {unit} tolerance: error={abs(float(actual) - float(expected))!r}, tolerance={tolerance!r}")
    return tolerance


def archive_receipt(protocol_spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt_path = relative_input_path(RECEIPT_RELATIVE_PATH)
    receipt = read_json(receipt_path)
    expected_receipt_hash = protocol_spec["frozen_evidence_inputs"]["sha256"]["portable_evidence_receipt"]["sha256"]
    if sha256_file(receipt_path) != expected_receipt_hash:
        raise DecompositionError("portable evidence receipt SHA-256 mismatch")
    archive = receipt.get("archive")
    if not isinstance(archive, dict):
        raise DecompositionError("receipt archive record is missing")
    expected_archive_hash = protocol_spec["frozen_evidence_inputs"]["sha256"]["portable_full_evidence_archive"]["sha256"]
    archive_path = relative_input_path(ARCHIVE_RELATIVE_PATH)
    if archive.get("sha256") != expected_archive_hash:
        raise DecompositionError("portable full evidence archive receipt SHA-256 mismatch")
    if archive_path.stat().st_size != int(archive.get("bytes", -1)):
        raise DecompositionError("portable full evidence archive byte count mismatch")
    raw_members = archive.get("member_digests")
    if not isinstance(raw_members, list) or len(raw_members) != 43:
        raise DecompositionError("receipt must index exactly 43 portable file members")
    members: dict[str, dict[str, Any]] = {}
    for item in raw_members:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise DecompositionError("receipt member is missing its name")
        name = item["name"]
        if name in members:
            raise DecompositionError(f"duplicate receipt member: {name}")
        member_path = PurePosixPath(name)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise DecompositionError(f"unsafe archive member path: {name}")
        members[name] = item
    return receipt, members


def verify_archive_members(archive_reader: ReadOnlyTar, members: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if archive_reader.tar is None:
        raise DecompositionError("archive is not open")
    tar_items = archive_reader.tar.getmembers()
    regular = {item.name: item for item in tar_items if item.isfile()}
    dirs = {item.name.rstrip("/") for item in tar_items if item.isdir()}
    if set(regular) != set(members):
        missing = sorted(set(members) - set(regular))
        extra = sorted(set(regular) - set(members))
        raise DecompositionError(f"archive member set differs from receipt; missing={missing}, extra={extra}")
    if dirs - {"records"}:
        raise DecompositionError(f"unexpected archive directory entries: {sorted(dirs - {'records'})}")
    checked = []
    for name in sorted(members):
        item = regular[name]
        expected = members[name]
        if not isinstance(expected.get("bytes"), int) or not isinstance(expected.get("sha256"), str):
            raise DecompositionError(f"receipt member digest is malformed: {name}")
        stream = archive_reader.tar.extractfile(item)
        if stream is None:
            raise DecompositionError(f"archive member cannot be read: {name}")
        digest = hashlib.sha256()
        size = 0
        with stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
        actual_sha = digest.hexdigest()
        if size != expected["bytes"] or actual_sha != expected["sha256"]:
            raise DecompositionError(f"archive member digest mismatch: {name}")
        checked.append({"name": name, "bytes": size, "sha256": actual_sha})
    return checked


def record_manifest_map(run_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = run_manifest.get("records")
    if not isinstance(rows, list):
        raise DecompositionError("run manifest records must be an array")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise DecompositionError("run manifest record row must be an object")
        sid = str(row.get("sample_id", ""))
        if not sid or sid in result:
            raise DecompositionError("run manifest has missing or duplicate sample IDs")
        result[sid] = row
    return result


def parse_record_arrays(metadata: dict[str, Any], payload: bytes, manifest_row: dict[str, Any], expected_names: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    if metadata.get("schema") != "toyoshima_e5_record_evidence_v1":
        raise DecompositionError(f"unexpected record schema for sample {metadata.get('sample_id')}")
    if str(metadata.get("sample_id")) != str(manifest_row.get("sample_id")):
        raise DecompositionError("record metadata sample ID differs from run manifest")
    if int(metadata.get("coverage", {}).get("unique_cells", -1)) != 11 or len(metadata.get("cells", [])) != 11:
        raise DecompositionError(f"sample {metadata.get('sample_id')} does not have exactly 11 cells")
    names = metadata.get("names")
    if not isinstance(names, list) or names != expected_names:
        raise DecompositionError(f"sample {metadata.get('sample_id')} channel names differ from the frozen manifest")
    cell_reports = metadata["cells"]
    cell_by_id: dict[str, dict[str, Any]] = {}
    for report in cell_reports:
        cell_id = report.get("cell_id")
        if not isinstance(cell_id, str) or cell_id in cell_by_id:
            raise DecompositionError(f"sample {metadata['sample_id']} has missing or duplicate cell ID")
        cell_by_id[cell_id] = report
    cell_index_by_id = {str(cell["cell_id"]): index for index, cell in enumerate(metadata["cells"])}
    selected_cells: dict[str, tuple[dict[str, Any], int]] = {}
    for key, expected_ell in (("ell1", 1), ("ell5", 5)):
        matches = [report for report in cell_reports
                   if report.get("anchor") == "late" and report.get("ell") == expected_ell]
        if len(matches) != 1:
            raise DecompositionError(f"sample {metadata['sample_id']} needs exactly one late ell{expected_ell} cell")
        report = matches[0]
        if report.get("calibration_name") != key:
            raise DecompositionError(f"sample {metadata['sample_id']} late cell calibration name is not {key}")
        selected_cells[key] = (report, cell_index_by_id[str(report["cell_id"])])
    expected_n = int(metadata.get("N", -1))
    expected_assessment = [expected_n - 2, expected_n]
    expected_calibration = {"ell1": [expected_n - 5, expected_n - 3],
                            "ell5": [expected_n - 9, expected_n - 7]}
    for key, (report, _) in selected_cells.items():
        if report.get("assessment_cycles") != expected_assessment:
            raise DecompositionError(f"sample {metadata['sample_id']} {key} assessment cycles differ from the frozen late target")
        if report.get("calibration_cycles") != expected_calibration[key]:
            raise DecompositionError(f"sample {metadata['sample_id']} {key} calibration cycles differ from the frozen late geometry")
    loaded: dict[str, dict[str, np.ndarray]] = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as npz:
        if "names" not in npz.files:
            raise DecompositionError(f"sample {metadata['sample_id']} NPZ has no names array")
        npz_names = [str(value) for value in np.asarray(npz["names"]).tolist()]
        if npz_names != names:
            raise DecompositionError(f"sample {metadata['sample_id']} NPZ channel names differ from its JSON")
        for key, (report, cell_index) in selected_cells.items():
            prefix = f"cell_{cell_index:02d}_"
            required = ("frames", "truth", "valid_truth", "predictions", "prediction_finite", "scorable_mask")
            arrays = {}
            for suffix in required:
                npz_key = prefix + suffix
                if npz_key not in npz.files:
                    raise DecompositionError(f"sample {metadata['sample_id']} NPZ lacks {npz_key}")
                arrays[suffix] = np.asarray(npz[npz_key]).copy()
            nframes = arrays["frames"].shape[0]
            nchannels = len(names)
            if arrays["truth"].shape != (nframes, nchannels) or arrays["valid_truth"].shape != (nframes, nchannels):
                raise DecompositionError(f"sample {metadata['sample_id']} {key} target arrays have invalid shape")
            if arrays["predictions"].shape != (len(FIT_ARMS), nframes, nchannels):
                raise DecompositionError(f"sample {metadata['sample_id']} {key} prediction axes differ from the frozen contract")
            if arrays["prediction_finite"].shape != arrays["predictions"].shape or arrays["scorable_mask"].shape != arrays["predictions"].shape:
                raise DecompositionError(f"sample {metadata['sample_id']} {key} prediction masks have invalid shape")
            if not np.array_equal(arrays["prediction_finite"], np.isfinite(arrays["predictions"])):
                raise DecompositionError(f"sample {metadata['sample_id']} {key} prediction_finite mask differs from saved predictions")
            if not np.array_equal(arrays["valid_truth"], np.isfinite(arrays["truth"])):
                raise DecompositionError(f"sample {metadata['sample_id']} {key} valid_truth mask differs from finite target rows")
            expected_scorable = np.broadcast_to(arrays["valid_truth"][None, :, :], arrays["predictions"].shape)
            if not np.array_equal(arrays["scorable_mask"], expected_scorable):
                raise DecompositionError(f"sample {metadata['sample_id']} {key} scorable mask differs from valid_truth")
            loaded[key] = arrays
    if not np.array_equal(loaded["ell1"]["frames"], loaded["ell5"]["frames"]):
        raise DecompositionError(f"sample {metadata['sample_id']} late ell1/ell5 frame grids differ")
    if not np.array_equal(loaded["ell1"]["truth"], loaded["ell5"]["truth"], equal_nan=True):
        raise DecompositionError(f"sample {metadata['sample_id']} late ell1/ell5 target values differ")
    if not np.array_equal(loaded["ell1"]["valid_truth"], loaded["ell5"]["valid_truth"]):
        raise DecompositionError(f"sample {metadata['sample_id']} late ell1/ell5 valid masks differ")
    return selected_cells, loaded


def cell_score_status(report: dict[str, Any], name: str, arm: str) -> tuple[str, str]:
    channel = report.get("per_channel", {}).get(name, {})
    fit_status = channel.get("fit_statuses", {}).get(arm, {}).get("status", "missing_fit_status")
    score_status = channel.get("scores", {}).get(arm, {}).get("status", "missing_score_status")
    return str(fit_status), str(score_status)


def support_for_context(names: list[str], selected: dict[str, tuple[dict[str, Any], int]],
                        arrays: dict[str, dict[str, np.ndarray]], arms_by_cell: list[tuple[str, ...]]) -> dict[str, Any]:
    present = [name for name in names if name in SENSORY_CHANNELS]
    name_index = {name: index for index, name in enumerate(names)}
    matched: list[str] = []
    failures: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    cells_order = ("ell1", "ell5")
    for name in present:
        channel = name_index[name]
        supported = True
        for key, arms in zip(cells_order, arms_by_cell):
            report, _ = selected[key]
            arr = arrays[key]
            score_failures = [arm for arm in arms if report.get("per_channel", {}).get(name, {}).get("scores", {}).get(arm, {}).get("status") == "numerical_failure"]
            if score_failures:
                failures.extend({"channel": name, "cell_id": report["cell_id"], "arm": arm,
                                 "status": "numerical_failure",
                                 "reason": report["per_channel"][name]["scores"][arm].get("reason", "numerical_failure")}
                                for arm in score_failures)
                unmatched.append({"channel": name, "cell_id": report["cell_id"], "reason": "numerical_failure"})
                supported = False
                break
            valid = arr["valid_truth"][:, channel]
            if int(valid.sum()) < MINIMUM_TARGET_ROWS:
                unmatched.append({"channel": name, "cell_id": report["cell_id"], "reason": "insufficient_target_rows"})
                supported = False
                break
            for arm in arms:
                fit_status, _ = cell_score_status(report, name, arm)
                if fit_status != "fitted":
                    unmatched.append({"channel": name, "cell_id": report["cell_id"], "arm": arm,
                                      "reason": "fit_not_fitted", "fit_status": fit_status})
                    supported = False
                    break
                prediction = arr["predictions"][ARM_INDEX[arm], :, channel]
                if not np.isfinite(prediction[valid]).all():
                    failures.append({"channel": name, "cell_id": report["cell_id"], "arm": arm,
                                     "status": "numerical_failure",
                                     "reason": "nonfinite_fitted_prediction_on_valid_truth_frames"})
                    unmatched.append({"channel": name, "cell_id": report["cell_id"], "arm": arm,
                                      "reason": "nonfinite_fitted_prediction_on_valid_truth_frames"})
                    supported = False
                    break
            if not supported:
                break
        if supported:
            matched.append(name)
    status = "scored" if matched else ("absent_label" if not present else "insufficient_support")
    reason = "" if matched else ("no_group_channel_present" if not present else "no_joint_common_support")
    return {
        "status": status,
        "reason": reason,
        "expected_channels": len(SENSORY_CHANNELS),
        "observed_channels": len(present),
        "matched_channels": matched,
        "matched_count": len(matched),
        "coverage_fraction_of_expected": len(matched) / len(SENSORY_CHANNELS),
        "failure_causes": failures,
        "unmatched_channel_reasons": unmatched,
    }


def mask_digest(arrays: dict[str, dict[str, np.ndarray]], names: list[str], matched: list[str]) -> str:
    name_index = {name: index for index, name in enumerate(names)}
    payload = {
        "cell_pair": ["late_ell1", "late_ell5"],
        "matched_channels": matched,
        "frames": [int(value) for value in arrays["ell1"]["frames"].tolist()],
        "valid_frame_indices_by_channel": {
            name: np.flatnonzero(arrays["ell1"]["valid_truth"][:, name_index[name]]).astype(int).tolist()
            for name in matched
        },
    }
    return sha256_bytes(canonical_json_bytes(payload))


def raw_mse(truth: np.ndarray, prediction: np.ndarray, valid: np.ndarray) -> float:
    if valid.ndim != 1 or truth.shape != valid.shape or prediction.shape != valid.shape:
        raise DecompositionError("loss inputs have inconsistent one-dimensional shapes")
    if not valid.any():
        raise DecompositionError("loss mask has no valid target rows")
    if not np.isfinite(truth[valid]).all() or not np.isfinite(prediction[valid]).all():
        raise DecompositionError("nonfinite value on a valid target row while verifying saved E5 loss")
    residual = prediction[valid].astype(np.float64, copy=False) - truth[valid].astype(np.float64, copy=False)
    return float(np.mean(residual * residual, dtype=np.float64))


def verify_saved_pair_losses(sample_id: str, names: list[str], selected: dict[str, tuple[dict[str, Any], int]],
                             arrays: dict[str, dict[str, np.ndarray]], support: dict[str, Any],
                             arms_by_cell: list[tuple[str, ...]]) -> dict[str, Any]:
    if support["status"] != "scored":
        return {"status": "verified_undefined_support", "support_status": support["status"],
                "channel_loss_checks": 0, "group_loss_checks": 0}
    checked = 0
    group_checked = 0
    for key, arms in zip(("ell1", "ell5"), arms_by_cell):
        report, _ = selected[key]
        arr = arrays[key]
        per_arm_observed: dict[str, list[float]] = {arm: [] for arm in arms}
        per_arm_saved: dict[str, list[float]] = {arm: [] for arm in arms}
        for name in support["matched_channels"]:
            channel = names.index(name)
            valid = arr["valid_truth"][:, channel]
            for arm in arms:
                saved_score = report["per_channel"][name]["scores"].get(arm, {})
                if saved_score.get("status") != "scored" or saved_score.get("mse") is None:
                    raise DecompositionError(f"{sample_id} {name} {arm} has no saved scored E5 loss")
                prediction = arr["predictions"][ARM_INDEX[arm], :, channel]
                observed = raw_mse(arr["truth"][:, channel], prediction, valid)
                saved = float(saved_score["mse"])
                check_close(observed, saved, (observed, saved),
                            f"{sample_id} {name} {arm} saved E5 cell loss")
                per_arm_observed[arm].append(observed)
                per_arm_saved[arm].append(saved)
                checked += 1
        for arm in arms:
            observed_group = float(np.mean(per_arm_observed[arm], dtype=np.float64))
            saved_group = float(np.mean(per_arm_saved[arm], dtype=np.float64))
            check_close(observed_group, saved_group, (observed_group, saved_group),
                        f"{sample_id} {key} {arm} matched-channel group loss")
            group_checked += 1
    return {"status": "verified", "support_status": support["status"],
            "matched_channels": len(support["matched_channels"]),
            "channel_loss_checks": checked, "group_loss_checks": group_checked}


def e5_r_record(record: dict[str, Any]) -> dict[str, Any]:
    try:
        summary = record.get("record_summary", record)
        return summary["record_contrasts"]["prespecified_sensory"]["contrasts"]["R_late_5vs1"]
    except (KeyError, TypeError) as error:
        raise DecompositionError(f"sample {record.get('sample_id')} lacks the E5 R bridge record") from error


def verify_old_r_bridge(record: dict[str, Any], selected: dict[str, tuple[dict[str, Any], int]],
                        arrays: dict[str, dict[str, np.ndarray]], names: list[str]) -> dict[str, Any]:
    sample_id = str(record.get("sample_id", "unknown"))
    bridge = e5_r_record(record)
    support = support_for_context(names, selected, arrays,
                                  [("input_gain_primary",), ("input_gain_primary",)])
    bridge_status = bridge.get("status")
    if (bridge_status != support["status"]
            or bridge.get("channel_names", []) != support["matched_channels"]
            or bridge.get("matched_channels") != support["matched_count"]):
        raise DecompositionError(f"sample {sample_id} E5 R bridge support differs from frozen predictions")
    if bridge_status != "scored":
        if bridge_status in ("absent_label", "insufficient_support"):
            return {"status": "verified", "support_status": support["status"],
                    "matched_channels": len(support["matched_channels"]),
                    "dimensionless_ratio_checked": False}
        raise DecompositionError(f"sample {sample_id} has unexpected E5 R bridge status: {bridge_status}")

    per_channel = bridge.get("per_channel_losses", {})
    saved_age = bridge.get("age_arm_losses", {})
    saved_arms = bridge.get("arm_losses", {})
    channel_losses: dict[str, dict[str, float]] = {"gain_ell1": {}, "gain_ell5": {}}
    for name in support["matched_channels"]:
        index = names.index(name)
        for key, result_key in (("ell1", "gain_ell1"), ("ell5", "gain_ell5")):
            report, _ = selected[key]
            score = report.get("per_channel", {}).get(name, {}).get("scores", {}).get("input_gain_primary", {})
            if score.get("status") != "scored" or score.get("mse") is None:
                raise DecompositionError(f"sample {sample_id} {name} {result_key} has no saved scored E5 loss")
            valid = arrays[key]["valid_truth"][:, index]
            prediction = arrays[key]["predictions"][ARM_INDEX["input_gain_primary"], :, index]
            loss = raw_mse(arrays[key]["truth"][:, index], prediction, valid)
            saved_cell_loss = float(score["mse"])
            check_close(loss, saved_cell_loss, (loss, saved_cell_loss),
                        f"sample {sample_id} {name} {result_key} saved E5 cell loss")
            channel_losses[result_key][name] = loss

        saved_channel_mean = per_channel.get(name, {}).get("input_gain_primary", {}).get("mse")
        if saved_channel_mean is None:
            raise DecompositionError(f"sample {sample_id} {name} E5 R bridge lacks its saved two-age channel loss")
        channel_mean = float(np.mean(
            (channel_losses["gain_ell1"][name], channel_losses["gain_ell5"][name]),
            dtype=np.float64,
        ))
        check_close(channel_mean, float(saved_channel_mean), (channel_mean, float(saved_channel_mean)),
                    f"sample {sample_id} {name} E5 R bridge two-age channel loss")

    recomputed: dict[str, float] = {}
    for result_key, age_key in (("gain_ell1", "1"), ("gain_ell5", "5")):
        loss = float(np.mean(list(channel_losses[result_key].values()), dtype=np.float64))
        saved_age_loss = saved_age.get(age_key, {}).get("input_gain_primary", {}).get("mse")
        saved_arm_loss = saved_arms.get(result_key, {}).get("mse")
        if saved_age_loss is None or saved_arm_loss is None:
            raise DecompositionError(f"sample {sample_id} E5 R bridge lacks saved {result_key} age/group loss")
        for saved, label in ((float(saved_age_loss), "age"), (float(saved_arm_loss), "group")):
            check_close(loss, saved, (loss, saved),
                        f"sample {sample_id} E5 R bridge {result_key} saved {label} loss")
        check_close(float(saved_age_loss), float(saved_arm_loss),
                    (float(saved_age_loss), float(saved_arm_loss)),
                    f"sample {sample_id} E5 R bridge {result_key} age/group loss consistency")
        recomputed[result_key] = loss

    denominator = recomputed["gain_ell5"]
    contrast = bridge.get("contrast", {})
    if denominator <= 0:
        if contrast.get("status") != "undefined_zero_loss_denominator":
            raise DecompositionError(f"sample {sample_id} E5 R bridge zero-denominator status differs")
    else:
        value = (denominator - recomputed["gain_ell1"]) / denominator
        saved_value = contrast.get("value")
        if saved_value is None:
            raise DecompositionError(f"sample {sample_id} E5 R bridge lacks saved ratio")
        check_close(value, float(saved_value), (value, float(saved_value)),
                    f"sample {sample_id} E5 R bridge ratio", dimensionless=True)
    return {"status": "verified", "support_status": support["status"],
            "matched_channels": len(support["matched_channels"]),
            "dimensionless_ratio_checked": denominator > 0}


def preflight_old_animal_r(rollup: dict[str, Any], record_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    checked = 0
    defined = 0
    for anesthesia in (0, 1):
        stratum = f"AN{anesthesia}"
        stratum_rows = [row for row in record_summaries if int(row["anesthesia"]) == anesthesia]
        by_animal: dict[str, list[dict[str, Any]]] = {}
        for row in stratum_rows:
            by_animal.setdefault(str(row["animal"]), []).append(row)
        group_rollup = rollup["by_anesthesia"][stratum]["groups"]["prespecified_sensory"]["loss_first_contrasts"]["R_late_5vs1"]
        saved_animals = {str(row["animal"]): row for row in group_rollup.get("animals", [])}
        eligible = [str(value) for value in rollup["by_anesthesia"][stratum]["eligible_animals"]]
        if set(eligible) != set(saved_animals) or set(by_animal) != set(eligible):
            raise DecompositionError(f"{stratum} E5 R eligible animal support differs from the run manifest")
        for animal in eligible:
            records = by_animal[animal]
            checked += 1
            saved = saved_animals[animal]
            bridges = [e5_r_record(row) for row in records]
            all_defined = all(item.get("status") == "scored"
                              and item.get("arm_losses", {}).get("gain_ell1", {}).get("mse") is not None
                              and item.get("arm_losses", {}).get("gain_ell5", {}).get("mse") is not None
                              for item in bridges)
            if not all_defined:
                if saved.get("status") == "defined":
                    raise DecompositionError(f"{stratum} animal {animal} E5 R is defined despite missing record support")
                continue
            arm1 = float(np.mean([float(item["arm_losses"]["gain_ell1"]["mse"]) for item in bridges], dtype=np.float64))
            arm5 = float(np.mean([float(item["arm_losses"]["gain_ell5"]["mse"]) for item in bridges], dtype=np.float64))
            saved_losses = saved.get("arm_losses", {})
            for key, value in (("gain_ell1", arm1), ("gain_ell5", arm5)):
                saved_value = saved_losses.get(key, {}).get("mse")
                if saved_value is None:
                    raise DecompositionError(f"{stratum} animal {animal} E5 rollup lacks {key} loss")
                check_close(value, float(saved_value), (value, float(saved_value)),
                            f"{stratum} animal {animal} {key} repeated-record mean")
            if arm5 <= 0:
                if saved.get("status") != "undefined_zero_loss_denominator":
                    raise DecompositionError(f"{stratum} animal {animal} E5 R zero-denominator status differs")
            else:
                value = (arm5 - arm1) / arm5
                saved_value = saved.get("value")
                if saved_value is None:
                    raise DecompositionError(f"{stratum} animal {animal} E5 rollup lacks R value")
                check_close(value, float(saved_value), (value, float(saved_value)),
                            f"{stratum} animal {animal} E5 R after repeated-record averaging", dimensionless=True)
                defined += 1
    return {"status": "verified", "animal_strata_checked": checked, "defined_r_values_checked": defined}


def validate_manifest_and_rollup(protocol_spec: dict[str, Any], run_manifest: dict[str, Any],
                                 rollup: dict[str, Any], run_state: dict[str, Any],
                                 receipt_members: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    archive_contract = protocol_spec["archive_schema_and_integrity"]
    cohort = protocol_spec["cohort"]
    if run_manifest.get("schema") != archive_contract["run_manifest_schema"] or run_manifest.get("status") != "COMPLETE":
        raise DecompositionError("portable run manifest is not the complete frozen E5 run")
    if rollup.get("schema") != "toyoshima_e5_animal_rollup_v1":
        raise DecompositionError("portable animal rollup schema differs from frozen E5")
    if run_state.get("status") != "COMPLETE":
        raise DecompositionError("portable E5 run state is not COMPLETE")
    rows = record_manifest_map(run_manifest)
    expected_ids = [str(value) for value in cohort["sample_ids"]]
    if list(rows) and set(rows) != set(expected_ids):
        raise DecompositionError("portable run manifest record IDs differ from frozen cohort")
    if len(rows) != 20 or int(run_manifest.get("records_expected", -1)) != 20 or int(run_manifest.get("records_completed", -1)) != 20:
        raise DecompositionError("portable run manifest does not contain 20/20 records")
    if int(run_manifest.get("cells_expected", -1)) != 220 or int(run_manifest.get("cells_completed", -1)) != 220:
        raise DecompositionError("portable run manifest does not contain 220/220 cells")
    expected_hashes = {name: entry["sha256"] for name, entry in protocol_spec["frozen_evidence_inputs"]["sha256"].items()}
    for field, digest_label in (("freeze_manifest_sha256", "revision_2_freeze_manifest"),
                                ("protocol_sha256", "scientific_protocol"),
                                ("source_plan_sha256", "revision_2_source_plan"),
                                ("execution_contract_sha256", "revision_2_execution_contract"),
                                ("driver_sha256", "revision_2_driver"),
                                ("pure_core_sha256", "revision_2_pure_core")):
        if run_manifest.get(field) != expected_hashes[digest_label]:
            raise DecompositionError(f"portable run manifest {field} differs from frozen E5 source")
    ids_order = list(rows)
    records_by_stratum: dict[str, list[dict[str, Any]]] = {"AN0": [], "AN1": []}
    for sid, row in rows.items():
        if int(row.get("cells", -1)) != 11:
            raise DecompositionError(f"sample {sid} manifest cell count is not 11")
        metadata_path = row.get("metadata_path")
        arrays_path = row.get("arrays_path")
        if metadata_path != f"records/sample_{sid}.json" or arrays_path != f"records/sample_{sid}.npz":
            raise DecompositionError(f"sample {sid} manifest paths differ from portable archive contract")
        for path_key, bytes_key, sha_key in ((metadata_path, "metadata_bytes", "metadata_sha256"),
                                              (arrays_path, "arrays_bytes", "arrays_sha256")):
            indexed = receipt_members.get(path_key)
            if indexed is None or indexed.get("bytes") != row.get(bytes_key) or indexed.get("sha256") != row.get(sha_key):
                raise DecompositionError(f"sample {sid} manifest digests differ from portable receipt")
        stratum = f"AN{int(row['anesthesia'])}"
        records_by_stratum[stratum].append(row)
    expected_record_counts = {"AN0": 12, "AN1": 8}
    expected_animal_counts = {"AN0": 11, "AN1": 8}
    for stratum in ("AN0", "AN1"):
        section = rollup.get("by_anesthesia", {}).get(stratum, {})
        eligible = [str(value) for value in section.get("eligible_animals", [])]
        animals_in_manifest = {str(row["animal"]) for row in records_by_stratum[stratum]}
        if len(records_by_stratum[stratum]) != expected_record_counts[stratum] or len(eligible) != expected_animal_counts[stratum]:
            raise DecompositionError(f"{stratum} portable cohort counts differ from frozen eligibility")
        if animals_in_manifest != set(eligible):
            raise DecompositionError(f"{stratum} manifest animals differ from frozen eligible animals")
        if int(section.get("record_count", -1)) != expected_record_counts[stratum]:
            raise DecompositionError(f"{stratum} rollup record count differs from frozen cohort")
    animals_all = {str(row["animal"]) for row in rows.values()}
    animals_by_stratum = {
        stratum: {str(row["animal"]) for row in records_by_stratum[stratum]}
        for stratum in ("AN0", "AN1")
    }
    if len(animals_all) != int(cohort["distinct_animals"]):
        raise DecompositionError("portable manifest distinct-animal count differs from frozen cohort")
    if animals_by_stratum["AN0"] & animals_by_stratum["AN1"] != set(cohort["cross_stratum_animals"]):
        raise DecompositionError("portable manifest cross-stratum animal identities differ from frozen cohort")
    repeat = cohort["repeat_record_animal"]
    repeat_ids = {str(row["sample_id"]) for row in rows.values()
                  if str(row["animal"]) == str(repeat["animal"]) and int(row["anesthesia"]) == 0}
    if repeat_ids != set(str(value) for value in repeat["sample_ids"]):
        raise DecompositionError("portable manifest repeat-record animal identity differs from frozen cohort")
    completed_records = run_state.get("completed_records")
    if (not isinstance(completed_records, list) or len(completed_records) != 20
            or set(str(value) for value in completed_records) != set(expected_ids)):
        raise DecompositionError("portable run state completed record IDs differ from frozen cohort")
    if int(run_state.get("completed_cells", -1)) != 220:
        raise DecompositionError("portable run state completed cell count differs from frozen cohort")
    if run_state.get("outcome_exposure") != "Partial revision_2 E5 outcomes persisted; preserve this attempt unchanged. The v1 sample9 RAM-only failure remains in the freeze ancestry.":
        raise DecompositionError("portable run state exposure note differs from the known frozen state")
    return rows, ids_order


def preflight_command(output_path: Path) -> dict[str, Any]:
    spec = protocol()
    input_snapshot = preflight_snapshot(spec)
    receipt, receipt_members = archive_receipt(spec)
    archive_path = relative_input_path(ARCHIVE_RELATIVE_PATH)
    records_checked = []
    summaries = []
    with ReadOnlyTar(archive_path) as archive:
        member_inventory = verify_archive_members(archive, receipt_members)
        run_manifest = json_from_bytes(archive.bytes(RUN_MANIFEST_MEMBER), RUN_MANIFEST_MEMBER)
        rollup = json_from_bytes(archive.bytes(ROLLUP_MEMBER), ROLLUP_MEMBER)
        run_state = json_from_bytes(archive.bytes(RUN_STATE_MEMBER), RUN_STATE_MEMBER)
        manifest_rows, _ = validate_manifest_and_rollup(spec, run_manifest, rollup, run_state, receipt_members)
        for sid in spec["cohort"]["sample_ids"]:
            sid = str(sid)
            row = manifest_rows[sid]
            metadata = json_from_bytes(archive.bytes(row["metadata_path"]), row["metadata_path"])
            payload = archive.bytes(row["arrays_path"])
            if sha256_bytes(payload) != row["arrays_sha256"]:
                raise DecompositionError(f"sample {sid} NPZ SHA-256 differs from run manifest")
            if int(metadata.get("anesthesia", -1)) != int(row["anesthesia"]) or str(metadata.get("animal")) != str(row["animal"]):
                raise DecompositionError(f"sample {sid} record identity differs from run manifest")
            selected, arrays = parse_record_arrays(metadata, payload, row, list(metadata.get("names", [])))
            if set(selected) != {"ell1", "ell5"}:
                raise DecompositionError(f"sample {sid} late target cell mapping is incomplete")
            common_support = support_for_context(
                metadata["names"], selected, arrays,
                [("input_gain_primary", "phase_template_control"),
                 ("input_gain_primary", "phase_template_control")],
            )
            offset_support = support_for_context(
                metadata["names"], selected, arrays,
                [("offset_only",), ("offset_only",)],
            )
            common_support["mask_sha256"] = mask_digest(arrays, metadata["names"], common_support["matched_channels"])
            offset_support["mask_sha256"] = mask_digest(arrays, metadata["names"], offset_support["matched_channels"])
            if common_support["status"] not in ("scored", "absent_label", "insufficient_support"):
                raise DecompositionError(f"sample {sid} has unexpected common-four support status")
            if offset_support["status"] not in ("scored", "absent_label", "insufficient_support"):
                raise DecompositionError(f"sample {sid} has unexpected offset support status")
            common_loss_check = verify_saved_pair_losses(
                sid, metadata["names"], selected, arrays, common_support,
                [("input_gain_primary", "phase_template_control"),
                 ("input_gain_primary", "phase_template_control")],
            )
            offset_loss_check = verify_saved_pair_losses(
                sid, metadata["names"], selected, arrays, offset_support,
                [("offset_only",), ("offset_only",)],
            )
            bridge = verify_old_r_bridge(metadata, selected, arrays, metadata["names"])
            records_checked.append({
                "sample_id": sid,
                "animal": str(metadata["animal"]),
                "anesthesia": int(metadata["anesthesia"]),
                "record_json_sha256": receipt_members[row["metadata_path"]]["sha256"],
                "record_npz_sha256": receipt_members[row["arrays_path"]]["sha256"],
                "record_schema_status": "verified",
                "late_cells": {key: selected[key][0]["cell_id"] for key in ("ell1", "ell5")},
                "late_geometry_status": "verified",
                "common_four_prediction_support": common_support,
                "offset_pair_support": offset_support,
                "old_e5_per_channel_loss_checks": {
                    "common_four_prediction_mask": common_loss_check,
                    "offset_paired_mask": offset_loss_check,
                },
                "old_e5_r_bridge": bridge,
            })
            summaries.append(metadata["record_summary"])
    old_animal_r = preflight_old_animal_r(rollup, summaries)
    report = {
        "schema": "toyoshima_recency_error_decomposition_preflight_v1",
        "status": "PREFLIGHT_PASSED_UNFROZEN",
        "input_snapshot": input_snapshot,
        "input_snapshot_sha256": sha256_bytes(canonical_json_bytes(input_snapshot)),
        "source_hashes": input_snapshot["source_hashes"],
        "workstream_hashes": input_snapshot["workstream_hashes"],
        "independent_audit_plan_sha256": input_snapshot["independent_audit_plan_sha256"],
        "runtime": input_snapshot["runtime"],
        "runtime_sha256": input_snapshot["runtime_sha256"],
        "receipt_sha256": input_snapshot["receipt_sha256"],
        "archive_sha256": input_snapshot["archive_sha256"],
        "archive_member_count": len(member_inventory),
        "archive_members": member_inventory,
        "record_count": len(records_checked),
        "cell_count": 220,
        "records": records_checked,
        "old_animal_r_bridge": old_animal_r,
        "component_computation_executed": False,
        "no_decomposition_scores_computed": True,
        "new_model_or_prediction_executed": False,
        "reporting_scope": "Unfrozen preflight only; no Cmean, Ccenter, M, B, component ratios, or new dominance values were calculated.",
    }
    write_preflight_report(output_path, report)
    return report


def account_pair(truth: np.ndarray, pred5: np.ndarray, pred1: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Compute exact same-target MSE accounting; call only after explicit GO."""
    if truth.ndim != 1 or pred5.ndim != 1 or pred1.ndim != 1 or valid.ndim != 1:
        raise DecompositionError("accounting arrays must be one-dimensional")
    if truth.shape != pred5.shape or truth.shape != pred1.shape or truth.shape != valid.shape:
        raise DecompositionError("accounting arrays have inconsistent shapes")
    if not valid.any():
        raise DecompositionError("accounting mask has no valid target rows")
    if not np.isfinite(truth[valid]).all():
        raise DecompositionError("nonfinite target on a valid row")
    if not np.isfinite(pred5[valid]).all() or not np.isfinite(pred1[valid]).all():
        raise DecompositionError("nonfinite fitted prediction on a valid target row")
    e5 = truth[valid].astype(np.float64, copy=False) - pred5[valid].astype(np.float64, copy=False)
    e1 = truth[valid].astype(np.float64, copy=False) - pred1[valid].astype(np.float64, copy=False)
    mean5 = float(np.mean(e5, dtype=np.float64))
    mean1 = float(np.mean(e1, dtype=np.float64))
    loss5 = float(np.mean(e5 * e5, dtype=np.float64))
    loss1 = float(np.mean(e1 * e1, dtype=np.float64))
    cmean = mean5 * mean5 - mean1 * mean1
    centered5 = e5 - mean5
    centered1 = e1 - mean1
    ccenter = float(np.mean(centered5 * centered5, dtype=np.float64) - np.mean(centered1 * centered1, dtype=np.float64))
    delta = loss5 - loss1
    identity_residual = delta - (cmean + ccenter)
    scale_values = (loss5, loss1, delta, cmean, ccenter, cmean + ccenter)
    tolerance = TOLERANCE["atol"] + TOLERANCE["rtol"] * max(abs(value) for value in scale_values)
    if not math.isfinite(identity_residual) or abs(identity_residual) > tolerance:
        raise DecompositionError(f"same-mask MSE identity failed: residual={identity_residual!r}, tolerance={tolerance!r}")
    return {
        "L5": loss5,
        "L1": loss1,
        "DeltaL": delta,
        "Cmean": cmean,
        "Ccenter": ccenter,
        "identity_residual": identity_residual,
        "identity_tolerance": tolerance,
    }


def component_average(per_channel: list[dict[str, float]]) -> dict[str, Any]:
    if not per_channel:
        return {"status": "insufficient_support", "reason": "no_joint_common_support"}
    values = {field: float(np.mean([row[field] for row in per_channel], dtype=np.float64)) for field in RAW_FIELDS}
    values["identity_residual"] = values["DeltaL"] - (values["Cmean"] + values["Ccenter"])
    values["identity_tolerance"] = TOLERANCE["atol"] + TOLERANCE["rtol"] * max(
        max(abs(values[field]) for field in RAW_FIELDS), abs(values["Cmean"] + values["Ccenter"]))
    if not math.isfinite(values["identity_residual"]) or abs(values["identity_residual"]) > values["identity_tolerance"]:
        raise DecompositionError("channel-averaged record accounting identity failed")
    return {"status": "scored", **values}


def run_accounting_context(names: list[str], selected: dict[str, tuple[dict[str, Any], int]],
                           arrays: dict[str, dict[str, np.ndarray]], arms_by_cell: list[tuple[str, ...]],
                           arm_pairs: dict[str, tuple[str, str]]) -> dict[str, Any]:
    support = support_for_context(names, selected, arrays, arms_by_cell)
    mask_sha = mask_digest(arrays, names, support["matched_channels"])
    result: dict[str, Any] = {
        "status": support["status"],
        "reason": support["reason"],
        "expected_channels": support["expected_channels"],
        "observed_channels": support["observed_channels"],
        "matched_channels": support["matched_channels"],
        "matched_count": support["matched_count"],
        "coverage_fraction_of_expected": support["coverage_fraction_of_expected"],
        "failure_causes": support["failure_causes"],
        "unmatched_channel_reasons": support["unmatched_channel_reasons"],
        "mask_sha256": mask_sha,
        "arms": {},
    }
    if support["status"] != "scored":
        for arm in arm_pairs:
            result["arms"][arm] = {"status": support["status"], "reason": support["reason"]}
        return result
    name_index = {name: index for index, name in enumerate(names)}
    for arm, (arm_ell1, arm_ell5) in arm_pairs.items():
        channel_values = []
        centered_vector_max = 0.0
        centered_residual_max_abs = 0.0
        for name in support["matched_channels"]:
            channel = name_index[name]
            valid = arrays["ell1"]["valid_truth"][:, channel]
            target = arrays["ell1"]["truth"][:, channel]
            pred1 = arrays["ell1"]["predictions"][ARM_INDEX[arm_ell1], :, channel]
            pred5 = arrays["ell5"]["predictions"][ARM_INDEX[arm_ell5], :, channel]
            values = account_pair(target, pred5, pred1, valid)
            channel_values.append(values)
            if arm == "offset_only":
                e5 = target[valid].astype(np.float64, copy=False) - pred5[valid].astype(np.float64, copy=False)
                e1 = target[valid].astype(np.float64, copy=False) - pred1[valid].astype(np.float64, copy=False)
                centered5 = e5 - float(np.mean(e5, dtype=np.float64))
                centered1 = e1 - float(np.mean(e1, dtype=np.float64))
                centered_residual_max_abs = max(
                    centered_residual_max_abs,
                    float(np.max(np.abs(centered5))),
                    float(np.max(np.abs(centered1))),
                )
                centered_vector_max = max(centered_vector_max, float(np.max(np.abs(centered5 - centered1))))
        result["arms"][arm] = component_average(channel_values)
        if arm == "offset_only":
            vector_tolerance = TOLERANCE["atol"] + TOLERANCE["rtol"] * centered_residual_max_abs
            ccenter = result["arms"][arm].get("Ccenter")
            scalar_tolerance = result["arms"][arm].get("identity_tolerance", TOLERANCE["atol"])
            result["offset_procedural_check"] = {
                "centered_residual_max_abs": centered_residual_max_abs,
                "centered_residuals_nonzero": centered_residual_max_abs > 0.0,
                "centered_residuals_are_tested_for_agreement_not_zero": True,
                "centered_residual_vectors_agree": centered_vector_max <= vector_tolerance,
                "centered_residual_vector_max_abs_difference": centered_vector_max,
                "centered_residual_vector_tolerance": vector_tolerance,
                "Ccenter_near_zero": ccenter is not None and abs(float(ccenter)) <= scalar_tolerance,
                "Ccenter_tolerance": scalar_tolerance,
                "neither_centered_residual_vector_is_expected_to_be_zero": True,
            }
            if not result["offset_procedural_check"]["centered_residual_vectors_agree"] or not result["offset_procedural_check"]["Ccenter_near_zero"]:
                raise DecompositionError("offset-only procedural control failed centered-residual invariance")
    return result


def aggregate_records_for_animal(rows: list[dict[str, Any]], context: str, arm: str,
                                 include_m: bool, include_ratios: bool) -> dict[str, Any]:
    values = [row[context]["arms"][arm] for row in rows]
    if not values or any(item.get("status") != "scored" for item in values):
        return {"status": "undefined_support", "reason": "one_or_more_repeated_records_undefined",
                "record_count": len(values), "record_statuses": [item.get("status") for item in values]}
    aggregate = {field: float(np.mean([float(item[field]) for item in values], dtype=np.float64)) for field in RAW_FIELDS}
    aggregate["identity_residual"] = aggregate["DeltaL"] - (aggregate["Cmean"] + aggregate["Ccenter"])
    aggregate["identity_tolerance"] = TOLERANCE["atol"] + TOLERANCE["rtol"] * max(
        max(abs(aggregate[field]) for field in RAW_FIELDS), abs(aggregate["Cmean"] + aggregate["Ccenter"]))
    if not math.isfinite(aggregate["identity_residual"]) or abs(aggregate["identity_residual"]) > aggregate["identity_tolerance"]:
        raise DecompositionError("animal-level loss-first accounting identity failed")
    if include_m:
        aggregate["M"] = aggregate["Cmean"] - aggregate["Ccenter"]
        aggregate["M_identity_residual"] = aggregate["M"] - (aggregate["Cmean"] - aggregate["Ccenter"])
        aggregate["M_identity_tolerance"] = TOLERANCE["atol"] + TOLERANCE["rtol"] * max(
            abs(aggregate["M"]), abs(aggregate["Cmean"]), abs(aggregate["Ccenter"]))
        if (not math.isfinite(aggregate["M_identity_residual"])
                or abs(aggregate["M_identity_residual"]) > aggregate["M_identity_tolerance"]):
            raise DecompositionError("animal-level signed component-balance identity failed")
    aggregate["status"] = "scored"
    aggregate["record_count"] = len(values)
    aggregate["record_mask_sha256"] = [row[context]["mask_sha256"] for row in rows]
    if not include_ratios:
        return aggregate
    if aggregate["L5"] > 0:
        ratios = {
            "R": aggregate["DeltaL"] / aggregate["L5"],
            "Cmean_over_L5": aggregate["Cmean"] / aggregate["L5"],
            "Ccenter_over_L5": aggregate["Ccenter"] / aggregate["L5"],
        }
        if not all(math.isfinite(value) for value in ratios.values()):
            aggregate.update({"ratio_status": "numerical_failure", "R": None,
                              "Cmean_over_L5": None, "Ccenter_over_L5": None})
        else:
            aggregate.update(ratios)
            ratio_reference = ratios["Cmean_over_L5"] + ratios["Ccenter_over_L5"]
            ratio_scale = max(abs(ratios["R"]), abs(ratio_reference))
            aggregate["ratio_identity_residual"] = ratios["R"] - ratio_reference
            aggregate["ratio_identity_tolerance"] = TOLERANCE["atol"] + TOLERANCE["rtol"] * ratio_scale
            aggregate["ratio_status"] = "defined"
            if (not math.isfinite(aggregate["ratio_identity_residual"])
                    or abs(aggregate["ratio_identity_residual"]) > aggregate["ratio_identity_tolerance"]):
                raise DecompositionError("animal-level dimensionless identity failed")
    else:
        aggregate["ratio_status"] = "undefined_zero_loss_denominator"
        aggregate["R"] = None
        aggregate["Cmean_over_L5"] = None
        aggregate["Ccenter_over_L5"] = None
    return aggregate


def animal_results(record_results: list[dict[str, Any]], eligible_by_stratum: dict[str, list[str]],
                   phase: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in record_results:
        by_group.setdefault((str(row["stratum"]), str(row["animal"])), []).append(row)
    contexts = ("common_four_prediction_mask", "gain_e5_R_bridge", "offset_procedural_control")
    arms = {
        "common_four_prediction_mask": ("input_gain_primary", "phase_template_control"),
        "gain_e5_R_bridge": ("input_gain_primary",),
        "offset_procedural_control": ("offset_only",),
    }
    results = []
    for stratum, eligible in eligible_by_stratum.items():
        for animal in eligible:
            rows = by_group.get((stratum, str(animal)), [])
            row = {"stratum": stratum, "animal": str(animal), "record_ids": [item["sample_id"] for item in rows],
                   "status": "scored" if rows else "undefined_support", "contexts": {}}
            for context in contexts:
                row["contexts"][context] = {
                    arm: aggregate_records_for_animal(
                        rows, context, arm,
                        include_m=context != "offset_procedural_control",
                        include_ratios=context != "offset_procedural_control",
                    ) if rows else
                    {"status": "undefined_support", "reason": "no_selected_records", "record_count": 0}
                    for arm in arms[context]
                }
            gain = row["contexts"]["common_four_prediction_mask"]["input_gain_primary"]
            phase_arm = row["contexts"]["common_four_prediction_mask"]["phase_template_control"]
            if gain.get("status") == "scored" and phase_arm.get("status") == "scored":
                b_value = float(gain["Ccenter"] - phase_arm["Ccenter"])
                b_residual = b_value - (gain["Ccenter"] - phase_arm["Ccenter"])
                b_tolerance = TOLERANCE["atol"] + TOLERANCE["rtol"] * max(
                    abs(gain["Ccenter"]), abs(phase_arm["Ccenter"]), abs(b_value))
                if not math.isfinite(b_residual) or abs(b_residual) > b_tolerance:
                    raise DecompositionError("animal-level paired centered-component identity failed")
                row["B_centered_gain_minus_phase"] = {
                    "status": "scored", "value": b_value, "identity_residual": b_residual,
                    "units": "normalized_Y_squared_MSE",
                    "pairing": "same_animal_common_four_prediction_mask_after_record_and_channel_loss_averaging",
                    "tolerance": b_tolerance,
                }
            else:
                row["B_centered_gain_minus_phase"] = {
                    "status": "undefined_support", "value": None,
                    "reason": "gain_or_phase_common_mask_support_undefined",
                    "units": "normalized_Y_squared_MSE",
                }
            results.append(row)
    summaries: dict[str, Any] = {}
    fixed_denominators = {"AN0": 11, "AN1": 8}
    for stratum in ("AN0", "AN1"):
        group = [row for row in results if row["stratum"] == stratum]
        arm_summary: dict[str, Any] = {}
        for context in ("common_four_prediction_mask", "gain_e5_R_bridge"):
            for arm in arms[context]:
                key = f"{context}:{arm}"
                defined = [row for row in group if row["contexts"][context][arm].get("status") == "scored"]
                positive = [row for row in defined if row["contexts"][context][arm]["DeltaL"] > 0]
                mean_dom = sum(abs(row["contexts"][context][arm]["Cmean"]) > abs(row["contexts"][context][arm]["Ccenter"]) for row in positive)
                center_dom = sum(abs(row["contexts"][context][arm]["Ccenter"]) > abs(row["contexts"][context][arm]["Cmean"]) for row in positive)
                ties = len(positive) - mean_dom - center_dom
                arm_summary[key] = {
                    "fixed_animal_denominator": fixed_denominators[stratum],
                    "defined_animals_in_this_run": len(defined),
                    "positive_delta_animals_in_this_run": len(positive),
                    "mean_dominant_among_positive_delta": int(mean_dom),
                    "center_dominant_among_positive_delta": int(center_dom),
                    "exact_absolute_magnitude_ties_among_positive_delta": int(ties),
                    "signed_M_reported_for_all_supported_animals": True,
                    "partial_smoke_only": phase == "smoke",
                }
        b_values = [row["B_centered_gain_minus_phase"]["value"] for row in group
                    if row["B_centered_gain_minus_phase"].get("status") == "scored"]
        summaries[stratum] = {
            "fixed_animal_denominator": fixed_denominators[stratum],
            "animals_in_this_run": len(group),
            "arm_dominance_counts": arm_summary,
            "B_centered_gain_minus_phase": {
                "defined_paired_animals_in_this_run": len(b_values),
                "units": "normalized_Y_squared_MSE",
                "median_of_paired_animal_B_values": float(np.median(b_values)) if b_values else None,
                "range_of_paired_animal_B_values": [float(min(b_values)), float(max(b_values))] if b_values else None,
                "reported_as_paired_animal_values_not_difference_of_group_medians": True,
                "partial_smoke_only": phase == "smoke",
                "no_population_inference": True,
            },
        }
    return results, summaries


def process_record(record: dict[str, Any], arrays_payload: bytes, manifest_row: dict[str, Any],
                   receipt_members: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sid = str(record["sample_id"])
    _, selected, arrays = load_record_for_run(record, arrays_payload, manifest_row)
    names = record["names"]
    common = run_accounting_context(
        names, selected, arrays,
        [("input_gain_primary", "phase_template_control"), ("input_gain_primary", "phase_template_control")],
        {"input_gain_primary": ("input_gain_primary", "input_gain_primary"),
         "phase_template_control": ("phase_template_control", "phase_template_control")},
    )
    bridge = run_accounting_context(
        names, selected, arrays,
        [("input_gain_primary",), ("input_gain_primary",)],
        {"input_gain_primary": ("input_gain_primary", "input_gain_primary")},
    )
    offset = run_accounting_context(
        names, selected, arrays,
        [("offset_only",), ("offset_only",)],
        {"offset_only": ("offset_only", "offset_only")},
    )
    return {
        "sample_id": sid,
        "animal": str(record["animal"]),
        "stratum": f"AN{int(record['anesthesia'])}",
        "N": int(record["N"]),
        "late_cells": {key: selected[key][0]["cell_id"] for key in ("ell1", "ell5")},
        "late_geometry_status": "verified",
        "record_json_sha256": receipt_members[manifest_row["metadata_path"]]["sha256"],
        "record_npz_sha256": receipt_members[manifest_row["arrays_path"]]["sha256"],
        "status": "scored" if common["status"] == "scored" else common["status"],
        "record_arm_case_count": 3,
        "common_four_prediction_mask": common,
        "gain_e5_R_bridge": bridge,
        "offset_procedural_control": offset,
    }


def load_record_for_run(metadata: dict[str, Any], arrays_payload: bytes,
                        manifest_row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, tuple[dict[str, Any], int]], dict[str, dict[str, np.ndarray]]]:
    selected, arrays = parse_record_arrays(metadata, arrays_payload, manifest_row, list(metadata.get("names", [])))
    return metadata, selected, arrays


def run_phase(freeze_path: Path, freeze_sha256: str, preflight_path: Path,
              phase: str, output_path: Path) -> dict[str, Any]:
    freeze, freeze_sha = verify_freeze(freeze_path, freeze_sha256, preflight_path)
    preflight = read_json(preflight_path)
    if preflight.get("status") != "PREFLIGHT_PASSED_UNFROZEN":
        raise DecompositionError("a matching passing unfrozen preflight report is required before diagnostic run")
    preflight_sha = sha256_file(preflight_path)
    spec = protocol()
    receipt, receipt_members = archive_receipt(spec)
    archive_path = relative_input_path(ARCHIVE_RELATIVE_PATH)
    results = []
    eligible_by_stratum: dict[str, list[str]] = {"AN0": [], "AN1": []}
    with ReadOnlyTar(archive_path) as archive:
        run_manifest = json_from_bytes(archive.bytes(RUN_MANIFEST_MEMBER), RUN_MANIFEST_MEMBER)
        rollup = json_from_bytes(archive.bytes(ROLLUP_MEMBER), ROLLUP_MEMBER)
        run_state = json_from_bytes(archive.bytes(RUN_STATE_MEMBER), RUN_STATE_MEMBER)
        manifest_rows, _ = validate_manifest_and_rollup(spec, run_manifest, rollup, run_state, receipt_members)
        if phase == "smoke":
            ids = list(SMOKE_SAMPLE_IDS)
        elif phase == "full":
            ids = [str(value) for value in spec["cohort"]["sample_ids"]]
            if not SMOKE_PATH.is_file():
                raise DecompositionError("full-cohort run requires a successful native-archive smoke output")
            smoke = read_json(SMOKE_PATH)
            if smoke.get("phase") != "smoke" or smoke.get("parent_go_acknowledged") is not True or smoke.get("freeze_manifest_sha256") != freeze_sha:
                raise DecompositionError("full-cohort run requires the matching successful smoke result")
            if smoke.get("sample_ids") != list(SMOKE_SAMPLE_IDS) or smoke.get("status") != "COMPLETED_NATIVE_ARCHIVE_SMOKE":
                raise DecompositionError("smoke result does not contain the required 9, 1, 23, 24 record set")
        else:
            raise DecompositionError(f"unknown execution phase: {phase}")
        for sid in ids:
            manifest_row = manifest_rows[sid]
            metadata = json_from_bytes(archive.bytes(manifest_row["metadata_path"]), manifest_row["metadata_path"])
            payload = archive.bytes(manifest_row["arrays_path"])
            if sha256_bytes(payload) != manifest_row["arrays_sha256"]:
                raise DecompositionError(f"sample {sid} NPZ SHA-256 differs from run manifest")
            record_result = process_record(metadata, payload, manifest_row, receipt_members)
            results.append(record_result)
        for stratum in ("AN0", "AN1"):
            eligible_by_stratum[stratum] = [str(value) for value in rollup["by_anesthesia"][stratum]["eligible_animals"]]
    animals, animal_summary = animal_results(results, eligible_by_stratum, phase)
    expected_case_count = len(results) * 3
    expected_bridge_count = len(results)
    output = {
        "schema": "toyoshima_recency_error_decomposition_result_v1",
        "status": "COMPLETED_NATIVE_ARCHIVE_SMOKE" if phase == "smoke" else "COMPLETED_FULL_COHORT",
        "phase": phase,
        "parent_go_acknowledged": True,
        "freeze_manifest_sha256": freeze_sha,
        "preflight_report_sha256": preflight_sha,
        "source_hashes": freeze["source_hashes"],
        "workstream_hashes": freeze["workstream_hashes"],
        "archive_sha256": freeze["archive_sha256"],
        "receipt_sha256": freeze["receipt_sha256"],
        "sample_ids": [row["sample_id"] for row in results],
        "record_arm_case_count": expected_case_count,
        "gain_e5_R_bridge_pair_count": expected_bridge_count,
        "records": results,
        "animals": animals,
        "animal_summaries_by_stratum": animal_summary,
        "claim_limits": {
            "same_target_operational_error_accounting_only": True,
            "Ccenter_is_not_noise_variance_or_estimator_bias_variance": True,
            "Cmean_is_not_pure_intercept_attribution": True,
            "gain_is_not_physical_gain_or_causal_mechanism": True,
            "both_signs_of_M_and_B_retained_per_animal": True,
            "B_is_signed_recency_component_difference_not_absolute_MSE_superiority": True,
            "nonzero_Ccenter_only_rules_out_strict_prediction_constant_shift": True,
            "Ccenter_does_not_identify_biological_mean_mechanism": True,
            "E6_status_bounded_to_checked_project_materials": True,
            "no_future_test_mean_used_as_predictor": True,
            "no_new_fit_prediction_or_Y_normalization": True,
            "no_population_p_values_or_confidence_intervals": True,
            "no_E6_substitution": True,
        },
        "aggregation_contract": "Average channels within each record; average repeated-record losses and components within animal and AN stratum; only then form R and component-over-L5 ratios. B is the paired animal-level raw Ccenter difference on the common four-prediction mask.",
    }
    if phase == "smoke":
        if [row["sample_id"] for row in results] != list(SMOKE_SAMPLE_IDS):
            raise DecompositionError("smoke sample order differs from required 9, 1, 23, 24")
        sample23_24 = [row for row in results if row["animal"] == "23" and row["stratum"] == "AN0"]
        if {row["sample_id"] for row in sample23_24} != {"23", "24"}:
            raise DecompositionError("smoke did not include both repeat-record cases for animal 23")
        animal23 = next((row for row in animals if row["animal"] == "23" and row["stratum"] == "AN0"), None)
        gain23 = (animal23 or {}).get("contexts", {}).get("gain_e5_R_bridge", {}).get("input_gain_primary", {})
        record_gain23 = [row["gain_e5_R_bridge"].get("arms", {}).get("input_gain_primary", {}) for row in sample23_24]
        repeat_ratio_ok = False
        if len(record_gain23) == 2 and all(row.get("status") == "scored" for row in record_gain23) and gain23.get("status") == "scored":
            expected_l5 = float(np.mean([row["L5"] for row in record_gain23], dtype=np.float64))
            expected_l1 = float(np.mean([row["L1"] for row in record_gain23], dtype=np.float64))
            check_close(float(gain23["L5"]), expected_l5, (gain23["L5"], expected_l5), "smoke animal 23 repeated-record L5")
            check_close(float(gain23["L1"]), expected_l1, (gain23["L1"], expected_l1), "smoke animal 23 repeated-record L1")
            if expected_l5 > 0:
                expected_r = (expected_l5 - expected_l1) / expected_l5
                check_close(float(gain23["R"]), expected_r, (gain23["R"], expected_r),
                            "smoke animal 23 ratio after repeated-record averaging", dimensionless=True)
                repeat_ratio_ok = gain23.get("record_count") == 2
            else:
                repeat_ratio_ok = gain23.get("R") is None and gain23.get("ratio_status") == "undefined_zero_loss_denominator"
        geometry_by_id = {row["sample_id"]: row for row in results}
        offset_rows = [row for row in results if row["offset_procedural_control"].get("status") == "scored"]
        offset_ok = len(offset_rows) == len(SMOKE_SAMPLE_IDS) and all(
            row["offset_procedural_control"].get("offset_procedural_check", {}).get("centered_residual_vectors_agree") is True
            and row["offset_procedural_control"].get("offset_procedural_check", {}).get("Ccenter_near_zero") is True
            and row["offset_procedural_control"].get("offset_procedural_check", {}).get("centered_residuals_are_tested_for_agreement_not_zero") is True
            and row["offset_procedural_control"].get("offset_procedural_check", {}).get("centered_residuals_nonzero") is True
            for row in offset_rows
        )
        output["smoke_checks"] = {
            "sample_9_and_1_late_geometry_exercised": all(
                geometry_by_id[sid].get("late_geometry_status") == "verified"
                and set(geometry_by_id[sid].get("late_cells", {})) == {"ell1", "ell5"}
                for sid in ("9", "1")
            ),
            "sample_23_24_losses_averaged_before_animal_ratio": repeat_ratio_ok,
            "offset_centered_residual_vectors_agree_not_zeroed": offset_ok,
            "core_12_record_arm_cases": expected_case_count == 12,
            "four_gain_bridge_pairs": expected_bridge_count == 4,
        }
        if not all(output["smoke_checks"].values()):
            raise DecompositionError("required smoke geometry/support check failed")
    if phase == "full" and (expected_case_count != 60 or expected_bridge_count != 20):
        raise DecompositionError("full run output does not contain 60 core arm cases and 20 gain bridge pairs")
    write_json_new(output_path, output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze", help="freeze code, plan, inputs, runtime, and a passing preflight")
    freeze_parser.add_argument("--parent-approved", action="store_true", help="explicit parent approval for the official freeze has been received")
    freeze_parser.add_argument("--preflight", type=Path, default=PREFLIGHT_PATH)
    freeze_parser.add_argument("--output", type=Path, default=FREEZE_PATH)
    preflight_parser = commands.add_parser("preflight", help="verify archive/schema and old E5 loss/R bridge without an official freeze")
    preflight_parser.add_argument("--output", type=Path, default=PREFLIGHT_PATH)
    run_parser = commands.add_parser("run", help="account the frozen E5 predictions after explicit parent GO")
    run_parser.add_argument("--go", action="store_true", help="explicit parent computational GO has been received")
    run_parser.add_argument("--freeze-sha256", required=True)
    run_parser.add_argument("--preflight", type=Path, default=PREFLIGHT_PATH)
    run_parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    run_parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "freeze":
            result = freeze_command(args.preflight, args.output, args.parent_approved)
        elif args.command == "preflight":
            result = preflight_command(args.output)
        elif args.command == "run":
            if not args.go:
                raise DecompositionError("run requires explicit --go after parent review")
            output_path = args.output or (SMOKE_PATH if args.phase == "smoke" else RESULTS_PATH)
            result = run_phase(FREEZE_PATH, args.freeze_sha256, args.preflight, args.phase, output_path)
        else:
            raise DecompositionError(f"unknown command: {args.command}")
    except (DecompositionError, OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, tarfile.TarError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    if args.command == "freeze":
        print(json.dumps({"status": result["status"], "freeze_manifest": str(args.output),
                          "freeze_manifest_sha256": sha256_file(args.output),
                          "preflight_report_sha256": result["preflight_report_sha256"],
                          "no_decomposition_scores_computed": result["no_decomposition_scores_computed"]}, sort_keys=True))
    elif args.command == "preflight":
        print(json.dumps({"status": result["status"], "preflight_report": str(args.output),
                          "preflight_report_sha256": sha256_file(args.output),
                          "input_snapshot_sha256": result["input_snapshot_sha256"],
                          "record_count": result["record_count"], "cell_count": result["cell_count"],
                          "archive_member_count": result["archive_member_count"],
                          "component_computation_executed": result["component_computation_executed"]}, sort_keys=True))
    else:
        print(json.dumps({"status": result["status"], "phase": result["phase"],
                          "record_count": len(result["records"]),
                          "record_arm_case_count": result["record_arm_case_count"],
                          "gain_e5_R_bridge_pair_count": result["gain_e5_R_bridge_pair_count"],
                          "output": str(output_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

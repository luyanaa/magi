"""Hash-bound, streamed E5 execution and no-refit replay.

The revision_2 preflight revalidates only the frozen source/calibration/prediction bridges.
Revision_2 E5 windows require this revision freeze and explicit --go; v1 smoke exposure
is recorded as immutable ancestry, not described as blinded or as preceding all E5 work.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import io
import json
import math
import os
import sys
sys.dont_write_bytecode = True
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

import pure_core as core

ROOT = Path(__file__).resolve().parent
EXECUTION_HOME = ROOT.parent
PROJECT_EXPERIMENTS = EXECUTION_HOME.parent
DESIGN_ROOT = PROJECT_EXPERIMENTS / "toyoshima_state_recency_design"
GAIN_ROOT = PROJECT_EXPERIMENTS / "toyoshima_gain_kernel_20261030"
CONTROL_ROOT = PROJECT_EXPERIMENTS / "toyoshima_control_20261029"
PROTOCOL_PATH = DESIGN_ROOT / "protocol.json"
PLAN_PATH = DESIGN_ROOT / "window_plan.json"
DESIGN_VALIDATION_PATH = DESIGN_ROOT / "design_validation.json"
INDEPENDENT_VALIDATION_PATH = DESIGN_ROOT / "independent_design_validation.json"
METADATA_FEASIBILITY_PATH = DESIGN_ROOT / "metadata_feasibility.json"
DATASET_MANIFEST_PATH = CONTROL_ROOT / "dataset/manifest.json"
EVIDENCE_PATH = GAIN_ROOT / "evidence_v2.tar"
INPUTS_PATH = GAIN_ROOT / "inputs_v2.tar"
RUN_MANIFEST_PATH = GAIN_ROOT / "run_manifest.json"
INPUT_INDEX_PATH = GAIN_ROOT / "input_archive_manifest_v2.json"
CASE_INDEX_PATH = GAIN_ROOT / "reports/case_index.json"
OLD_PROTOCOL_PATH = GAIN_ROOT / "protocol.json"
SOURCE_PLAN_PATH = ROOT / "source_plan.json"
CONTRACT_PATH = ROOT / "execution_contract.json"
PURE_CORE_PATH = ROOT / "pure_core.py"
DRIVER_PATH = ROOT / "e5_experiment.py"
INDEPENDENT_AUDIT_PLAN_PATH = EXECUTION_HOME / "independent" / "audit_plan.json"
V1_FREEZE_PATH = EXECUTION_HOME / "freeze_manifest.json"
V1_DRIVER_PATH = EXECUTION_HOME / "e5_experiment.py"
V1_PURE_CORE_PATH = EXECUTION_HOME / "pure_core.py"
V1_FAILED_RUN_ROOT = EXECUTION_HOME / "runs" / "smoke_20261030T035143Z"
V1_FAILED_RUN_STATE_PATH = V1_FAILED_RUN_ROOT / "run_state.json"
FREEZE_PATH = ROOT / "freeze_manifest.json"
V1_FREEZE_SHA256 = "5abbec5ea7847b7f17e215bdef122d631a5c13872a2b40674735963637b2c41c"
V1_FAILED_RUN_STATE_SHA256 = "28bfe568343ec3d7fd5d3c3658986b7ab82553a93dcafa7fa8003e09c8a580a7"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
BYTECODE_ENV = "PYTHONDONTWRITEBYTECODE"

PIN = {
    "protocol": "de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf",
    "dataset_manifest": "a18f54b16fefba36861761fb0e2fd8cb5596e93a3aa92b95f89f671ca6455151",
    "evidence": "9b77fbc23e6a22290a3d0981ac52f09d96ba68ec4f0d265b77482e38cef7a031",
    "evidence_bytes": 753070080,
    "inputs": "3fe4cfa598ce4131b2a2b31d19a21b571bd5628c068812444b66dd07209c56d0",
    "inputs_bytes": 87572480,
    "gain_code": "b4ddefeedf3c0e39c5cb262d95ca29f764190d9b00d720cf168bc49231dd5dda",
    "legacy_core": "545efd88c30db27d0b35112b6d1011292c33dcdc437b4d271e358e8a1278cef3",
    "run_manifest": "47f0179298712d720419de9178f673c3ba8a01190faa01e1395b14a098d07be7",
    "input_index": "22854ed2581f11521dae4423a9589b4c8bfe3387f93ceba1092abb6881ff605e",
    "case_index": "b04167207b28c2a6ac36ed1a80b5ffa1649d6aed0027ae448221d131dd42ec5b",
    "old_protocol": "94a4d0cd8419432ea6fa670ab899083991cd2a540f51ea3b46ea80716ea289ce",
    "input_source_protocol": "a8402e58113b3df2ead76c258d2995e19720bdcadd6a4fb33edb7760e0caf15f",
    "old_audit": "5a5fbd0893ffeb6c57dd5c0664ad46b71cab0d6134250780ab048954f72ea3eb",
    "old_cache_manifest": "2d493347361ddcaccfd5a7bee65576626e746e2faf1b69ba24f4fd918126862c",
}

OLD_ARM_NAMES = (
    "shared_input_only", "offset_only", "input_gain_primary",
    "drift_nuisance_control", "phase_template_control",
    "five_coefficient_flexibility_reference",
)
FIT_ARMS = OLD_ARM_NAMES[1:]
CELLS_PER_RECORD = 11
GROUP_NAMES = ("all_named", "prespecified_sensory", "ASEL_only", "ASER_only")
SENSORY = ("ASEL", "ASER", "BAGL", "BAGR")
SOURCE_FAMILIES = {
    "input": np.arange(6, 12, dtype=np.int64),
    "phase": np.asarray([6, 17, 18, 19, 20, 21, 22], dtype=np.int64),
    "joint": np.arange(0, 12, dtype=np.int64),
}
OLD_TO_FIT_ARM = {
    "offset_only": "offset_only",
    "input_gain_primary": "input_gain_primary",
    "drift_nuisance_control": "drift_nuisance_control",
    "phase_template_control": "phase_template_control",
    "five_coefficient_flexibility_reference": "five_coefficient_flexibility_reference",
}
TOL = {
    "truth": {"atol": 1e-12, "rtol": 0.0},
    "known": {"atol": 1e-12, "rtol": 0.0},
    "prefix": {"atol": 1e-12, "rtol": 0.0},
    "parameter": {"atol": 1e-8, "rtol": 1e-10},
    "prediction": {"atol": 1e-8, "rtol": 1e-10},
    "loss": {"atol": 1e-9, "rtol": 1e-12},
}


class PreflightError(RuntimeError):
    pass


class Archive:
    """Read-only tar archive with bounded member access."""
    def __init__(self, path: Path):
        self.path = path
        self.tar = tarfile.open(path, "r:")
        self.members = {member.name: member for member in self.tar.getmembers() if member.isfile()}

    def raw(self, name: str) -> bytes:
        member = self.members.get(name)
        if member is None:
            raise KeyError(f"missing archive member {name}")
        handle = self.tar.extractfile(member)
        if handle is None:
            raise ValueError(f"cannot read archive member {name}")
        return handle.read()

    def json(self, name: str) -> Any:
        return json.loads(self.raw(name))

    def npz(self, name: str, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
        payload = self.raw(name)
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            requested = archive.files if keys is None else keys
            missing = [key for key in requested if key not in archive.files]
            if missing:
                raise ValueError(f"{name} lacks required arrays: {missing}")
            return {key: archive[key].copy() for key in requested}

    def close(self) -> None:
        self.tar.close()


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures: list[dict[str, Any]] = []
        self.maxima: dict[str, dict[str, float | int | None]] = {}
        self.unsupported_counts: dict[str, int] = {}

    def check(self, name: str, ok: bool, detail: Any = None) -> None:
        self.checks += 1
        if not ok:
            self.failures.append({"check": name, "detail": detail})

    def compare(self, name: str, reference: Any, actual: Any,
                atol: float, rtol: float) -> dict[str, Any]:
        result = compare_numeric(reference, actual, atol, rtol)
        category = name.split(".", 1)[0]
        summary = self.maxima.setdefault(category, {
            "comparison_count": 0,
            "max_absolute_error": 0.0,
            "max_scaled_error": 0.0,
            "max_relative_error_nonzero_reference": 0.0,
            "matching_nan_count": 0,
            "nan_mask_mismatch_count": 0,
            "unexpected_infinity_count": 0,
            "finite_pair_count": 0,
        })
        summary["comparison_count"] += 1
        for key in ("max_absolute_error", "max_scaled_error", "max_relative_error_nonzero_reference"):
            value = result.get(key)
            if value is not None:
                summary[key] = max(float(summary[key] or 0.0), float(value))
        for key in ("matching_nan_count", "nan_mask_mismatch_count", "unexpected_infinity_count", "finite_pair_count"):
            summary[key] = int(summary[key] or 0) + int(result.get(key, 0))
        self.unsupported_counts[category] = self.unsupported_counts.get(category, 0) + int(result.get("matching_nan_count", 0))
        self.checks += 1
        if not result["passed"]:
            self.failures.append({"check": name, "detail": result})
        return result


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_member(archive: Archive, name: str) -> tuple[int, str]:
    member = archive.members.get(name)
    if member is None:
        raise KeyError(f"missing archive member {name}")
    handle = archive.tar.extractfile(member)
    if handle is None:
        raise ValueError(f"cannot stream archive member {name}")
    digest = hashlib.sha256()
    count = 0
    while True:
        chunk = handle.read(1 << 20)
        if not chunk:
            break
        digest.update(chunk)
        count += len(chunk)
    return count, digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_json(path: Path, value: Any) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, sort_keys=True,
                               indent=2, allow_nan=False) + "\n", encoding="utf-8")


def unique_report_path(stem: str) -> Path:
    index = 1
    while True:
        path = ROOT / f"{stem}_{index:02d}.json"
        if not path.exists():
            return path
        index += 1


def compare_numeric(reference: Any, actual: Any, atol: float, rtol: float) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(actual, dtype=np.float64)
    result: dict[str, Any] = {
        "passed": False,
        "shape": [list(ref.shape), list(got.shape)],
        "matching_nan_count": 0,
        "nan_mask_mismatch_count": 0,
        "unexpected_infinity_count": 0,
        "finite_pair_count": 0,
        "max_absolute_error": 0.0,
        "max_scaled_error": 0.0,
        "max_relative_error_nonzero_reference": None,
        "zero_reference_nonzero_error_count": 0,
    }
    if ref.shape != got.shape:
        result["reason"] = "shape_mismatch"
        return result
    nan_ref, nan_got = np.isnan(ref), np.isnan(got)
    matching_nan = nan_ref & nan_got
    mismatch = nan_ref ^ nan_got
    result["matching_nan_count"] = int(matching_nan.sum())
    result["nan_mask_mismatch_count"] = int(mismatch.sum())
    comparable = ~(nan_ref | nan_got)
    infinities = comparable & (~np.isfinite(ref) | ~np.isfinite(got))
    result["unexpected_infinity_count"] = int(infinities.sum())
    finite = comparable & np.isfinite(ref) & np.isfinite(got)
    result["finite_pair_count"] = int(finite.sum())
    if finite.any():
        errors = np.abs(got[finite] - ref[finite])
        allowance = atol + rtol * np.maximum(np.abs(ref[finite]), np.abs(got[finite]))
        scaled = np.divide(errors, allowance, out=np.full(errors.shape, np.inf), where=allowance > 0)
        scaled[(allowance == 0) & (errors == 0)] = 0.0
        nonzero = np.abs(ref[finite]) > 0
        result["max_absolute_error"] = float(errors.max(initial=0.0))
        result["max_scaled_error"] = float(scaled.max(initial=0.0))
        if nonzero.any():
            result["max_relative_error_nonzero_reference"] = float(
                (errors[nonzero] / np.abs(ref[finite][nonzero])).max(initial=0.0))
        result["zero_reference_nonzero_error_count"] = int(np.sum((~nonzero) & (errors > 0)))
    result["passed"] = bool(
        result["nan_mask_mismatch_count"] == 0
        and result["unexpected_infinity_count"] == 0
        and result["max_scaled_error"] <= 1.0
    )
    if not result["passed"]:
        result["reason"] = "finite_or_support_mismatch"
    return result


def assert_threads() -> dict[str, Any]:
    settings = {name: os.environ.get(name) for name in THREAD_ENV}
    if any(settings[name] != "1" for name in THREAD_ENV):
        raise RuntimeError(f"native thread limits must all equal 1; got {settings}")
    if os.environ.get(BYTECODE_ENV) != "1":
        raise RuntimeError(f"{BYTECODE_ENV} must be 1")
    return {
        "python_implementation": sys.implementation.name,
        "python_version": sys.version.split()[0],
        "numpy_version": importlib.metadata.version("numpy"),
        "scipy_version": importlib.metadata.version("scipy"),
        "byteorder": sys.byteorder,
        "native_thread_environment": settings,
        "bytecode_writes_disabled": True,
    }


def verify_file(path: Path, expected_sha: str, audit: Audit, label: str) -> str:
    actual = sha256_file(path)
    audit.check(f"sha256.{label}", actual == expected_sha,
                None if actual == expected_sha else {"expected": expected_sha, "actual": actual})
    return actual


def verify_tar_index(archive: Archive, expected_entries: list[dict],
                     audit: Audit, label: str) -> None:
    expected = {str(item["path"]): item for item in expected_entries}
    actual_names = set(archive.members)
    audit.check(f"{label}.member_set", actual_names == set(expected),
                {"expected_count": len(expected), "actual_count": len(actual_names)})
    for name, item in expected.items():
        if name not in archive.members:
            audit.check(f"{label}.member.{name}", False, "member absent")
            continue
        size, digest = sha256_member(archive, name)
        audit.check(f"{label}.member.{name}", size == int(item.get("bytes", item.get("size_bytes", -1)))
                    and digest == item["sha256"],
                    None if size == int(item.get("bytes", item.get("size_bytes", -1)))
                    and digest == item["sha256"] else {
                        "expected_bytes": item.get("bytes", item.get("size_bytes")),
                        "actual_bytes": size,
                        "expected_sha256": item["sha256"],
                        "actual_sha256": digest,
                    })


def verify_inputs_and_evidence(audit: Audit) -> tuple[Archive, Archive, dict, dict, dict]:
    run_manifest = json.loads(RUN_MANIFEST_PATH.read_text(encoding="utf-8"))
    input_index = json.loads(INPUT_INDEX_PATH.read_text(encoding="utf-8"))
    external_case_index = json.loads(CASE_INDEX_PATH.read_text(encoding="utf-8"))
    dataset_manifest_disk = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    verify_file(RUN_MANIFEST_PATH, PIN["run_manifest"], audit, "run_manifest")
    verify_file(INPUT_INDEX_PATH, PIN["input_index"], audit, "input_index")
    verify_file(CASE_INDEX_PATH, PIN["case_index"], audit, "case_index")
    verify_file(DATASET_MANIFEST_PATH, PIN["dataset_manifest"], audit, "dataset_manifest")
    verify_file(OLD_PROTOCOL_PATH, PIN["old_protocol"], audit, "legacy_run_protocol")
    evidence = Archive(EVIDENCE_PATH)
    inputs = Archive(INPUTS_PATH)
    audit.check("archive.evidence_size", EVIDENCE_PATH.stat().st_size == PIN["evidence_bytes"],
                {"actual_bytes": EVIDENCE_PATH.stat().st_size})
    verify_file(EVIDENCE_PATH, PIN["evidence"], audit, "evidence_archive")
    audit.check("archive.inputs_size", INPUTS_PATH.stat().st_size == PIN["inputs_bytes"],
                {"actual_bytes": INPUTS_PATH.stat().st_size})
    verify_file(INPUTS_PATH, PIN["inputs"], audit, "inputs_archive")
    verify_tar_index(evidence, run_manifest["archive_member_index"], audit, "evidence")
    verify_tar_index(inputs, input_index["members"], audit, "inputs")
    embedded_index = evidence.json("reports/case_index.json")
    audit.check("case_index.embedded_matches_external",
                canonical_json(embedded_index) == canonical_json(external_case_index))
    audit.check("case_index.primary20_count",
                sum(str(row["case_key"]).startswith("primary20/") for row in external_case_index) == 20)
    audit.check("run_manifest.expected_binding",
                run_manifest.get("run", {}).get("archive_sha256") == PIN["evidence"]
                and run_manifest.get("run", {}).get("archive_bytes") == PIN["evidence_bytes"]
                and run_manifest.get("implementation_sha256") == PIN["gain_code"]
                and run_manifest.get("pure_core_sha256") == PIN["legacy_core"]
                and run_manifest.get("protocol_sha256") == PIN["old_protocol"]
                and run_manifest.get("input_archive_sha256") == PIN["inputs"]
                and run_manifest.get("input_archive_index_sha256") == PIN["input_index"])
    input_index_by_path = {str(item["path"]): item for item in input_index["members"]}
    dataset_bytes = inputs.raw("source/dataset/manifest.json")
    audit.check("dataset_manifest.archive_matches_disk",
                sha256_bytes(dataset_bytes) == PIN["dataset_manifest"]
                and canonical_json(json.loads(dataset_bytes)) == canonical_json(dataset_manifest_disk))
    archived_source_hashes = {
        "code/gain_experiment.py": PIN["gain_code"],
        "code/pure_core.py": PIN["legacy_core"],
        "source/protocol.json": PIN["input_source_protocol"],
        "source/dataset/manifest.json": PIN["dataset_manifest"],
        "source/training_cache/manifest.json": PIN["old_cache_manifest"],
    }
    audit.check("input_archive_index.source_protocol_pin",
                input_index_by_path.get("source/protocol.json", {}).get("sha256") == PIN["input_source_protocol"])
    for name, expected_sha in archived_source_hashes.items():
        member = inputs.members.get(name)
        actual_sha = sha256_member(inputs, name)[1] if member is not None else None
        audit.check(f"inputs.pinned_member.{name}", actual_sha == expected_sha,
                    None if actual_sha == expected_sha else {"expected": expected_sha, "actual": actual_sha})
    for name in ("source/dataset/manifest.json", "source/training_cache/manifest.json"):
        audit.check(f"inputs.indexed_source.{name}", name in input_index_by_path)
    return evidence, inputs, run_manifest, input_index, dataset_manifest_disk


def verify_design_inputs(audit: Audit) -> tuple[dict, dict, dict, dict, dict]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    design_validation = json.loads(DESIGN_VALIDATION_PATH.read_text(encoding="utf-8"))
    independent_validation = json.loads(INDEPENDENT_VALIDATION_PATH.read_text(encoding="utf-8"))
    feasibility = json.loads(METADATA_FEASIBILITY_PATH.read_text(encoding="utf-8"))
    verify_file(PROTOCOL_PATH, PIN["protocol"], audit, "e5_protocol")
    audit.check("protocol.e5_scope", protocol.get("E5", {}).get("status") == "DESIGN_ONLY_NO_NEW_NEURAL_WINDOWS_FIT_OR_SCORE")
    audit.check("protocol.e6_boundary", protocol.get("E6", {}).get("status") == "FUTURE_DESIGN_NOT_COLLECTION_READY"
                and protocol.get("E6", {}).get("sample_size_and_gate", {}).get("collection_ready") is False)
    audit.check("protocol.e7_boundary", protocol.get("E7", {}).get("status") == "OPTIONAL_SEPARATE_QUESTION_NOT_IN_E6")
    audit.check("plan.protocol_pin", plan.get("inputs", {}).get("protocol_sha256") == PIN["protocol"]
                and plan.get("window_spec", {}).get("protocol_spec") == protocol.get("E5", {}).get("window_spec"))
    audit.check("plan.source_pins", plan.get("inputs", {}).get("dataset_manifest_sha256") == PIN["dataset_manifest"]
                and plan.get("inputs", {}).get("case_index_sha256") == PIN["case_index"])
    for label, receipt in (("design_validation", design_validation),
                           ("independent_validation", independent_validation)):
        receipt_protocol = receipt.get("inputs", {}).get("protocol_sha256") if label == "design_validation" else receipt.get("protocol_sha256")
        audit.check(f"{label}.protocol_pin", receipt_protocol == PIN["protocol"])
    audit.check("design_validation.no_failures",
                design_validation.get("summary", {}).get("records_valid") == 20
                and not design_validation.get("summary", {}).get("checks_failed"))
    audit.check("independent_validation.passed",
                independent_validation.get("independent_checks_passed") == independent_validation.get("independent_checks_total"))
    source_files = {item["path"]: item for item in feasibility.get("source_files_read_only", [])}
    audit.check("feasibility.dataset_pin",
                source_files.get("experiments/toyoshima_control_20261029/dataset/manifest.json", {}).get("sha256") == PIN["dataset_manifest"])
    audit.check("feasibility.archive_case_count",
                feasibility.get("provenance_cross_check", {}).get("case_index_rows") == 44
                and feasibility.get("cohort_inventory", {}).get("records") == 20)
    design_text = (DESIGN_ROOT / "DESIGN.zh-CN.md").read_text(encoding="utf-8")
    stale_phrase_present = "最终协议 pin 的同一 fast-session rebind 待完成" in design_text
    clarification = {
        "frozen_design_document_edited": False,
        "stale_line34_phrase_present": stale_phrase_present,
        "current_protocol_sha256": sha256_file(PROTOCOL_PATH),
        "window_plan_protocol_sha256": plan.get("inputs", {}).get("protocol_sha256"),
        "design_validation_protocol_sha256": design_validation.get("inputs", {}).get("protocol_sha256"),
        "independent_validation_protocol_sha256": independent_validation.get("protocol_sha256"),
        "interpretation": "The frozen protocol is already bound by the window plan and both validation receipts; the stale prose remains untouched and is clarified only in this execution record.",
    }
    return protocol, plan, design_validation, independent_validation, {"feasibility": feasibility, "stale_design_clarification": clarification}


def compare_exact(audit: Audit, label: str, expected: Any, actual: Any) -> None:
    audit.check(label, expected == actual, None if expected == actual else {"expected": expected, "actual": actual})


def prefix_normalization(calcium: np.ndarray, row: dict) -> tuple[np.ndarray, np.ndarray, int]:
    stop = min(int(np.floor(float(row["first_frame"]))) - 1,
               int(np.floor(60.0 * float(row["fps"]))))
    means = np.full(calcium.shape[1], np.nan, dtype=np.float64)
    scales = np.full(calcium.shape[1], np.nan, dtype=np.float64)
    if stop <= 0:
        return means, scales, stop
    for channel in range(calcium.shape[1]):
        prefix = calcium[:stop, channel]
        prefix = prefix[np.isfinite(prefix)]
        if prefix.size >= 30:
            mean = float(prefix.mean())
            scale = float(prefix.std())
            if scale > 1e-8:
                means[channel] = mean
                scales[channel] = scale
    return means, scales, stop


def normalize(calcium: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    normalized = np.full(calcium.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(mean) & np.isfinite(scale) & (scale > 0)
    normalized[:, valid] = (calcium[:, valid] - mean[valid]) / scale[valid]
    return normalized


def legacy_windows(row: dict) -> dict[str, tuple[int, int]]:
    n = core.cycle_count(row)
    return {
        "early_calibration": (core.cycle_boundary(row, 0), core.cycle_boundary(row, 2)),
        "near_assessment": (core.cycle_boundary(row, 3), core.cycle_boundary(row, 5)),
        "recent_calibration": (core.cycle_boundary(row, n - 5), core.cycle_boundary(row, n - 3)),
        "far_assessment": (core.cycle_boundary(row, n - 2), core.cycle_boundary(row, n)),
    }


def e5_record_cells(row: dict) -> dict[str, Any]:
    n = core.cycle_count(row)
    anchors = {"early": 7, "mid": (n + 5) // 2, "late": n - 2}
    cells: list[dict[str, Any]] = []
    targets = []
    for anchor, j in anchors.items():
        test_cycles = (j, j + 2)
        test_frames = (core.cycle_boundary(row, j), core.cycle_boundary(row, j + 2))
        target_key = f"{row['sample_id']}|{anchor}"
        target_cells = []
        alias = None
        onset = {
            "cell_id": f"{row['sample_id']}|{anchor}|onset_bridge",
            "sample_id": row["sample_id"], "anchor": anchor, "anchor_cycle": j,
            "target_key": target_key, "calibration_name": "onset_bridge",
            "calibration_cycles": (0, 2), "assessment_cycles": test_cycles,
            "calibration_frames": (core.cycle_boundary(row, 0), core.cycle_boundary(row, 2)),
            "assessment_frames": test_frames, "ell": None,
        }
        cells.append(onset)
        target_cells.append(onset["cell_id"])
        for ell in (1, 3, 5):
            cal_cycles = (j - ell - 2, j - ell)
            if anchor == "early" and ell == 5:
                if cal_cycles != (0, 2):
                    raise ValueError("frozen early ell5 alias is not the onset bridge")
                alias = {"alias_cell_id": f"{row['sample_id']}|early|ell5",
                         "canonical_cell_id": onset["cell_id"]}
                continue
            cell = {
                "cell_id": f"{row['sample_id']}|{anchor}|ell{ell}",
                "sample_id": row["sample_id"], "anchor": anchor, "anchor_cycle": j,
                "target_key": target_key, "calibration_name": f"ell{ell}",
                "calibration_cycles": cal_cycles, "assessment_cycles": test_cycles,
                "calibration_frames": (core.cycle_boundary(row, cal_cycles[0]),
                                       core.cycle_boundary(row, cal_cycles[1])),
                "assessment_frames": test_frames, "ell": ell,
            }
            cells.append(cell)
            target_cells.append(cell["cell_id"])
        targets.append({"target_key": target_key, "anchor": anchor, "anchor_cycle": j,
                        "assessment_cycles": test_cycles, "assessment_frames": test_frames,
                        "cell_ids": target_cells, "aliases": [alias] if alias else []})
    unique_calibrations = sorted({cell["calibration_cycles"] for cell in cells})
    return {"sample_id": str(row["sample_id"]), "N": n, "anchors": anchors,
            "cells": cells, "targets": targets, "unique_calibrations": unique_calibrations}


def validate_window_plan(row: dict, generated: dict, planned: dict, audit: Audit) -> None:
    sid = str(row["sample_id"])
    audit.check(f"windows.{sid}.N", generated["N"] == int(planned["N"]))
    audit.check(f"windows.{sid}.anchors", generated["anchors"] == planned["anchors"])
    planned_cells = {str(cell["cell_id"]): cell for cell in planned["cells"]}
    actual_cells = {cell["cell_id"]: cell for cell in generated["cells"]}
    audit.check(f"windows.{sid}.cell_ids", set(actual_cells) == set(planned_cells),
                {"expected": len(planned_cells), "actual": len(actual_cells)})
    for cell_id, cell in actual_cells.items():
        other = planned_cells.get(cell_id)
        if other is None:
            continue
        for field, value in (("calibration_cycles", list(cell["calibration_cycles"])),
                             ("assessment_cycles", list(cell["assessment_cycles"])),
                             ("calibration_frames", list(cell["calibration_frames"])),
                             ("assessment_frames", list(cell["assessment_frames"]))):
            audit.check(f"windows.{sid}.{cell_id}.{field}", other.get(field) == value,
                        None if other.get(field) == value else {"planned": other.get(field), "generated": value})
    audit.check(f"windows.{sid}.cell_count", len(generated["cells"]) == 11)
    seen_tests = []
    for target in generated["targets"]:
        lo, hi = target["assessment_cycles"]
        audit.check(f"windows.{sid}.{target['anchor']}.test_bounds", 0 <= lo < hi <= generated["N"])
        seen_tests.append((lo, hi))
        for cell_id in target["cell_ids"]:
            cell = actual_cells[cell_id]
            clo, chi = cell["calibration_cycles"]
            audit.check(f"windows.{sid}.{cell_id}.cal_bounds", 0 <= clo < chi <= generated["N"] and chi - clo == 2)
            audit.check(f"windows.{sid}.{cell_id}.chronology", chi <= lo)
            if cell["ell"] is not None:
                audit.check(f"windows.{sid}.{cell_id}.gap", lo - chi == int(cell["ell"]))
            else:
                audit.check(f"windows.{sid}.{cell_id}.onset", (clo, chi) == (0, 2))
    ordered = sorted(seen_tests)
    audit.check(f"windows.{sid}.tests_disjoint", all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])))


def h10_source_window(row: dict) -> dict[str, int]:
    n = core.cycle_count(row)
    train_cycles = int(np.floor(2.0 * n / 3.0))
    train_end = int(np.floor(row["first_frame"] + train_cycles * 2.0 * row["half_period_frames"]))
    target_start = int(np.floor(row["first_frame"])) + int(np.rint(20.0 * row["fps"])) + int(np.rint(10.0 * row["fps"]))
    return {"old_train_cycles": train_cycles, "train_end_exclusive": train_end,
            "h10_target_start_inclusive": target_start, "h10_target_end_exclusive": train_end,
            "h10_nominal_target_count": max(0, train_end - target_start)}


def reconstruct_source_models(inputs: Archive, dataset: dict, primary_rows: list[dict],
                              target_row: dict, names: list[str], cache_map: dict[str, dict],
                              old_channels: list[dict], source_arrays: dict[str, np.ndarray],
                              audit: Audit, sid: str) -> dict[str, Any]:
    by_id = {str(row["sample_id"]): row for row in primary_rows}
    all_rows = {str(row["sample_id"]): row for row in dataset["records"]}
    target_animal = str(target_row["animal"])
    target_anesthesia = int(target_row["anesthesia"])
    excluded = sorted([str(row["sample_id"]) for row in dataset["records"]
                       if str(row["animal"]) == target_animal], key=int)
    min_source = 140
    families = {
        "input": (np.arange(6, 12, dtype=np.int64), "src_input_beta", "src_input_scale", "src_input_intercept"),
        "phase": (np.asarray([6, 17, 18, 19, 20, 21, 22], dtype=np.int64), "src_phase_beta", "src_phase_scale", "src_phase_intercept"),
        "joint": (np.arange(0, 12, dtype=np.int64), "src_joint_beta", "src_joint_scale", "src_joint_intercept"),
    }
    report = {"channels_checked": len(names), "donor_record_uses": 0,
              "absent_label_candidates": 0, "source_family_fit_counts": {name: 0 for name in families}}
    for channel, neuron in enumerate(names):
        candidates = []
        records_by_animal: dict[str, list[dict[str, Any]]] = {}
        for donor in sorted(primary_rows, key=lambda item: int(item["sample_id"])):
            if int(donor["anesthesia"]) != target_anesthesia or str(donor["animal"]) == target_animal:
                continue
            d_sid = str(donor["sample_id"])
            donor_cache = cache_map[d_sid]
            donor_names = donor_cache["names"].astype(str).tolist()
            source_window = h10_source_window(donor)
            if neuron not in donor_names:
                entry = {"sample_id": d_sid, "animal": str(donor["animal"]),
                         "anesthesia": int(donor["anesthesia"]), "status": "channel_absent",
                         "count": 0, "source_window": source_window}
                report["absent_label_candidates"] += 1
            else:
                moment = core.moment(donor_cache, donor_names.index(neuron), 10)
                count = 0 if moment is None else int(moment["count"])
                status = "used" if moment is not None and count >= min_source else "below_source_minimum"
                entry = {"sample_id": d_sid, "animal": str(donor["animal"]),
                         "anesthesia": int(donor["anesthesia"]), "status": status,
                         "count": count, "source_window": source_window}
                if status == "used":
                    records_by_animal.setdefault(str(donor["animal"]), []).append(
                        {"sample_id": d_sid, "moment": moment, "count": count})
                    report["donor_record_uses"] += 1
            candidates.append(entry)
        animal_stats = []
        animal_rows = []
        for animal in sorted(records_by_animal, key=int):
            records = records_by_animal[animal]
            animal_stats.append(core.combine_moments([entry["moment"] for entry in records]))
            animal_rows.append({"animal": animal,
                                "sample_ids": [entry["sample_id"] for entry in records],
                                "record_counts": [entry["count"] for entry in records],
                                "record_weighting": "equal records"})
        stats = core.combine_moments(animal_stats) if len(animal_stats) >= 3 else None
        detail = {"target_anesthesia": target_anesthesia,
                  "candidate_records_same_anesthesia_only": True,
                  "candidate_records": candidates, "donor_animals": animal_rows,
                  "donor_animal_count": len(animal_rows),
                  "used_source_record_ids": [entry["sample_id"] for entry in candidates if entry["status"] == "used"],
                  "target_animal_excluded_record_ids_all_strata": excluded,
                  "distinct_donor_rule": "equal valid source records within animal, then equal animals",
                  "status": "supported" if stats is not None else "fewer_than_3_donor_animals"}
        old_channel = old_channels[channel]
        old_source = old_channel.get("source", {})
        old_donors = old_source.get("donors", {})
        for field in ("target_anesthesia", "candidate_records_same_anesthesia_only",
                      "candidate_records", "donor_animals", "donor_animal_count",
                      "used_source_record_ids", "target_animal_excluded_record_ids_all_strata",
                      "distinct_donor_rule", "status"):
            audit.check(f"source.{sid}.{neuron}.donors.{field}", old_donors.get(field) == detail[field],
                        None if old_donors.get(field) == detail[field]
                        else {"old": old_donors.get(field), "recomputed": detail[field]})
        expected_statuses = {"input": old_source.get("input_source_status"),
                             "phase": old_source.get("phase_source_status"),
                             "joint": old_source.get("joint_source_status")}
        reconstructed = {}
        for family, (columns, beta_key, scale_key, intercept_key) in families.items():
            status = "unsupported_donors" if stats is None else "fitted"
            fit = None
            reason = "fewer_than_3_donor_animals" if stats is None else ""
            if stats is not None:
                try:
                    fit = core.fit_ridge(stats, columns, 0.001)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                    status = "source_fit_failed"
                    reason = f"{type(error).__name__}: {error}"
            actual_status = expected_statuses[family]
            audit.check(f"source.{sid}.{neuron}.{family}.status", actual_status == status,
                        None if actual_status == status else {"old": actual_status, "recomputed": status})
            report["source_family_fit_counts"][family] += int(status == "fitted")
            if fit is None:
                beta = np.full(source_arrays[beta_key].shape[1], np.nan)
                scale = np.full(source_arrays[scale_key].shape[1], np.nan)
                intercept = np.nan
            elif family == "input":
                beta, scale, intercept = fit["coefficient"][6:12], fit["scale"], fit["intercept"]
            elif family == "phase":
                beta = np.r_[fit["coefficient"][6], fit["coefficient"][17:23]]
                scale, intercept = fit["scale"], fit["intercept"]
            else:
                beta, scale, intercept = fit["coefficient"][0:12], fit["scale"], fit["intercept"]
            reconstructed[family] = {"status": status, "reason": reason, "fit": fit,
                                      "beta": beta, "scale": scale, "intercept": intercept,
                                      "donors": detail}
            for key, expected, actual in ((beta_key, source_arrays[beta_key][channel], beta),
                                          (scale_key, source_arrays[scale_key][channel], scale),
                                          (intercept_key, source_arrays[intercept_key][channel], intercept)):
                comparison = audit.compare(f"source.{sid}.{neuron}.{key}", expected, actual,
                                           TOL["parameter"]["atol"], TOL["parameter"]["rtol"])
                if not comparison["passed"]:
                    pass
        audit.check(f"source.{sid}.{neuron}.used_input_status", old_source.get("input_source_status") in ("fitted", "unsupported_donors", "source_fit_failed"))
        report["channels_checked"] += 0
    return report


def _fit_target_correction(y: np.ndarray, base: np.ndarray, x: np.ndarray | None,
                           alpha: float, minimum: int, label: str) -> dict[str, Any]:
    """Legacy standardized correction fit, with numeric failures kept explicit."""
    y = np.asarray(y, dtype=float)
    base = np.asarray(base, dtype=float)
    if x is None:
        valid = np.isfinite(y) & np.isfinite(base)
        xv = np.empty((int(valid.sum()), 0), dtype=float)
    else:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        valid = np.isfinite(y) & np.isfinite(base) & np.isfinite(x).all(axis=1)
        xv = x[valid]
    n = int(valid.sum())
    result = {"status": "unestimable", "reason": "", "n_calibration": n,
              "mean_x": [], "sd_x": [], "theta_standardized": [],
              "intercept_centered": None, "intercept_original": None,
              "rank": None, "condition_standardized": None, "alpha": alpha,
              "estimand_component": label}
    if n < minimum:
        result["reason"] = "below_minimum_calibration_support"
        return result
    residual = y[valid] - base[valid]
    intercept_center = float(np.mean(residual))
    if x is None or xv.shape[1] == 0:
        result.update({"status": "fitted", "reason": "", "intercept_centered": intercept_center,
                       "intercept_original": intercept_center, "rank": 1,
                       "condition_standardized": 1.0})
        return result
    means = np.mean(xv, axis=0)
    centered = xv - means
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    thresholds = 1e-12 * np.maximum(1.0, np.max(np.abs(xv), axis=0))
    if np.any(~np.isfinite(scales)) or np.any(scales <= thresholds):
        result["reason"] = "centered_component_population_sd_at_or_below_numeric_threshold"
        result["mean_x"] = means.tolist()
        result["sd_x"] = scales.tolist()
        result["sd_threshold"] = thresholds.tolist()
        return result
    standardized = centered / scales
    design = np.column_stack((np.ones(n), standardized))
    try:
        singular = np.linalg.svd(design, compute_uv=False)
        rank_tolerance = max(design.shape) * np.finfo(float).eps * singular[0]
        rank = int(np.sum(singular > rank_tolerance))
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        result["reason"] = "nonfinite_calibration_solution"
        return result
    result.update({"mean_x": means.tolist(), "sd_x": scales.tolist(), "sd_threshold": thresholds.tolist(),
                   "rank": rank, "condition_standardized": condition,
                   "rank_tolerance": float(rank_tolerance)})
    required_rank = standardized.shape[1] + 1
    if rank < required_rank:
        result["reason"] = "rank_deficient_calibration_design"
        return result
    try:
        gram = standardized.T @ standardized / n + alpha * np.eye(standardized.shape[1])
        rhs = standardized.T @ (residual - intercept_center) / n
        theta = np.linalg.solve(gram, rhs)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        result["reason"] = "nonfinite_calibration_solution"
        return result
    if not np.isfinite(theta).all() or not np.isfinite(intercept_center):
        result["reason"] = "nonfinite_calibration_solution"
        return result
    raw_delta = theta / scales
    intercept_original = intercept_center - float(means @ raw_delta)
    result.update({"status": "fitted", "reason": "", "intercept_centered": intercept_center,
                   "intercept_original": intercept_original, "theta_standardized": theta.tolist(),
                   "raw_correction": raw_delta.tolist()})
    if label == "input_component_gain":
        result["delta_g"] = float(raw_delta[0])
        result["effective_gain_g"] = 1.0 + float(raw_delta[0])
    elif label == "phase_template_gain":
        result["delta_p"] = float(raw_delta[0])
        result["effective_gain_p"] = 1.0 + float(raw_delta[0])
    elif label == "drift_correction":
        result["delta_d"] = float(raw_delta[0])
    elif label == "full_input_shape_correction":
        result["delta_beta"] = raw_delta.tolist()
    return result


def _apply_correction(base: np.ndarray, x: np.ndarray | None, fit: dict[str, Any]) -> np.ndarray:
    if fit.get("status") != "fitted":
        return np.full(np.asarray(base).shape, np.nan, dtype=float)
    prediction = np.asarray(base, dtype=float) + float(fit["intercept_centered"])
    if x is not None and len(fit.get("theta_standardized", [])):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        means = np.asarray(fit["mean_x"], dtype=float)
        scales = np.asarray(fit["sd_x"], dtype=float)
        theta = np.asarray(fit["theta_standardized"], dtype=float)
        prediction = prediction + ((x - means) / scales) @ theta
    return prediction


def public_fit_status(fit: dict[str, Any]) -> tuple[str, str]:
    if fit.get("status") == "fitted":
        return "fitted", ""
    reason = str(fit.get("reason", "unestimable"))
    if reason in ("unsupported_source", "input_source_unavailable", "phase_source_unavailable",
                  "joint_source_unavailable", "unsupported_donors"):
        return "unsupported_source", reason
    if reason == "below_minimum_calibration_support":
        return "insufficient_calibration", reason
    if reason == "centered_component_population_sd_at_or_below_numeric_threshold":
        return "zero_variance", reason
    if reason == "rank_deficient_calibration_design":
        return "rank_failure", reason
    if reason in ("nonfinite_calibration_solution", "linear_algebra_failure",
                  "source_fit_failed", "nonfinite_source_parameters"):
        return "numerical_failure", reason
    return "unestimable", reason


def _legacy_target_fits(normalized: np.ndarray, known: np.ndarray, input_fit: dict | None,
                        phase_fit: dict | None, frames: np.ndarray, channel: int,
                        minimum: int) -> dict[str, dict[str, Any]]:
    y = normalized[frames, channel]
    common = known[frames]
    drift, u, phase = common[:, 0], common[:, 1:6], common[:, 11:17]
    fits = {arm: {"status": "unestimable", "reason": "unsupported_source", "n_calibration": 0}
            for arm in OLD_ARM_NAMES}
    if input_fit is None:
        return fits
    beta = input_fit["beta"]
    intercept = input_fit["intercept"]
    base = intercept + drift * beta[0]
    component = u @ beta[1:6]
    shared = base + component
    ntruth = int(np.isfinite(y).sum())
    fits["shared_input_only"] = {"status": "fitted", "reason": "", "n_calibration": ntruth,
                                 "intercept_centered": 0.0, "intercept_original": 0.0,
                                 "mean_x": [], "sd_x": [], "theta_standardized": [],
                                 "source_status": "fitted"}
    fits["offset_only"] = _fit_target_correction(y, shared, None, 0.001, minimum, "offset")
    fits["input_gain_primary"] = _fit_target_correction(y, shared, component, 0.001, minimum,
                                                         "input_component_gain")
    fits["drift_nuisance_control"] = _fit_target_correction(y, shared, drift, 0.001, minimum,
                                                             "drift_correction")
    if phase_fit is not None:
        pbase = phase_fit["intercept"] + drift * phase_fit["beta"][0]
        p = phase @ phase_fit["beta"][1:]
        fits["phase_template_control"] = _fit_target_correction(y, pbase + p, p, 0.001,
                                                                  minimum, "phase_template_gain")
    else:
        fits["phase_template_control"] = {"status": "unestimable", "reason": "phase_source_unavailable",
                                           "n_calibration": ntruth}
    shape_fit = _fit_target_correction(y, shared, u, 0.001, minimum, "full_input_shape_correction")
    if shape_fit.get("status") == "fitted":
        shape_fit["beta_target"] = (beta[1:6] + np.asarray(shape_fit["raw_correction"])).tolist()
    fits["five_coefficient_flexibility_reference"] = shape_fit
    return fits


def fit_e5_target_fits(normalized: np.ndarray, known: np.ndarray,
                       source_models: dict[str, dict[str, Any]], frames: np.ndarray,
                       channel: int, minimum: int) -> dict[str, dict[str, Any]]:
    y = normalized[frames, channel]
    common = known[frames]
    drift, u, phase = common[:, 0], common[:, 1:6], common[:, 11:17]
    fits: dict[str, dict[str, Any]] = {}
    input_model = source_models["input"]
    phase_model = source_models["phase"]
    ntruth = int(np.isfinite(y).sum())
    if input_model["status"] != "fitted":
        reason = input_model.get("reason") or "unsupported_source"
        for arm in ("offset_only", "input_gain_primary", "drift_nuisance_control",
                    "five_coefficient_flexibility_reference"):
            fits[arm] = {"status": "unestimable", "reason": reason, "n_calibration": 0}
    else:
        beta = input_model["beta"]
        base = input_model["intercept"] + drift * beta[0]
        component = u @ beta[1:6]
        shared = base + component
        fits["offset_only"] = _fit_target_correction(y, shared, None, 0.001, minimum, "offset")
        fits["input_gain_primary"] = _fit_target_correction(y, shared, component, 0.001, minimum,
                                                               "input_component_gain")
        fits["drift_nuisance_control"] = _fit_target_correction(y, shared, drift, 0.001, minimum,
                                                                 "drift_correction")
        shape = _fit_target_correction(y, shared, u, 0.001, minimum, "full_input_shape_correction")
        if shape.get("status") == "fitted":
            shape["beta_target"] = (beta[1:6] + np.asarray(shape["raw_correction"])).tolist()
        fits["five_coefficient_flexibility_reference"] = shape
    if phase_model["status"] != "fitted":
        reason = phase_model.get("reason") or "unsupported_source"
        fits["phase_template_control"] = {"status": "unestimable", "reason": reason,
                                           "n_calibration": 0}
    else:
        pbase = phase_model["intercept"] + drift * phase_model["beta"][0]
        p = phase @ phase_model["beta"][1:]
        fits["phase_template_control"] = _fit_target_correction(y, pbase + p, p, 0.001,
                                                                  minimum, "phase_template_gain")
    return fits


def compare_fit_object(audit: Audit, label: str, old: dict[str, Any], replay: dict[str, Any]) -> None:
    audit.check(label + ".status", old.get("status") == replay.get("status"),
                {"old": old.get("status"), "replay": replay.get("status")})
    audit.check(label + ".reason", old.get("reason", "") == replay.get("reason", ""),
                {"old": old.get("reason", ""), "replay": replay.get("reason", "")})
    audit.check(label + ".n_calibration", old.get("n_calibration") == replay.get("n_calibration"),
                {"old": old.get("n_calibration"), "replay": replay.get("n_calibration")})
    exact_fields = ("rank",)
    for field in exact_fields:
        if field in old or field in replay:
            audit.check(label + "." + field, old.get(field) == replay.get(field),
                        {"old": old.get(field), "replay": replay.get(field)})
    numeric_fields = ("alpha", "condition_standardized", "rank_tolerance", "intercept_centered",
                      "intercept_original", "mean_x", "sd_x", "sd_threshold", "theta_standardized",
                      "raw_correction", "delta_g", "effective_gain_g", "delta_p", "effective_gain_p",
                      "delta_d", "delta_beta", "beta_target")
    for field in numeric_fields:
        if field in old:
            if old[field] is None or replay.get(field) is None:
                audit.check(label + "." + field, old[field] is replay.get(field),
                            {"old": old[field], "replay": replay.get(field)})
            else:
                audit.compare(label + "." + field, old[field], replay[field],
                              TOL["parameter"]["atol"], TOL["parameter"]["rtol"])


def source_fit_from_arrays(arrays: dict[str, np.ndarray], channel: int, family: str) -> dict[str, Any] | None:
    beta_key = {"input": "src_input_beta", "phase": "src_phase_beta"}[family]
    intercept_key = {"input": "src_input_intercept", "phase": "src_phase_intercept"}[family]
    beta = np.asarray(arrays[beta_key][channel], dtype=float)
    intercept = float(arrays[intercept_key][channel])
    if not np.isfinite(beta).all() or not np.isfinite(intercept):
        return None
    return {"beta": beta, "intercept": intercept, "status": "fitted"}


def _source_predictions(known: np.ndarray, channel: int,
                        source_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray | None]:
    input_fit = source_fit_from_arrays(source_arrays, channel, "input")
    phase_fit = source_fit_from_arrays(source_arrays, channel, "phase")
    drift = known[:, 0]
    u = known[:, 1:6]
    phase = known[:, 11:17]
    shared = component = None
    if input_fit is not None:
        beta = input_fit["beta"]
        component = u @ beta[1:6]
        shared = input_fit["intercept"] + drift * beta[0] + component
    phase_base = phase_component = None
    if phase_fit is not None:
        beta = phase_fit["beta"]
        phase_component = phase @ beta[1:]
        phase_base = phase_fit["intercept"] + drift * beta[0] + phase_component
    return {"input_fit": input_fit, "phase_fit": phase_fit,
            "shared": shared, "component": component, "phase_base": phase_base,
            "phase_component": phase_component}


def _legacy_prediction_arrays(known_test: np.ndarray, source_arrays: dict[str, np.ndarray],
                              fits_by_channel: list[dict[str, dict[str, Any]]],
                              names: list[str]) -> np.ndarray:
    predictions = np.full((len(OLD_ARM_NAMES), known_test.shape[0], len(names)), np.nan, dtype=float)
    drift, u, phase = known_test[:, 0], known_test[:, 1:6], known_test[:, 11:17]
    for channel in range(len(names)):
        models = _source_predictions(known_test, channel, source_arrays)
        if models["shared"] is None:
            continue
        shared = models["shared"]
        predictions[0, :, channel] = shared
        for arm_index, arm in enumerate(FIT_ARMS, start=1):
            fit = fits_by_channel[channel][arm]
            if fit.get("status") != "fitted":
                continue
            if arm == "offset_only":
                pred = _apply_correction(shared, None, fit)
            elif arm == "input_gain_primary":
                pred = _apply_correction(shared, models["component"], fit)
            elif arm == "drift_nuisance_control":
                pred = _apply_correction(shared, drift, fit)
            elif arm == "phase_template_control":
                if models["phase_base"] is None:
                    continue
                pred = _apply_correction(models["phase_base"], models["phase_component"], fit)
            else:
                pred = _apply_correction(shared, u, fit)
            predictions[arm_index, :, channel] = pred
    return predictions


def finite_diff_regression() -> dict[str, Any]:
    finite = compare_numeric([1.0, 2.0], [1.0, 3.0], 0.0, 0.0)
    both_nan = compare_numeric([np.nan, np.nan], [np.nan, np.nan], 0.0, 0.0)
    mask_mismatch = compare_numeric([np.nan, 1.0], [0.0, 1.0], 0.0, 0.0)
    infinity = compare_numeric([1.0, 2.0], [1.0, np.inf], 0.0, 0.0)
    ok = (not finite["passed"] and finite["max_absolute_error"] == 1.0
          and both_nan["passed"] and both_nan["matching_nan_count"] == 2
          and not mask_mismatch["passed"] and mask_mismatch["nan_mask_mismatch_count"] == 1
          and not infinity["passed"] and infinity["unexpected_infinity_count"] == 1)
    return {"passed": ok, "finite_unequal": finite, "matching_nan_only": both_nan,
            "nan_mask_mismatch": mask_mismatch, "unexpected_infinity": infinity,
            "unsupported_nan_count_is_separate": True}


def old_calibration_and_prediction_preflight(evidence: Archive, inputs: Archive,
                                             dataset: dict, source_protocol: dict,
                                             current_protocol: dict, plan: dict,
                                             audit: Audit) -> dict[str, Any]:
    primary_ids = [str(record["sample_id"]) for record in plan["records"]]
    excluded_ids = {str(sample_id) for sample_id in
                    current_protocol["evidence_boundary"]["primary20"]["excluded_sample_ids"]}
    expected_ids = sorted([str(row["sample_id"]) for row in dataset["records"]
                           if str(row["sample_id"]) not in excluded_ids], key=int)
    audit.check("cohort.primary_ids", sorted(primary_ids, key=int) == expected_ids)
    rows_by_id = {str(row["sample_id"]): row for row in dataset["records"]}
    primary_rows = [rows_by_id[sid] for sid in sorted(primary_ids, key=int)]
    plan_by_id = {str(row["sample_id"]): row for row in plan["records"]}
    case_index = evidence.json("reports/case_index.json")
    case_by_id = {str(entry["case_key"].split("/")[-1].removeprefix("sample_")): entry
                  for entry in case_index if str(entry["case_key"]).startswith("primary20/")}
    cache_map = {}
    cache_rows: dict[str, dict[str, Any]] = {}
    for row in primary_rows:
        sid = str(row["sample_id"])
        member = f"source/training_cache/record_{sid}.npz"
        cache = inputs.npz(member, ("names", "calibration_mean", "calibration_scale", "mx_10", "my_10",
                                    "cov_10", "cross_10", "count_10"))
        cache_map[sid] = cache
        cache_rows[sid] = {"names": cache["names"].astype(str).tolist(), "cache": cache}
    summary = {"records_checked": 0, "channels_checked": 0,
               "legacy_calibration_fits_checked": 0,
               "legacy_prediction_arrays_checked": 0,
               "legacy_far_bridge_cells_replayed": 0,
               "source_fit_array_families_checked": 0,
               "record_summaries": []}
    for row in primary_rows:
        sid = str(row["sample_id"])
        generated_plan = e5_record_cells(row)
        validate_window_plan(row, generated_plan, plan_by_id[sid], audit)
        case = case_by_id.get(sid)
        audit.check(f"case_index.primary20.{sid}", case is not None)
        if case is None:
            continue
        meta = evidence.json(case["metadata_path"])
        expected_arrays = (
            "names", "calibration_mean", "calibration_scale", "cal_early_frames", "near_frames",
            "cal_recent_frames", "far_frames", "truth_cal_early", "truth_cal_recent", "truth_near",
            "truth_far", "known_cal_early", "known_cal_recent", "known_near", "known_far",
            "valid_truth_cal_early", "valid_truth_cal_recent", "valid_near", "valid_far",
            "valid_known_cal_early", "valid_known_cal_recent", "valid_known_near", "valid_known_far",
            "valid_cal_early", "valid_cal_recent", "src_input_beta", "src_input_scale",
            "src_input_intercept", "src_phase_beta", "src_phase_scale", "src_phase_intercept",
            "src_joint_beta", "src_joint_scale", "src_joint_intercept", "pred_early_near",
            "pred_early_far", "pred_recent_far",
        )
        old = evidence.npz(case["arrays_path"], expected_arrays)
        target_cache = cache_map[sid]
        snapshot = inputs.npz(f"source/dataset/record_{sid}.npz")
        audit.check(f"snapshot.{sid}.required_keys", "calcium" in snapshot and "names" in snapshot)
        names = snapshot["names"].astype(str).tolist()
        old_names = old["names"].astype(str).tolist()
        cache_names = target_cache["names"].astype(str).tolist()
        audit.check(f"names.{sid}.literal_order", names == cache_names == old_names)
        audit.check(f"names.{sid}.unique", len(names) == len(set(names)))
        calcium = np.asarray(snapshot["calcium"], dtype=float)
        audit.check(f"snapshot.{sid}.shape", calcium.shape == (int(row["frames"]), len(names)))
        audit.check(f"cache.{sid}.normalization_shapes",
                    target_cache["calibration_mean"].shape == (len(names),)
                    and target_cache["calibration_scale"].shape == (len(names),))
        audit.check(f"metadata.{sid}.manifest_binding",
                    str(meta.get("sample_id")) == sid and str(meta.get("animal")) == str(row["animal"])
                    and int(meta.get("anesthesia", -1)) == int(row["anesthesia"])
                    and int(meta.get("frames", -1)) == int(row["frames"])
                    and float(meta.get("fps", -1)) == float(row["fps"])
                    and float(meta.get("first_frame", -1)) == float(row["first_frame"])
                    and float(meta.get("half_period_frames", -1)) == float(row["half_period_frames"])
                    and int(meta.get("complete_cycles_N", -1)) == core.cycle_count(row))
        audit.check(f"metadata.{sid}.channels",
                    len(meta.get("channels", [])) == len(names)
                    and all(channel.get("channel_index") == index
                            and channel.get("literal_neuron") == names[index]
                            for index, channel in enumerate(meta.get("channels", []))))
        cache_mean = np.asarray(target_cache["calibration_mean"], dtype=float)
        cache_scale = np.asarray(target_cache["calibration_scale"], dtype=float)
        recomputed_mean, recomputed_scale, prefix_stop = prefix_normalization(calcium, row)
        audit.compare(f"prefix.mean.{sid}", cache_mean, recomputed_mean,
                      TOL["prefix"]["atol"], TOL["prefix"]["rtol"])
        audit.compare(f"prefix.scale.{sid}", cache_scale, recomputed_scale,
                      TOL["prefix"]["atol"], TOL["prefix"]["rtol"])
        audit.compare(f"saved_prefix.mean.{sid}", old["calibration_mean"], cache_mean,
                      TOL["prefix"]["atol"], TOL["prefix"]["rtol"])
        audit.compare(f"saved_prefix.scale.{sid}", old["calibration_scale"], cache_scale,
                      TOL["prefix"]["atol"], TOL["prefix"]["rtol"])
        normalized = normalize(calcium, cache_mean, cache_scale)
        known = core.known_series(row, source_protocol)
        audit.check(f"known.{sid}.shape", known.shape == (int(row["frames"]), 17))
        windows = legacy_windows(row)
        old_window_meta = meta.get("windows_frame_indices_halfopen", {})
        for key, bounds in windows.items():
            audit.check(f"legacy_window.{sid}.{key}.metadata",
                        old_window_meta.get(key) == list(bounds),
                        None if old_window_meta.get(key) == list(bounds)
                        else {"meta": old_window_meta.get(key), "recomputed": bounds})
        old_frame_keys = {"early_calibration": "cal_early_frames", "near_assessment": "near_frames",
                          "recent_calibration": "cal_recent_frames", "far_assessment": "far_frames"}
        for window_name, array_key in old_frame_keys.items():
            lo, hi = windows[window_name]
            frames = np.arange(lo, hi, dtype=np.int64)
            audit.check(f"frames.{sid}.{window_name}", np.array_equal(old[array_key], frames),
                        None if np.array_equal(old[array_key], frames)
                        else {"stored_shape": old[array_key].shape, "expected_shape": frames.shape})
        truth_names = {"early_calibration": ("truth_cal_early", "valid_truth_cal_early", "valid_cal_early", "known_cal_early", "valid_known_cal_early"),
                       "near_assessment": ("truth_near", "valid_near", "valid_near", "known_near", "valid_known_near"),
                       "recent_calibration": ("truth_cal_recent", "valid_truth_cal_recent", "valid_cal_recent", "known_cal_recent", "valid_known_cal_recent"),
                       "far_assessment": ("truth_far", "valid_far", "valid_far", "known_far", "valid_known_far")}
        for window_name, keys in truth_names.items():
            lo, hi = windows[window_name]
            frames = np.arange(lo, hi, dtype=np.int64)
            truth_key, valid_key, mask_key, known_key, known_valid_key = keys
            audit.compare(f"truth.{sid}.{window_name}", old[truth_key], normalized[frames],
                          TOL["truth"]["atol"], TOL["truth"]["rtol"])
            audit.check(f"truth_mask.{sid}.{window_name}",
                        np.array_equal(old[valid_key], np.isfinite(old[truth_key]))
                        and np.array_equal(old[mask_key], np.isfinite(old[truth_key])))
            audit.compare(f"known.{sid}.{window_name}", old[known_key], known[frames],
                          TOL["known"]["atol"], TOL["known"]["rtol"])
            audit.check(f"known_mask.{sid}.{window_name}",
                        np.array_equal(old[known_valid_key], np.isfinite(old[known_key]).all(axis=1)))
        source_arrays = {key: old[key] for key in (
            "src_input_beta", "src_input_scale", "src_input_intercept",
            "src_phase_beta", "src_phase_scale", "src_phase_intercept",
            "src_joint_beta", "src_joint_scale", "src_joint_intercept")}
        audit.check(f"source_arrays.{sid}.shapes",
                    source_arrays["src_input_beta"].shape == (len(names), 6)
                    and source_arrays["src_input_scale"].shape == (len(names), 6)
                    and source_arrays["src_input_intercept"].shape == (len(names),)
                    and source_arrays["src_phase_beta"].shape == (len(names), 7)
                    and source_arrays["src_phase_scale"].shape == (len(names), 7)
                    and source_arrays["src_phase_intercept"].shape == (len(names),)
                    and source_arrays["src_joint_beta"].shape == (len(names), 12)
                    and source_arrays["src_joint_scale"].shape == (len(names), 12)
                    and source_arrays["src_joint_intercept"].shape == (len(names),))
        src_report = reconstruct_source_models(inputs, dataset, primary_rows, row, names,
                                               cache_map, meta["channels"], source_arrays,
                                               audit, sid)
        old_fit_map = meta.get("target_fits_by_channel", {})
        minimum_cal = int(current_protocol["E5"]["support_and_status"]["target_minimum_valid_frames"]["calibration_per_record_channel"])
        calibration_windows = {
            "early": np.arange(*((core.cycle_boundary(row, 0), core.cycle_boundary(row, 2)))),
            "recent": np.arange(core.cycle_boundary(row, core.cycle_count(row) - 5),
                                 core.cycle_boundary(row, core.cycle_count(row) - 3)),
        }
        old_input_models = [source_fit_from_arrays(source_arrays, i, "input") for i in range(len(names))]
        old_phase_models = [source_fit_from_arrays(source_arrays, i, "phase") for i in range(len(names))]
        fit_comparisons = 0
        for cal_name, cal_frames in calibration_windows.items():
            saved_by_cal = old_fit_map.get(cal_name)
            audit.check(f"target_fit_map.{sid}.{cal_name}.present", isinstance(saved_by_cal, list)
                        and len(saved_by_cal) == len(names))
            for channel, neuron in enumerate(names):
                replay = _legacy_target_fits(normalized, known, old_input_models[channel],
                                             old_phase_models[channel], cal_frames, channel, minimum_cal)
                stored = saved_by_cal[channel] if isinstance(saved_by_cal, list) else None
                if stored is None:
                    audit.check(f"target_fit_map.{sid}.{cal_name}.{neuron}.channel", False, "fit entry missing")
                    continue
                for arm in OLD_ARM_NAMES:
                    compare_fit_object(audit, f"target_fit.{sid}.{cal_name}.{neuron}.{arm}",
                                       stored.get(arm, {}), replay[arm])
                    fit_comparisons += 1
        predictions_checked = 0
        for cal_name, test_name, prediction_key in (
            ("early", "near_assessment", "pred_early_near"),
            ("early", "far_assessment", "pred_early_far"),
            ("recent", "far_assessment", "pred_recent_far"),
        ):
            fit_lists = old_fit_map.get(cal_name)
            if not isinstance(fit_lists, list) or len(fit_lists) != len(names):
                continue
            frames = np.arange(*windows[test_name], dtype=np.int64)
            fit_blocks = [{arm: fit_lists[channel].get(arm, {}) for arm in OLD_ARM_NAMES}
                          for channel in range(len(names))]
            replay = _legacy_prediction_arrays(known[frames], source_arrays, fit_blocks, names)
            audit.compare(f"legacy_prediction.{sid}.{prediction_key}", old[prediction_key], replay,
                          TOL["prediction"]["atol"], TOL["prediction"]["rtol"])
            predictions_checked += 1
        legacy_fits = old_fit_map
        audit.check(f"old_fits.{sid}.calibration_count", fit_comparisons == 2 * len(names) * len(OLD_ARM_NAMES))
        audit.check(f"old_predictions.{sid}.array_count", predictions_checked == 3)
        summary["records_checked"] += 1
        summary["channels_checked"] += len(names)
        summary["legacy_calibration_fits_checked"] += fit_comparisons
        summary["legacy_prediction_arrays_checked"] += predictions_checked
        summary["legacy_far_bridge_cells_replayed"] += 2
        summary["source_fit_array_families_checked"] += 3
        summary["record_summaries"].append({
            "sample_id": sid, "animal": str(row["animal"]), "anesthesia": int(row["anesthesia"]),
            "N": core.cycle_count(row), "channels": len(names), "prefix_stop_frame": prefix_stop,
            "source_channel_statuses_checked": len(names),
            "legacy_target_fit_count": fit_comparisons,
            "legacy_prediction_arrays": predictions_checked,
            "old_far_bridge_cells": 2,
            "source_family_fit_counts": src_report["source_family_fit_counts"],
            "unsupported_source_family_cells": sum(
                int(meta["channels"][i]["source"][key] != "fitted")
                for i in range(len(names))
                for key in ("input_source_status", "phase_source_status", "joint_source_status")),
        })
    audit.check("cohort.records_checked", summary["records_checked"] == 20)
    audit.check("cohort.channels_positive", summary["channels_checked"] > 0)
    summary["finite_diff_regression"] = finite_diff_regression()
    audit.check("finite_diff_regression", summary["finite_diff_regression"]["passed"],
                summary["finite_diff_regression"])
    return summary


def v1_smoke_provenance() -> dict[str, Any]:
    if sha256_file(V1_FREEZE_PATH) != V1_FREEZE_SHA256:
        raise RuntimeError("immutable v1 official freeze digest changed")
    if sha256_file(V1_FAILED_RUN_STATE_PATH) != V1_FAILED_RUN_STATE_SHA256:
        raise RuntimeError("immutable v1 failed-smoke run-state digest changed")
    v1_freeze = json.loads(V1_FREEZE_PATH.read_text(encoding="utf-8"))
    state = json.loads(V1_FAILED_RUN_STATE_PATH.read_text(encoding="utf-8"))
    records_dir = V1_FAILED_RUN_ROOT / "records"
    run_root_entries = sorted(path.name for path in V1_FAILED_RUN_ROOT.iterdir())
    record_entries = sorted(path.name for path in records_dir.iterdir())
    if v1_freeze.get("state") != "FROZEN_BEFORE_ANY_NEW_E5_WINDOW_FIT_OR_SCORE":
        raise RuntimeError("immutable v1 freeze state is not the expected official freeze")
    if state.get("freeze_manifest_sha256") != V1_FREEZE_SHA256:
        raise RuntimeError("v1 failed smoke is not bound to the official v1 freeze")
    if (state.get("status") != "PARTIAL_FAILED" or state.get("kind") != "smoke"
            or state.get("expected_records") != 4 or state.get("completed_records") != []
            or state.get("failure_type") != "KeyError"
            or state.get("failure_message") != "('early', 'ell5')"):
        raise RuntimeError("immutable v1 failed-smoke state differs from the observed failure")
    if run_root_entries != ["records", "run_state.json"] or record_entries:
        raise RuntimeError("v1 failed-smoke artifact directory differs from the observed empty record output")
    return {
        "v1_freeze_sha256": V1_FREEZE_SHA256,
        "v1_driver_sha256": sha256_file(V1_DRIVER_PATH),
        "v1_pure_core_sha256": sha256_file(V1_PURE_CORE_PATH),
        "v1_failed_run_state_path": V1_FAILED_RUN_STATE_PATH.relative_to(
            PROJECT_EXPERIMENTS).as_posix(),
        "v1_failed_run_state_sha256": V1_FAILED_RUN_STATE_SHA256,
        "v1_run_state_status": state["status"],
        "v1_run_state_failure_type": state["failure_type"],
        "v1_run_state_failure_message": state["failure_message"],
        "v1_run_state_expected_records": state["expected_records"],
        "v1_run_state_completed_records": state["completed_records"],
        "v1_run_state_reported_exposure": state.get("outcome_exposure"),
        "v1_failed_run_root_entries": run_root_entries,
        "v1_records_directory_entries": record_entries,
        "v1_sample_9_new_fits_predictions_scores_computed_in_ram": True,
        "v1_per_record_artifacts_persisted": False,
        "v1_scientific_scores_persisted": False,
        "v1_scientific_scores_inspected": False,
        "revision_2_freeze_scope": "Precedes only revision_2 E5 runs; it does not precede all E5 computation and is not an outcome-blinding claim.",
    }


def run_preflight() -> dict[str, Any]:
    runtime = assert_threads()
    prior_v1_exposure = v1_smoke_provenance()
    audit = Audit()
    protocol, plan, design_validation, independent_validation, design_meta = verify_design_inputs(audit)
    evidence = inputs = None
    try:
        evidence, inputs, run_manifest, input_index, dataset = verify_inputs_and_evidence(audit)
        source_protocol = inputs.json("source/protocol.json")
        audit.check("input_source_protocol.hash",
                    sha256_bytes(inputs.raw("source/protocol.json")) == PIN["input_source_protocol"])
        audit.check("legacy_core.hash", sha256_bytes(inputs.raw("code/pure_core.py")) == PIN["legacy_core"])
        audit.check("dataset.source_protocol_pin",
                    source_protocol.get("dataset_manifest_sha256") == PIN["dataset_manifest"])
        audit.check("e5_tau_dictionary_matches_legacy",
                    protocol["E5"]["model"]["fixed_tau_seconds"]
                    == source_protocol["inputs"]["filter_time_constants_seconds"])
        prefit = old_calibration_and_prediction_preflight(evidence, inputs, dataset,
                                                           source_protocol, protocol, plan, audit)
    finally:
        if evidence is not None:
            evidence.close()
        if inputs is not None:
            inputs.close()
    status = ("passed_revision_2_pre_fit_no_new_scores"
              if not audit.failures else "failed_revision_2_pre_fit_no_new_scores")
    report = {
        "schema": "toyoshima_e5_revision_2_preflight_v1",
        "implementation_revision": "revision_2_alias_registry",
        "status": status,
        "scope": "Historical preflight revalidates only old source/calibration/prediction bridges. The v1 smoke already computed sample9 new fits, predictions, and scores in RAM before its alias KeyError; those outputs were not persisted or inspected. This preflight computes no revision_2 E5 fits or scores, and the exposed cohort is not blinded.",
        "outcome_exposure": {
            "processed_cohort_and_legacy_results": "All 20 processed records and legacy outcomes were already exposed; this is not an outcome-blinded cohort or an external preregistration.",
            "prior_v1_smoke_attempt": prior_v1_exposure,
            "before_revision_2_freeze": "No revision_2 target-calibration fit, new-window prediction, or score has been computed or inspected.",
            "after_revision_2_freeze_and_go": "The unchanged planned E5 target-calibration fits, new-window predictions, and scores are authorized.",
            "archived_source_coefficients": "Historical source replay is verification only; archived source β/intercepts are reused unchanged and never updated.",
        },
        "ancestry_hashes": {
            "v1_freeze_sha256": V1_FREEZE_SHA256,
            "v1_failed_run_state_sha256": V1_FAILED_RUN_STATE_SHA256,
            "independent_audit_plan_sha256": sha256_file(INDEPENDENT_AUDIT_PLAN_PATH),
        },
        "runtime": runtime,
        "input_hashes": {
            "e5_protocol_sha256": PIN["protocol"],
            "evidence_v2_sha256": PIN["evidence"],
            "inputs_v2_sha256": PIN["inputs"],
            "dataset_manifest_sha256": PIN["dataset_manifest"],
            "case_index_sha256": PIN["case_index"],
            "run_manifest_sha256": PIN["run_manifest"],
            "input_archive_index_sha256": PIN["input_index"],
            "legacy_code_sha256": PIN["gain_code"],
            "legacy_run_protocol_sha256": PIN["old_protocol"],
            "legacy_input_source_protocol_sha256": PIN["input_source_protocol"],
            "legacy_pure_core_sha256": PIN["legacy_core"],
        },
        "design_clarification": design_meta["stale_design_clarification"],
        "cohort_and_plan": {
            "records": prefit["records_checked"],
            "distinct_animals": 17,
            "AN0_records_animals": [12, 11],
            "AN1_records_animals": [8, 8],
            "N_min_max": [13, 23],
            "total_unique_cells": 220,
            "unique_calibration_blocks": 141,
            "unique_target_windows": 60,
            "all_old_rows_checked_against_primary20": True,
        },
        "old_replay": prefit,
        "numerical_comparison": {
            "contract": json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["numerical_comparison_contract"],
            "maxima": audit.maxima,
            "unsupported_matching_nan_counts": audit.unsupported_counts,
        },
        "source_rule": "Same anesthesia, all target-animal records excluded across strata, literal names only, >=140 source h10 examples per record/channel, >=3 donor animals; donor candidates/statuses and all three old source fit families were replay-checked against the frozen source cache. No new donor fits were used for E5.",
        "E6_E7_boundary": {
            "E6_collection_ready": False,
            "E6_missing_prerequisites": ["independent new causal records", "animal N", "representative same-assay causal-pipeline pilot", "validated timing/QC/interface", "applicable oversight"],
            "E7_in_scope": False,
            "simulated_or_claimed": False,
        },
        "resource_bounded_plan": json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["resource_bounded_plan"],
        "checks": {"total": audit.checks, "failed": len(audit.failures)},
        "failures": audit.failures,
        "no_host_fingerprint_persisted": True,
        "freeze_required_before_new_windows": "Required before revision_2 runs only; v1 sample9 computation is recorded and not blinded.",
    }
    return report


def runtime_hashes() -> dict[str, str]:
    paths = {
        "e5_protocol": PROTOCOL_PATH,
        "window_plan": PLAN_PATH,
        "design_validation": DESIGN_VALIDATION_PATH,
        "independent_design_validation": INDEPENDENT_VALIDATION_PATH,
        "metadata_feasibility": METADATA_FEASIBILITY_PATH,
        "dataset_manifest": DATASET_MANIFEST_PATH,
        "evidence_archive": EVIDENCE_PATH,
        "input_archive": INPUTS_PATH,
        "run_manifest": RUN_MANIFEST_PATH,
        "legacy_run_protocol": OLD_PROTOCOL_PATH,
        "input_archive_index": INPUT_INDEX_PATH,
        "case_index": CASE_INDEX_PATH,
        "source_plan": SOURCE_PLAN_PATH,
        "execution_contract": CONTRACT_PATH,
        "driver": DRIVER_PATH,
        "pure_core": PURE_CORE_PATH,
        "independent_audit_plan": INDEPENDENT_AUDIT_PLAN_PATH,
        "v1_freeze": V1_FREEZE_PATH,
        "v1_driver": V1_DRIVER_PATH,
        "v1_pure_core": V1_PURE_CORE_PATH,
        "v1_failed_smoke_run_state": V1_FAILED_RUN_STATE_PATH,
    }
    return {name: sha256_file(path) for name, path in paths.items()}


def latest_passing_preflight() -> tuple[Path, dict[str, Any]]:
    candidates = sorted(ROOT.glob("preflight_*.json"))
    if not candidates:
        raise FileNotFoundError("a passing revision_2 preflight report is required before freeze")
    for path in reversed(candidates):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") == "passed_revision_2_pre_fit_no_new_scores":
            return path, report
    raise RuntimeError("no passing revision_2 preflight report exists")


def create_freeze() -> dict[str, Any]:
    assert_threads()
    if FREEZE_PATH.exists():
        raise FileExistsError("revision_2 freeze manifest is immutable; do not overwrite it")
    for name in ("runs", "results_summary.json"):
        if (ROOT / name).exists():
            raise RuntimeError("revision_2 run output exists before its freeze")
    prior_v1_exposure = v1_smoke_provenance()
    preflight_path, preflight = latest_passing_preflight()
    if preflight.get("checks", {}).get("failed") != 0:
        raise RuntimeError("revision_2 preflight is not clean")
    if (preflight.get("implementation_revision") != "revision_2_alias_registry"
            or preflight.get("outcome_exposure", {}).get("prior_v1_smoke_attempt")
            != prior_v1_exposure):
        raise RuntimeError("revision_2 preflight does not bind the v1 exposure boundary")
    result = {
        "schema": "toyoshima_e5_implementation_revision_freeze_v1",
        "implementation_revision": "revision_2_alias_registry",
        "state": "FROZEN_BEFORE_REVISION_2_E5_RUN",
        "frozen_before_revision_2_run": True,
        "no_revision_2_new_fits_or_scores_computed_or_inspected_before_freeze": True,
        "parent_go_received_before_revision_2_freeze": True,
        "protocol_claim_type": "associational same-time predictive-utility diagnostic; not causal or mechanistic",
        "sha256": runtime_hashes(),
        "ancestry": {
            "v1_freeze_path": V1_FREEZE_PATH.relative_to(PROJECT_EXPERIMENTS).as_posix(),
            "v1_freeze_sha256": V1_FREEZE_SHA256,
            "v1_driver_path": V1_DRIVER_PATH.relative_to(PROJECT_EXPERIMENTS).as_posix(),
            "v1_driver_sha256": sha256_file(V1_DRIVER_PATH),
            "v1_pure_core_path": V1_PURE_CORE_PATH.relative_to(PROJECT_EXPERIMENTS).as_posix(),
            "v1_pure_core_sha256": sha256_file(V1_PURE_CORE_PATH),
            "v1_failed_smoke_attempt": prior_v1_exposure,
        },
        "independent_audit_plan_path": INDEPENDENT_AUDIT_PLAN_PATH.relative_to(
            PROJECT_EXPERIMENTS).as_posix(),
        "independent_audit_plan_sha256": sha256_file(INDEPENDENT_AUDIT_PLAN_PATH),
        "preflight_report_path": preflight_path.relative_to(ROOT).as_posix(),
        "preflight_report_sha256": sha256_file(preflight_path),
        "runtime_descriptor": assert_threads(),
        "runtime_descriptor_sha256": sha256_bytes(canonical_json(assert_threads())),
        "status_rule_sha256": sha256_file(CONTRACT_PATH),
        "numerical_contract_sha256": sha256_bytes(canonical_json(
            json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))[
                "numerical_comparison_contract"])),
        "pre_revision_2_outcome_exposure": {
            "processed_cohort_and_legacy_results": "All 20 processed records and legacy outcomes were already exposed; this is not an outcome-blinded cohort or an external preregistration.",
            "v1_smoke_attempt": prior_v1_exposure,
            "revision_2_new_results_before_freeze": "No revision_2 target-calibration fit, new-window prediction, or score was computed or inspected before this revision freeze.",
            "revision_2_after_freeze_and_go": "The unchanged planned E5 target-calibration fits, new-window predictions, and scores are authorized.",
            "archived_source_coefficients": "Archived source β/intercepts are reused unchanged; no source/donor coefficients are refit or updated.",
            "scope": "This freeze precedes revision_2 runs only; it does not precede all E5 computation and makes no blinding claim.",
        },
        "scientific_contract_unchanged": True,
        "no_host_fingerprint": True,
    }
    write_json(FREEZE_PATH, result)
    return result


def verify_freeze() -> dict[str, Any]:
    assert_threads()
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    if freeze.get("state") != "FROZEN_BEFORE_REVISION_2_E5_RUN":
        raise RuntimeError("revision_2 freeze state is not valid")
    if freeze.get("implementation_revision") != "revision_2_alias_registry":
        raise RuntimeError("revision_2 freeze does not identify its implementation")
    if freeze.get("frozen_before_revision_2_run") is not True:
        raise RuntimeError("revision_2 freeze does not attest to its run boundary")
    if freeze.get("no_revision_2_new_fits_or_scores_computed_or_inspected_before_freeze") is not True:
        raise RuntimeError("revision_2 pre-freeze outcome boundary is not valid")
    if freeze.get("parent_go_received_before_revision_2_freeze") is not True:
        raise RuntimeError("revision_2 parent GO provenance is missing")
    prior_v1_exposure = v1_smoke_provenance()
    ancestry = freeze.get("ancestry", {})
    expected_ancestry = {
        "v1_freeze_path": V1_FREEZE_PATH.relative_to(PROJECT_EXPERIMENTS).as_posix(),
        "v1_freeze_sha256": V1_FREEZE_SHA256,
        "v1_driver_path": V1_DRIVER_PATH.relative_to(PROJECT_EXPERIMENTS).as_posix(),
        "v1_driver_sha256": sha256_file(V1_DRIVER_PATH),
        "v1_pure_core_path": V1_PURE_CORE_PATH.relative_to(PROJECT_EXPERIMENTS).as_posix(),
        "v1_pure_core_sha256": sha256_file(V1_PURE_CORE_PATH),
        "v1_failed_smoke_attempt": prior_v1_exposure,
    }
    if canonical_json(ancestry) != canonical_json(expected_ancestry):
        raise RuntimeError("revision_2 freeze v1 ancestry/exposure differs from immutable evidence")
    if canonical_json(freeze.get("pre_revision_2_outcome_exposure", {}).get(
            "v1_smoke_attempt")) != canonical_json(prior_v1_exposure):
        raise RuntimeError("revision_2 freeze exposure disclosure differs from v1 evidence")
    if freeze.get("scientific_contract_unchanged") is not True:
        raise RuntimeError("revision_2 freeze does not attest to unchanged scientific rules")
    current = runtime_hashes()
    if freeze.get("sha256") != current:
        raise RuntimeError("one or more revision_2 design/source/code/ancestry hashes changed")
    if (sha256_file(INDEPENDENT_AUDIT_PLAN_PATH)
            != freeze.get("independent_audit_plan_sha256")):
        raise RuntimeError("independent audit plan changed after revision_2 freeze")
    preflight_path = ROOT / freeze["preflight_report_path"]
    if sha256_file(preflight_path) != freeze.get("preflight_report_sha256"):
        raise RuntimeError("revision_2 frozen preflight report changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if (preflight.get("status") != "passed_revision_2_pre_fit_no_new_scores"
            or preflight.get("outcome_exposure", {}).get("prior_v1_smoke_attempt")
            != prior_v1_exposure):
        raise RuntimeError("revision_2 frozen preflight does not verify its v1 exposure")
    runtime = assert_threads()
    if canonical_json(runtime) != canonical_json(freeze.get("runtime_descriptor")):
        raise RuntimeError("revision_2 runtime descriptor differs from freeze")
    return freeze




def source_record_arrays(old: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: old[key] for key in (
        "src_input_beta", "src_input_scale", "src_input_intercept",
        "src_phase_beta", "src_phase_scale", "src_phase_intercept",
        "src_joint_beta", "src_joint_scale", "src_joint_intercept")}


def calibration_key(cycles: tuple[int, int]) -> str:
    return f"{int(cycles[0])}:{int(cycles[1])}"


def fit_map_from_legacy(meta: dict[str, Any], cycles: tuple[int, int], row: dict) -> list[dict[str, Any]] | None:
    if cycles == (0, 2):
        cal_name = "early"
    elif cycles == (core.cycle_count(row) - 5, core.cycle_count(row) - 3):
        cal_name = "recent"
    else:
        return None
    fits = meta.get("target_fits_by_channel", {}).get(cal_name)
    return fits if isinstance(fits, list) else None


def score_one_channel(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray,
                      fit: dict[str, Any], minimum: int) -> dict[str, Any]:
    n = int(valid.sum())
    fit_status, fit_reason = public_fit_status(fit)
    if fit_status != "fitted":
        return {"status": fit_status, "reason": fit_reason, "valid_frames": n,
                "mse": None, "mae": None}
    if not np.isfinite(prediction[valid]).all():
        return {"status": "numerical_failure", "reason": "nonfinite_fitted_prediction_on_valid_truth_frames",
                "valid_frames": n, "mse": None, "mae": None}
    if n < minimum:
        return {"status": "insufficient_assessment", "reason": "valid_target_frames_below_minimum",
                "valid_frames": n, "mse": None, "mae": None}
    metrics = core.losses(truth[valid], prediction[valid])
    return {"status": "scored", "reason": "", "valid_frames": n,
            "mse": metrics["mse"], "mae": metrics["mae"]}


def group_members(names: list[str]) -> dict[str, tuple[set[str], int]]:
    return {
        "all_named": (set(names), len(names)),
        "prespecified_sensory": (set(SENSORY), 4),
        "ASEL_only": ({"ASEL"}, 1),
        "ASER_only": ({"ASER"}, 1),
    }


def summarize_group_scores(names: list[str], scores: dict[str, dict[str, Any]],
                           arms: tuple[str, ...]) -> dict[str, Any]:
    output = {}
    pairs = {"gain_vs_offset": ("input_gain_primary", "offset_only"),
             "gain_vs_drift": ("input_gain_primary", "drift_nuisance_control"),
             "gain_vs_phase": ("input_gain_primary", "phase_template_control"),
             "gain_vs_five": ("input_gain_primary", "five_coefficient_flexibility_reference")}
    for group, (members, expected) in group_members(names).items():
        present = [name for name in names if name in members]
        entry = {"expected_channels": expected, "observed_channels": len(present),
                 "observed_channel_names": present, "arms": {}, "paired": {}}
        for arm in arms:
            supported = [name for name in present if scores.get(name, {}).get(arm, {}).get("status") == "scored"]
            entry["arms"][arm] = {
                "status": "scored" if supported else ("absent_label" if not present else "insufficient_support"),
                "reason": "" if supported else ("no_group_channel_present" if not present else "no_scored_channel"),
                "matched_channels": len(supported), "coverage_fraction_of_expected": len(supported) / expected if expected else None,
                "mse": float(np.mean([scores[name][arm]["mse"] for name in supported])) if supported else None,
                "mae": float(np.mean([scores[name][arm]["mae"] for name in supported])) if supported else None,
                "channel_names": supported,
            }
        for pair, (left, right) in pairs.items():
            if left not in arms or right not in arms:
                continue
            matched = [name for name in present
                       if scores.get(name, {}).get(left, {}).get("status") == "scored"
                       and scores.get(name, {}).get(right, {}).get("status") == "scored"]
            entry["paired"][pair] = {
                "status": "scored" if matched else ("absent_label" if not present else "insufficient_support"),
                "reason": "" if matched else ("no_group_channel_present" if not present else "no_joint_arm_support"),
                "matched_channels": len(matched), "coverage_fraction_of_expected": len(matched) / expected if expected else None,
                "channel_names": matched,
                "arm_losses": ({left: {"mse": float(np.mean([scores[name][left]["mse"] for name in matched])),
                                        "mae": float(np.mean([scores[name][left]["mae"] for name in matched]))},
                                 right: {"mse": float(np.mean([scores[name][right]["mse"] for name in matched])),
                                         "mae": float(np.mean([scores[name][right]["mae"] for name in matched]))}}
                                if matched else {left: {"mse": None, "mae": None}, right: {"mse": None, "mae": None}}),
            }
        output[group] = entry
    return output


def support_losses_for_group(names: list[str], group: str, cells: dict[str, dict[str, Any]],
                             cell_ids: list[str], arms_by_cell: list[tuple[str, ...]],
                             arrays_by_cell: dict[str, dict[str, np.ndarray]],
                             expected: int) -> dict[str, Any]:
    members, _ = group_members(names)[group]
    present = [name for name in names if name in members]
    name_index = {name: i for i, name in enumerate(names)}
    matched: list[str] = []
    per_channel: dict[str, Any] = {}
    failure_causes = []
    for name in present:
        channel = name_index[name]
        cell_losses = []
        common_ok = True
        frame_count = None
        for cell_id, arms in zip(cell_ids, arms_by_cell):
            cell_report = cells[cell_id]
            numerical_failure_arms = [
                arm for arm in arms
                if cell_report["per_channel"][name]["scores"].get(arm, {}).get("status") == "numerical_failure"
            ]
            if numerical_failure_arms:
                failure_causes.extend({
                    "channel": name, "cell_id": cell_id, "arm": arm,
                    "status": "numerical_failure",
                    "reason": cell_report["per_channel"][name]["scores"][arm].get("reason", "numerical_failure"),
                } for arm in numerical_failure_arms)
                common_ok = False
                break
            arr = arrays_by_cell[cell_id]
            valid = arr["valid_truth"][:, channel]
            count = int(valid.sum())
            frame_count = count if frame_count is None else min(frame_count, count)
            if count < 100:
                common_ok = False
                break
            for arm in arms:
                fit_status = cell_report["per_channel"][name]["fit_statuses"].get(arm, {})
                if fit_status.get("status") != "fitted":
                    common_ok = False
                    break
                arm_index = FIT_ARMS.index(arm)
                pred = arr["predictions"][arm_index, :, channel]
                if not np.isfinite(pred[valid]).all():
                    common_ok = False
                    break
                truth = arr["truth"][:, channel]
                cell_losses.append((arm, float(np.mean((pred[valid] - truth[valid]) ** 2)),
                                    float(np.mean(np.abs(pred[valid] - truth[valid])))))
            if not common_ok:
                break
        if common_ok:
            grouped: dict[str, list[tuple[float, float]]] = {}
            for arm, mse, mae in cell_losses:
                grouped.setdefault(arm, []).append((mse, mae))
            per_channel[name] = {arm: {"mse": float(np.mean([v[0] for v in values])),
                                       "mae": float(np.mean([v[1] for v in values]))}
                                 for arm, values in grouped.items()}
            per_channel[name]["valid_frames"] = frame_count
            matched.append(name)
    losses = {}
    if matched:
        for arms in arms_by_cell:
            for arm in arms:
                losses[arm] = {"mse": float(np.mean([per_channel[name][arm]["mse"] for name in matched])),
                               "mae": float(np.mean([per_channel[name][arm]["mae"] for name in matched]))}
    else:
        for arms in arms_by_cell:
            for arm in arms:
                losses[arm] = {"mse": None, "mae": None}
    return {"status": "scored" if matched else ("absent_label" if not present else "insufficient_support"),
            "reason": "" if matched else ("no_group_channel_present" if not present else "no_joint_common_support"),
            "expected_channels": expected, "observed_channels": len(present),
            "matched_channels": len(matched), "coverage_fraction_of_expected": len(matched) / expected if expected else None,
            "channel_names": matched, "per_channel_losses": per_channel, "arm_losses": losses,
            "failure_causes": failure_causes}


def ratio_result(numerator: float | None, denominator: float | None, operation: str,
                 support: dict[str, Any] | None = None) -> dict[str, Any]:
    if support is not None and support.get("status") != "scored":
        numerical_causes = [cause for cause in support.get("failure_causes", [])
                            if cause.get("status") == "numerical_failure"]
        if numerical_causes:
            return {"status": "numerical_failure",
                    "reason": "nonfinite_fitted_prediction_on_valid_truth_frames",
                    "support_status": support.get("status"), "causes": numerical_causes, "value": None}
        reason = support.get("reason") or "loss_support_undefined"
        return {"status": "undefined_support", "reason": reason,
                "support_status": support.get("status"),
                "causes": [{"status": "undefined_support", "reason": reason,
                            "support_status": support.get("status")}],
                "value": None}
    if numerator is None or denominator is None:
        reason = "loss_support_undefined"
        if support is not None:
            reason = support.get("reason") or reason
        return {"status": "undefined_support", "reason": reason,
                "support_status": support.get("status") if support is not None else None,
                "causes": [{"status": "undefined_support", "reason": reason,
                            "support_status": support.get("status") if support is not None else None}],
                "value": None}
    if not math.isfinite(float(numerator)) or not math.isfinite(float(denominator)):
        return {"status": "numerical_failure", "reason": "nonfinite_loss_input",
                "causes": [{"status": "numerical_failure", "reason": "nonfinite_loss_input"}],
                "value": None}
    if denominator == 0:
        return {"status": "undefined_zero_loss_denominator", "reason": "zero_loss_denominator",
                "causes": [{"status": "undefined_zero_loss_denominator",
                            "reason": "zero_loss_denominator"}],
                "value": None}
    if operation == "freshness":
        value = (denominator - numerator) / denominator
    else:
        value = 1.0 - numerator / denominator
    if not math.isfinite(value):
        return {"status": "numerical_failure", "reason": "nonfinite_contrast",
                "causes": [{"status": "numerical_failure", "reason": "nonfinite_contrast"}],
                "value": None}
    return {"status": "defined", "reason": "", "value": float(value)}


def difference_metric(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if left["status"] == right["status"] == "defined":
        return {"status": "defined", "reason": "", "value": float(left["value"] - right["value"])}
    causes = []
    for component in (left, right):
        if component.get("status") == "defined":
            continue
        causes.extend(component.get("causes") or [{
            "status": component.get("status", "undefined_support"),
            "reason": component.get("reason", "loss_support_undefined"),
        }])
    if any(cause.get("status") == "numerical_failure" for cause in causes):
        status = "numerical_failure"
    elif any(cause.get("status") == "undefined_support" for cause in causes):
        status = "undefined_support"
    else:
        status = "undefined_zero_loss_denominator"
    return {"status": status, "reason": "one_or_more_components_undefined",
            "causes": causes, "value": None}


def compute_record_contrasts(names: list[str], cells_by_key: dict[tuple[str, str], str],
                             cell_reports: dict[str, dict[str, Any]],
                             cell_arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    result = {}
    group_specs = group_members(names)

    def age_losses(support: dict[str, Any],
                   specs: list[tuple[int, str, tuple[str, ...]]]) -> dict[int, dict[str, dict[str, float]]]:
        losses: dict[int, dict[str, dict[str, float]]] = {}
        if support["status"] != "scored":
            return losses
        for ell, cell_id, arms in specs:
            by_arm = {}
            for arm in arms:
                channel_mse, channel_mae = [], []
                for name in support["channel_names"]:
                    channel = names.index(name)
                    arr = cell_arrays[cell_id]
                    valid = arr["valid_truth"][:, channel]
                    prediction = arr["predictions"][FIT_ARMS.index(arm), :, channel][valid]
                    truth = arr["truth"][:, channel][valid]
                    residual = prediction - truth
                    channel_mse.append(float(np.mean(residual * residual)))
                    channel_mae.append(float(np.mean(np.abs(residual))))
                by_arm[arm] = {"mse": float(np.mean(channel_mse)),
                               "mae": float(np.mean(channel_mae))}
            losses[ell] = by_arm
        return losses


    for group, (_, expected) in group_specs.items():
        result[group] = {}
        for ell in (1, 3, 5):
            cell_losses = {}
            for anchor in ("early", "mid", "late"):
                cell_id = cells_by_key.get((anchor, f"ell{ell}"))
                if cell_id is None:
                    continue
                cell_losses[anchor] = summarize_group_scores(
                    names, cell_reports[cell_id]["channel_scores"], FIT_ARMS)[group]
            result[group][f"ell{ell}"] = cell_losses
        for anchor in ("early", "mid", "late"):
            cell_id = cells_by_key[(anchor, "onset_bridge")]
            result[group].setdefault("onset_bridge", {})[anchor] = summarize_group_scores(
                names, cell_reports[cell_id]["channel_scores"], FIT_ARMS)[group]

        contrasts: dict[str, Any] = {}
        late1 = cells_by_key[("late", "ell1")]
        late5 = cells_by_key[("late", "ell5")]

        # R: gain ell1 versus ell5 on one common channel/frame support.
        r_support = support_losses_for_group(names, group, cell_reports, [late1, late5],
                                             [("input_gain_primary",), ("input_gain_primary",)],
                                             cell_arrays, expected)
        r_age = age_losses(r_support, [(1, late1, ("input_gain_primary",)),
                                       (5, late5, ("input_gain_primary",))])
        r_l1 = r_age.get(1, {}).get("input_gain_primary", {}).get("mse")
        r_l5 = r_age.get(5, {}).get("input_gain_primary", {}).get("mse")
        r_support["age_arm_losses"] = r_age
        contrasts["R_late_5vs1"] = {
            **r_support,
            "arm_losses": {"gain_ell1": r_age.get(1, {}).get("input_gain_primary", {}),
                           "gain_ell5": r_age.get(5, {}).get("input_gain_primary", {})},
            "contrast": ratio_result(r_l1, r_l5, "freshness", r_support),
        }

        # U/P age curves use one all-three-age mask for every relevant model arm.
        late3 = cells_by_key[("late", "ell3")]
        late_cells = [late1, late3, late5]
        u_arms = ("input_gain_primary", "offset_only")
        u_curve_support = support_losses_for_group(
            names, group, cell_reports, late_cells, [u_arms, u_arms, u_arms],
            cell_arrays, expected)
        u_curve_age = age_losses(
            u_curve_support, [(ell, cell_id, u_arms)
                              for ell, cell_id in zip((1, 3, 5), late_cells)])
        u_curve_support["age_arm_losses"] = u_curve_age
        p_arms = ("phase_template_control", "offset_only")
        p_curve_support = support_losses_for_group(
            names, group, cell_reports, late_cells, [p_arms, p_arms, p_arms],
            cell_arrays, expected)
        p_curve_age = age_losses(
            p_curve_support, [(ell, cell_id, p_arms)
                              for ell, cell_id in zip((1, 3, 5), late_cells)])
        p_curve_support["age_arm_losses"] = p_curve_age
        utility, phase_utility = {}, {}
        for ell in (1, 3, 5):
            ul = u_curve_age.get(ell, {})
            pl = p_curve_age.get(ell, {})
            ug = ul.get("input_gain_primary", {}).get("mse")
            uo = ul.get("offset_only", {}).get("mse")
            pp = pl.get("phase_template_control", {}).get("mse")
            po = pl.get("offset_only", {}).get("mse")
            utility[ell] = {"support": u_curve_support, "gain_loss": ug, "offset_loss": uo,
                            "contrast": ratio_result(ug, uo, "utility", u_curve_support)}
            phase_utility[ell] = {"support": p_curve_support, "phase_loss": pp, "offset_loss": po,
                                  "contrast": ratio_result(pp, po, "utility", p_curve_support)}
        contrasts["U_late_by_ell"] = utility
        contrasts["P_late_by_ell"] = phase_utility

        # The age-change U and P contrasts use separate joint four-arm supports.
        u_joint = support_losses_for_group(
            names, group, cell_reports, [late1, late5],
            [("input_gain_primary", "offset_only"),
             ("input_gain_primary", "offset_only")], cell_arrays, expected)
        u_age = age_losses(u_joint, [(1, late1, ("input_gain_primary", "offset_only")),
                                     (5, late5, ("input_gain_primary", "offset_only"))])
        u1 = ratio_result(u_age.get(1, {}).get("input_gain_primary", {}).get("mse"),
                          u_age.get(1, {}).get("offset_only", {}).get("mse"), "utility", u_joint)
        u5 = ratio_result(u_age.get(5, {}).get("input_gain_primary", {}).get("mse"),
                          u_age.get(5, {}).get("offset_only", {}).get("mse"), "utility", u_joint)
        u_losses = {
            "gain_ell1": u_age.get(1, {}).get("input_gain_primary", {}),
            "offset_ell1": u_age.get(1, {}).get("offset_only", {}),
            "gain_ell5": u_age.get(5, {}).get("input_gain_primary", {}),
            "offset_ell5": u_age.get(5, {}).get("offset_only", {}),
        }
        u_joint["age_arm_losses"] = u_age
        contrasts["U1_minus_U5"] = {
            "support": u_joint, "arm_losses": u_losses, "U_ell1": u1, "U_ell5": u5,
            "contrast": difference_metric(u1, u5),
        }

        p_joint = support_losses_for_group(
            names, group, cell_reports, [late1, late5],
            [("phase_template_control", "offset_only"),
             ("phase_template_control", "offset_only")], cell_arrays, expected)
        p_age = age_losses(p_joint, [(1, late1, ("phase_template_control", "offset_only")),
                                     (5, late5, ("phase_template_control", "offset_only"))])
        p1 = ratio_result(p_age.get(1, {}).get("phase_template_control", {}).get("mse"),
                          p_age.get(1, {}).get("offset_only", {}).get("mse"), "utility", p_joint)
        p5 = ratio_result(p_age.get(5, {}).get("phase_template_control", {}).get("mse"),
                          p_age.get(5, {}).get("offset_only", {}).get("mse"), "utility", p_joint)
        p_losses = {
            "phase_ell1": p_age.get(1, {}).get("phase_template_control", {}),
            "offset_ell1": p_age.get(1, {}).get("offset_only", {}),
            "phase_ell5": p_age.get(5, {}).get("phase_template_control", {}),
            "offset_ell5": p_age.get(5, {}).get("offset_only", {}),
        }
        p_joint["age_arm_losses"] = p_age
        contrasts["P1_minus_P5"] = {
            "support": p_joint, "arm_losses": p_losses, "P_ell1": p1, "P_ell5": p5,
            "contrast": difference_metric(p1, p5),
        }

        # D is formed from six-arm losses on one joint support across both ages.
        d_arms = ("input_gain_primary", "offset_only", "phase_template_control")
        d_support = support_losses_for_group(
            names, group, cell_reports, [late1, late5], [d_arms, d_arms],
            cell_arrays, expected)
        d_age = age_losses(d_support, [(1, late1, d_arms), (5, late5, d_arms)])
        du1 = ratio_result(d_age.get(1, {}).get("input_gain_primary", {}).get("mse"),
                           d_age.get(1, {}).get("offset_only", {}).get("mse"), "utility", d_support)
        du5 = ratio_result(d_age.get(5, {}).get("input_gain_primary", {}).get("mse"),
                           d_age.get(5, {}).get("offset_only", {}).get("mse"), "utility", d_support)
        dp1 = ratio_result(d_age.get(1, {}).get("phase_template_control", {}).get("mse"),
                           d_age.get(1, {}).get("offset_only", {}).get("mse"), "utility", d_support)
        dp5 = ratio_result(d_age.get(5, {}).get("phase_template_control", {}).get("mse"),
                           d_age.get(5, {}).get("offset_only", {}).get("mse"), "utility", d_support)
        d_metric = difference_metric(difference_metric(du1, du5), difference_metric(dp1, dp5))
        d_losses = {
            "gain_ell1": d_age.get(1, {}).get("input_gain_primary", {}),
            "offset_ell1": d_age.get(1, {}).get("offset_only", {}),
            "phase_ell1": d_age.get(1, {}).get("phase_template_control", {}),
            "gain_ell5": d_age.get(5, {}).get("input_gain_primary", {}),
            "offset_ell5": d_age.get(5, {}).get("offset_only", {}),
            "phase_ell5": d_age.get(5, {}).get("phase_template_control", {}),
        }
        d_support["age_arm_losses"] = d_age
        d_support["U_ell1"], d_support["U_ell5"] = du1, du5
        d_support["P_ell1"], d_support["P_ell5"] = dp1, dp5
        contrasts["D_late"] = {"support": d_support, "arm_losses": d_losses,
                               "contrast": d_metric}
        result[group]["contrasts"] = contrasts

        curves = {}
        for anchor in ("early", "mid", "late"):
            ids = [cells_by_key[(anchor, f"ell{ell}")] for ell in (1, 3, 5)]
            curves[anchor] = {}
            for arm in FIT_ARMS:
                curve_support = support_losses_for_group(
                    names, group, cell_reports, ids, [(arm,), (arm,), (arm,)],
                    cell_arrays, expected)
                curve_age = age_losses(curve_support, [
                    (ell, cell_id, (arm,)) for ell, cell_id in zip((1, 3, 5), ids)])
                curves[anchor][arm] = {
                    "support": curve_support,
                    "losses_by_ell": {str(ell): curve_age.get(ell, {}).get(arm, {}).get("mse")
                                      for ell in (1, 3, 5)},
                }
        result[group]["three_age_curves"] = curves
    return result


def build_record_summary(row: dict, names: list[str], target_summaries: dict[str, Any],
                         cell_reports: dict[str, Any], cell_arrays: dict[str, dict[str, np.ndarray]],
                         cells: list[dict[str, Any]], targets: list[dict[str, Any]]) -> dict[str, Any]:
    cell_key = {(cell["anchor"], cell["calibration_name"]): cell["cell_id"] for cell in cells}
    cells_by_id = {cell["cell_id"]: cell for cell in cells}
    logical_aliases = []
    registered_alias_keys = set()
    for target in targets:
        anchor = target["anchor"]
        target_key = target["target_key"]
        alias_prefix = f"{target_key}|"
        for alias in target.get("aliases", ()):
            alias_cell_id = alias["alias_cell_id"]
            canonical_cell_id = alias["canonical_cell_id"]
            if not alias_cell_id.startswith(alias_prefix):
                raise ValueError(f"logical alias {alias_cell_id} is not owned by target {target_key}")
            logical_name = alias_cell_id[len(alias_prefix):]
            if not logical_name or "|" in logical_name:
                raise ValueError(f"logical alias {alias_cell_id} has an invalid cell name")
            canonical = cells_by_id.get(canonical_cell_id)
            if (canonical is None or canonical_cell_id not in target["cell_ids"]
                    or canonical["anchor"] != anchor or canonical["target_key"] != target_key):
                raise ValueError(f"logical alias {alias_cell_id} has no declared canonical target cell")
            if (canonical_cell_id not in cell_reports or canonical_cell_id not in cell_arrays
                    or alias_cell_id in cells_by_id or alias_cell_id in cell_reports
                    or alias_cell_id in cell_arrays):
                raise ValueError(f"logical alias {alias_cell_id} does not resolve to one physical cell")
            logical_key = (anchor, logical_name)
            if logical_key in registered_alias_keys:
                raise ValueError(f"logical alias {logical_key} was declared more than once")
            existing_cell_id = cell_key.get(logical_key)
            if existing_cell_id is not None and existing_cell_id != canonical_cell_id:
                raise ValueError(f"logical alias {logical_key} conflicts with a physical calibration cell")
            cell_key[logical_key] = canonical_cell_id
            registered_alias_keys.add(logical_key)
            logical_aliases.append({"logical_key": [anchor, logical_name],
                                    "alias_cell_id": alias_cell_id,
                                    "canonical_cell_id": canonical_cell_id})
    contrasts = compute_record_contrasts(names, cell_key, cell_reports, cell_arrays)
    diagnostic_cells = {}
    for cell in cells:
        diagnostic_cells[cell["cell_id"]] = {
            "group_scores": cell_reports[cell["cell_id"]]["group_scores"],
            "calibration_cycles": list(cell["calibration_cycles"]),
            "assessment_cycles": list(cell["assessment_cycles"]),
            "prediction_origin": cell_reports[cell["cell_id"]]["prediction_origin"],
        }
    return {
        "sample_id": str(row["sample_id"]), "animal": str(row["animal"]),
        "anesthesia": int(row["anesthesia"]), "N": core.cycle_count(row),
        "group_names": GROUP_NAMES,
        "target_windows": target_summaries,
        "cells": diagnostic_cells,
        "logical_cell_aliases": logical_aliases,
        "record_contrasts": contrasts,
        "aggregation_order": "record/channel means -> repeated-record animal mean on loss scale -> animal ratios/contrasts",
    }


def create_cell_predictions(cell: dict[str, Any], row: dict, normalized: np.ndarray,
                            known: np.ndarray, source_arrays: dict[str, np.ndarray],
                            names: list[str], fit_map: list[dict[str, Any]],
                            legacy_arrays: dict[str, np.ndarray] | None,
                            minimum_assessment: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    frames = np.arange(cell["assessment_frames"][0], cell["assessment_frames"][1], dtype=np.int64)
    truth = normalized[frames]
    valid_truth = np.isfinite(truth)
    common = known[frames]
    predictions = np.full((len(FIT_ARMS), len(frames), len(names)), np.nan, dtype=float)
    prediction_origin = "computed_after_freeze"
    legacy_pred_key = None
    if cell["anchor"] == "late" and cell["calibration_name"] in ("onset_bridge", "ell1"):
        legacy_pred_key = "pred_early_far" if cell["calibration_name"] == "onset_bridge" else "pred_recent_far"
        if legacy_arrays is not None:
            old_all = legacy_arrays[legacy_pred_key]
            if old_all.shape != (len(OLD_ARM_NAMES), len(frames), len(names)):
                raise ValueError(f"legacy bridge shape mismatch for {cell['cell_id']}")
            predictions = old_all[1:].copy()
            prediction_origin = "legacy_exact_far_bridge"
    per_channel = {}
    channel_scores = {}
    drift, u, phase = common[:, 0], common[:, 1:6], common[:, 11:17]
    for channel, name in enumerate(names):
        source = _source_predictions(common, channel, source_arrays)
        fits = fit_map[channel]
        channel_fit_status = {}
        scores = {}
        if prediction_origin != "legacy_exact_far_bridge":
            if source["shared"] is not None:
                shared = source["shared"]
                if fits["offset_only"].get("status") == "fitted":
                    predictions[FIT_ARMS.index("offset_only"), :, channel] = _apply_correction(shared, None, fits["offset_only"])
                if fits["input_gain_primary"].get("status") == "fitted":
                    predictions[FIT_ARMS.index("input_gain_primary"), :, channel] = _apply_correction(
                        shared, source["component"], fits["input_gain_primary"])
                if fits["drift_nuisance_control"].get("status") == "fitted":
                    predictions[FIT_ARMS.index("drift_nuisance_control"), :, channel] = _apply_correction(
                        shared, drift, fits["drift_nuisance_control"])
                if fits["five_coefficient_flexibility_reference"].get("status") == "fitted":
                    predictions[FIT_ARMS.index("five_coefficient_flexibility_reference"), :, channel] = _apply_correction(
                        shared, u, fits["five_coefficient_flexibility_reference"])
            if source["phase_base"] is not None and fits["phase_template_control"].get("status") == "fitted":
                predictions[FIT_ARMS.index("phase_template_control"), :, channel] = _apply_correction(
                    source["phase_base"], source["phase_component"], fits["phase_template_control"])
        for arm_index, arm in enumerate(FIT_ARMS):
            fit = fits[arm]
            public_status, reason = public_fit_status(fit)
            channel_fit_status[arm] = {"status": public_status, "reason": reason,
                                       "legacy_fit_status": fit.get("status"),
                                       "calibration_frames": int(fit.get("n_calibration", 0))}
            scores[arm] = score_one_channel(predictions[arm_index, :, channel], truth[:, channel],
                                            valid_truth[:, channel], fit, minimum_assessment)
        per_channel[name] = {"fit_statuses": channel_fit_status, "scores": scores}
        channel_scores[name] = scores
    groups = summarize_group_scores(names, channel_scores, FIT_ARMS)
    cell_report = {
        "cell_id": cell["cell_id"], "anchor": cell["anchor"],
        "calibration_name": cell["calibration_name"], "ell": cell["ell"],
        "calibration_cycles": list(cell["calibration_cycles"]),
        "assessment_cycles": list(cell["assessment_cycles"]),
        "calibration_frames": list(cell["calibration_frames"]),
        "assessment_frames": list(cell["assessment_frames"]),
        "prediction_origin": prediction_origin, "legacy_prediction_key": legacy_pred_key,
        "per_channel": per_channel, "channel_scores": channel_scores,
        "group_scores": groups,
        "valid_truth_frame_counts": {name: int(valid_truth[:, i].sum()) for i, name in enumerate(names)},
        "unsupported_expected_nan_predictions": int(np.isnan(predictions).sum()),
    }
    cell_arrays = {"frames": frames, "truth": truth, "valid_truth": valid_truth,
                   "known": common, "predictions": predictions,
                   "prediction_finite": np.isfinite(predictions),
                   "scorable_mask": np.broadcast_to(valid_truth[None, :, :], predictions.shape).copy()}
    return cell_report, cell_arrays


def build_target_baselines(target: dict[str, Any], names: list[str], normalized: np.ndarray,
                           known: np.ndarray, source_arrays: dict[str, np.ndarray],
                           legacy_arrays: dict[str, np.ndarray] | None,
                           minimum_assessment: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    frames = np.arange(target["assessment_frames"][0], target["assessment_frames"][1], dtype=np.int64)
    truth = normalized[frames]
    valid_truth = np.isfinite(truth)
    common = known[frames]
    prediction = np.full((len(frames), len(names)), np.nan, dtype=float)
    origin = "computed_from_frozen_source"
    legacy_key = "pred_early_far" if target["anchor"] == "late" else None
    if target["anchor"] == "late" and legacy_arrays is not None:
        prediction = legacy_arrays["pred_early_far"][0].copy()
        origin = "legacy_exact_far_baseline"
    per_channel = {}
    channel_scores = {}
    for channel, name in enumerate(names):
        source = _source_predictions(common, channel, source_arrays)
        fit = {"status": "fitted", "reason": ""} if source["shared"] is not None else {
            "status": "unestimable", "reason": "unsupported_source"}
        if origin != "legacy_exact_far_baseline" and source["shared"] is not None:
            prediction[:, channel] = source["shared"]
        score = score_one_channel(prediction[:, channel], truth[:, channel], valid_truth[:, channel],
                                  fit, minimum_assessment)
        per_channel[name] = {"status": score["status"], "reason": score["reason"],
                             "valid_frames": score["valid_frames"], "mse": score["mse"], "mae": score["mae"]}
        channel_scores[name] = {"shared_input_only": score}
    summary = {"target_key": target["target_key"], "anchor": target["anchor"],
               "assessment_cycles": list(target["assessment_cycles"]),
               "assessment_frames": list(target["assessment_frames"]),
               "prediction_origin": origin, "legacy_prediction_key": legacy_key,
               "per_channel": per_channel,
               "group_scores": summarize_group_scores(names, channel_scores, ("shared_input_only",)),
               "valid_truth_frame_counts": {name: int(valid_truth[:, i].sum()) for i, name in enumerate(names)},
               "unsupported_expected_nan_predictions": int(np.isnan(prediction).sum())}
    arrays = {"frames": frames, "truth": truth, "valid_truth": valid_truth,
              "known": common, "prediction": prediction,
              "prediction_finite": np.isfinite(prediction)}
    return summary, arrays


def load_source_status(meta: dict[str, Any] | None, stored: dict[str, Any] | None,
                       channel: int, name: str) -> dict[str, Any]:
    if stored is not None:
        return stored["source_support"][name]
    source = meta["channels"][channel]["source"]
    return {"input_source_status": source.get("input_source_status"),
            "input_source_reason": source.get("input_source_reason"),
            "phase_source_status": source.get("phase_source_status"),
            "phase_source_reason": source.get("phase_source_reason"),
            "joint_source_status": source.get("joint_source_status"),
            "joint_source_reason": source.get("joint_source_reason"),
            "donors": source.get("donors")}


def process_record(row: dict[str, Any], snapshot: dict[str, np.ndarray], cache: dict[str, np.ndarray],
                   protocol: dict[str, Any], source_arrays: dict[str, np.ndarray],
                   legacy_meta: dict[str, Any] | None, legacy_arrays: dict[str, np.ndarray] | None,
                   replay_record: dict[str, Any] | None = None,
                   replay_npz: dict[str, np.ndarray] | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    sid = str(row["sample_id"])
    names = snapshot["names"].astype(str).tolist()
    if names != cache["names"].astype(str).tolist():
        raise ValueError(f"literal snapshot/cache channel mismatch: sample {sid}")
    calcium = np.asarray(snapshot["calcium"], dtype=float)
    means = np.asarray(cache["calibration_mean"], dtype=float)
    scales = np.asarray(cache["calibration_scale"], dtype=float)
    if replay_npz is not None:
        means = np.asarray(replay_npz["calibration_mean"], dtype=float)
        scales = np.asarray(replay_npz["calibration_scale"], dtype=float)
        if not np.array_equal(np.isnan(means), np.isnan(cache["calibration_mean"])):
            raise ValueError(f"replay normalization mask mismatch: sample {sid}")
    normalized = normalize(calcium, means, scales)
    old_protocol = protocol["_legacy_source_protocol"]
    known = core.known_series(row, old_protocol)
    geometry = e5_record_cells(row)
    if replay_record is not None:
        stored_fit_map = replay_record["calibration_fits"]
    else:
        stored_fit_map = None
    source_support = {}
    source_models_by_channel = {}
    for channel, name in enumerate(names):
        source_support[name] = load_source_status(legacy_meta, replay_record, channel, name)
        source_models_by_channel[name] = {
            "input": source_fit_from_arrays(source_arrays, channel, "input"),
            "phase": source_fit_from_arrays(source_arrays, channel, "phase"),
        }
        for family in ("input", "phase"):
            if source_models_by_channel[name][family] is None:
                status_key = f"{family}_source_status"
                status = source_support[name].get(status_key)
                reason = "source_fit_failed" if status == "source_fit_failed" else (
                    "nonfinite_source_parameters" if status == "fitted" else "unsupported_source")
                source_models_by_channel[name][family] = {
                    "status": "source_fit_failed" if reason != "unsupported_source" else "unsupported_donors",
                    "reason": reason, "fit": None}
    min_cal = int(protocol["E5"]["support_and_status"]["target_minimum_valid_frames"]["calibration_per_record_channel"])
    min_assess = int(protocol["E5"]["support_and_status"]["target_minimum_valid_frames"]["assessment_per_record_channel"])
    unique_calibrations = geometry["unique_calibrations"]
    fit_cache: dict[str, list[dict[str, Any]]] = {}
    fit_provenance = {}
    for cal_cycles in unique_calibrations:
        key = calibration_key(cal_cycles)
        cal_frames = np.arange(core.cycle_boundary(row, cal_cycles[0]),
                               core.cycle_boundary(row, cal_cycles[1]), dtype=np.int64)
        if replay_record is not None:
            if key not in stored_fit_map:
                raise ValueError(f"stored calibration fit is absent for {sid} block {key}")
            saved_block = stored_fit_map[key]
            fit_cache[key] = [saved_block["channels"][name] for name in names]
            fit_provenance[key] = saved_block["provenance"]
        else:
            old_fit_list = fit_map_from_legacy(legacy_meta, cal_cycles, row) if legacy_meta is not None else None
            if old_fit_list is not None:
                fit_cache[key] = [{arm: old_fit_list[index].get(arm, {"status": "unestimable", "reason": "legacy_fit_absent", "n_calibration": 0})
                                   for arm in FIT_ARMS} for index in range(len(names))]
                fit_provenance[key] = "legacy_cached"
            else:
                fit_cache[key] = []
                for channel, name in enumerate(names):
                    models = source_models_by_channel[name]
                    fit_cache[key].append(fit_e5_target_fits(normalized, known, models,
                                                             cal_frames, channel, min_cal))
                fit_provenance[key] = "new_target_calibration"
    target_summaries: dict[str, Any] = {}
    target_arrays: dict[str, dict[str, np.ndarray]] = {}
    for target in geometry["targets"]:
        summary, arrays = build_target_baselines(target, names, normalized, known,
                                                  source_arrays, legacy_arrays, min_assess)
        target_summaries[target["anchor"]] = summary
        target_arrays[target["anchor"]] = arrays
        if replay_record is not None:
            saved_target = replay_record["targets"][target["anchor"]]
            summary["prediction_origin"] = saved_target["prediction_origin"]
            summary["legacy_prediction_key"] = saved_target["legacy_prediction_key"]
    cell_reports: dict[str, dict[str, Any]] = {}
    cell_arrays: dict[str, dict[str, np.ndarray]] = {}
    calibration_fits_json = {}
    stored_cell_reports = ({item["cell_id"]: item for item in replay_record["cells"]}
                           if replay_record is not None else {})
    for cell in geometry["cells"]:
        key = calibration_key(cell["calibration_cycles"])
        if key not in calibration_fits_json:
            calibration_fits_json[key] = {
                "calibration_cycles": list(cell["calibration_cycles"]),
                "calibration_frames": [core.cycle_boundary(row, cell["calibration_cycles"][0]),
                                       core.cycle_boundary(row, cell["calibration_cycles"][1])],
                "provenance": fit_provenance[key],
                "channels": {name: fit_cache[key][i] for i, name in enumerate(names)},
            }
        cell_report, arrays = create_cell_predictions(cell, row, normalized, known, source_arrays,
                                                       names, fit_cache[key], legacy_arrays, min_assess)
        if replay_record is not None:
            # Reconstruct predictions from stored parameters; preserve provenance for exact report replay.
            saved_cell = stored_cell_reports[cell["cell_id"]]
            cell_report["prediction_origin"] = saved_cell["prediction_origin"]
            cell_report["legacy_prediction_key"] = saved_cell["legacy_prediction_key"]
        cell_reports[cell["cell_id"]] = cell_report
        cell_arrays[cell["cell_id"]] = arrays
    record_summary = build_record_summary(row, names, target_summaries, cell_reports,
                                          cell_arrays, geometry["cells"], geometry["targets"])
    source_status_summary = {
        name: {key: source_support[name].get(key)
               for key in ("input_source_status", "input_source_reason", "phase_source_status",
                           "phase_source_reason", "joint_source_status", "joint_source_reason", "donors")}
        for name in names
    }
    metadata = {
        "schema": "toyoshima_e5_record_evidence_v1",
        "sample_id": sid, "animal": str(row["animal"]), "anesthesia": int(row["anesthesia"]),
        "fps": float(row["fps"]), "first_frame": float(row["first_frame"]),
        "half_period_frames": float(row["half_period_frames"]), "frames": int(row["frames"]),
        "N": geometry["N"], "names": names,
        "source_support": source_status_summary,
        "calibration_fits": calibration_fits_json,
        "cells": [cell_reports[cell["cell_id"]] for cell in geometry["cells"]],
        "targets": target_summaries,
        "record_summary": record_summary,
        "coverage": {
            "unique_cells": len(geometry["cells"]),
            "unique_calibration_blocks": len(unique_calibrations),
            "unique_targets": len(geometry["targets"]),
            "legacy_calibration_blocks_reused": sum(value == "legacy_cached" for value in fit_provenance.values()),
            "new_calibration_blocks_fitted": sum(value == "new_target_calibration" for value in fit_provenance.values()),
            "legacy_far_cells_reused": sum(cell_reports[cell["cell_id"]]["prediction_origin"] == "legacy_exact_far_bridge"
                                            for cell in geometry["cells"]),
            "new_prediction_cells": sum(cell_reports[cell["cell_id"]]["prediction_origin"] != "legacy_exact_far_bridge"
                                         for cell in geometry["cells"]),
        },
        "scope_note": "Supplied processed ratio, nominal input, row clock, and frozen prefix scale; no causal, latent-state, or physical-gain claim.",
    }
    arrays_out: dict[str, np.ndarray] = {
        "names": np.asarray(names, dtype=np.str_),
        "calibration_mean": means,
        "calibration_scale": scales,
        "src_input_beta": source_arrays["src_input_beta"],
        "src_input_scale": source_arrays["src_input_scale"],
        "src_input_intercept": source_arrays["src_input_intercept"],
        "src_phase_beta": source_arrays["src_phase_beta"],
        "src_phase_scale": source_arrays["src_phase_scale"],
        "src_phase_intercept": source_arrays["src_phase_intercept"],
        "src_joint_beta": source_arrays["src_joint_beta"],
        "src_joint_scale": source_arrays["src_joint_scale"],
        "src_joint_intercept": source_arrays["src_joint_intercept"],
    }
    for index, cell in enumerate(geometry["cells"]):
        arr = cell_arrays[cell["cell_id"]]
        prefix = f"cell_{index:02d}_"
        arrays_out[prefix + "frames"] = arr["frames"]
        arrays_out[prefix + "truth"] = arr["truth"]
        arrays_out[prefix + "valid_truth"] = arr["valid_truth"]
        arrays_out[prefix + "known"] = arr["known"]
        arrays_out[prefix + "predictions"] = arr["predictions"]
        arrays_out[prefix + "prediction_finite"] = arr["prediction_finite"]
        arrays_out[prefix + "scorable_mask"] = arr["scorable_mask"]
    for index, anchor in enumerate(("early", "mid", "late")):
        arr = target_arrays[anchor]
        prefix = f"target_{index:02d}_"
        arrays_out[prefix + "frames"] = arr["frames"]
        arrays_out[prefix + "truth"] = arr["truth"]
        arrays_out[prefix + "valid_truth"] = arr["valid_truth"]
        arrays_out[prefix + "known"] = arr["known"]
        arrays_out[prefix + "shared_input_only_prediction"] = arr["prediction"]
        arrays_out[prefix + "prediction_finite"] = arr["prediction_finite"]
    return metadata, arrays_out


def aggregate_loss_records(items: list[dict[str, Any]], arms: list[str], ratio_name: str,
                           eligible_animals: list[str], group: str) -> dict[str, Any]:
    by_animal: dict[str, list[dict[str, Any]]] = {animal: [] for animal in eligible_animals}
    for item in items:
        by_animal.setdefault(str(item["animal"]), []).append(item)
    animal_rows = []
    for animal in eligible_animals:
        record_rows = by_animal.get(animal, [])
        missing = [row.get("sample_id") for row in record_rows if not row.get("defined")]
        all_arm_losses: dict[str, dict[str, float]] = {}
        if not record_rows or missing:
            animal_rows.append({"animal": animal, "status": "undefined", "reason": "missing_record_support",
                                "records": [row.get("sample_id") for row in record_rows],
                                "missing_record_support": missing, "value": None, "arm_losses": {}})
            continue
        nonfinite_arms = []
        for arm in arms:
            values_mse = [row["arm_losses"][arm]["mse"] for row in record_rows]
            values_mae = [row["arm_losses"][arm].get("mae") for row in record_rows]
            if any(value is None or not math.isfinite(float(value)) for value in values_mse):
                missing.append(arm)
                if any(value is not None and not math.isfinite(float(value)) for value in values_mse):
                    nonfinite_arms.append(arm)
                continue
            mean_mae = (float(np.mean(values_mae))
                        if all(value is not None and math.isfinite(float(value)) for value in values_mae)
                        else None)
            all_arm_losses[arm] = {"mse": float(np.mean(values_mse)), "mae": mean_mae}
        if missing or not all_arm_losses:
            numerical_causes = [{"status": "numerical_failure", "reason": "nonfinite_aggregate_arm_loss",
                                 "arm": arm} for arm in nonfinite_arms]
            animal_rows.append({
                "animal": animal,
                "status": "numerical_failure" if numerical_causes else "undefined",
                "reason": "nonfinite_aggregate_arm_loss" if numerical_causes else "missing_arm_loss",
                "causes": numerical_causes,
                "records": [row.get("sample_id") for row in record_rows],
                "missing_record_support": missing, "value": None, "arm_losses": all_arm_losses,
            })
            continue
        value = None
        reason = ""
        causes = []
        status = "defined"
        if ratio_name == "R_late_5vs1":
            calc = ratio_result(all_arm_losses["gain_ell1"]["mse"], all_arm_losses["gain_ell5"]["mse"], "freshness")
            status, reason, value = calc["status"], calc["reason"], calc["value"]
            causes = calc.get("causes", [])
        elif ratio_name.startswith("U_") or ratio_name.startswith("P_"):
            calc = ratio_result(all_arm_losses[arms[0]]["mse"], all_arm_losses[arms[1]]["mse"], "utility")
            status, reason, value = calc["status"], calc["reason"], calc["value"]
            causes = calc.get("causes", [])
        elif ratio_name == "U1_minus_U5":
            u1 = ratio_result(all_arm_losses["gain_ell1"]["mse"], all_arm_losses["offset_ell1"]["mse"], "utility")
            u5 = ratio_result(all_arm_losses["gain_ell5"]["mse"], all_arm_losses["offset_ell5"]["mse"], "utility")
            calc = difference_metric(u1, u5)
            status, reason, value = calc["status"], calc["reason"], calc["value"]
            causes = calc.get("causes", [])
        elif ratio_name == "P1_minus_P5":
            p1 = ratio_result(all_arm_losses["phase_ell1"]["mse"], all_arm_losses["offset_ell1"]["mse"], "utility")
            p5 = ratio_result(all_arm_losses["phase_ell5"]["mse"], all_arm_losses["offset_ell5"]["mse"], "utility")
            calc = difference_metric(p1, p5)
            status, reason, value = calc["status"], calc["reason"], calc["value"]
            causes = calc.get("causes", [])
        elif ratio_name == "D_late":
            u1 = ratio_result(all_arm_losses["gain_ell1"]["mse"], all_arm_losses["offset_ell1"]["mse"], "utility")
            u5 = ratio_result(all_arm_losses["gain_ell5"]["mse"], all_arm_losses["offset_ell5"]["mse"], "utility")
            p1 = ratio_result(all_arm_losses["phase_ell1"]["mse"], all_arm_losses["offset_ell1"]["mse"], "utility")
            p5 = ratio_result(all_arm_losses["phase_ell5"]["mse"], all_arm_losses["offset_ell5"]["mse"], "utility")
            calc = difference_metric(difference_metric(u1, u5), difference_metric(p1, p5))
            status, reason, value = calc["status"], calc["reason"], calc["value"]
            causes = calc.get("causes", [])
        if status != "defined":
            value = None
        animal_rows.append({"animal": animal, "status": status, "reason": reason,
                            "causes": causes, "records": [row.get("sample_id") for row in record_rows],
                            "value": value, "arm_losses": all_arm_losses})
    defined = [float(row["value"]) for row in animal_rows if row["status"] == "defined"]
    positives = sum(value > 0 for value in defined)
    return {
        "group": group, "contrast": ratio_name,
        "eligible_animal_denominator": len(eligible_animals),
        "defined_n": len(defined),
        "positive_n": positives,
        "positive_fraction_of_fixed_eligible_denominator": positives / len(eligible_animals) if eligible_animals else None,
        "median": float(np.median(defined)) if defined else None,
        "range": [float(min(defined)), float(max(defined))] if defined else None,
        "undefined_causes": _count_undefined(animal_rows),
        "animals": animal_rows,
    }


def _count_undefined(animal_rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in animal_rows:
        if row["status"] != "defined":
            reason = str(row.get("reason") or "undefined")
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def animal_loss_curve(records: list[dict[str, Any]], eligible_animals: list[str],
                      anchor: str, arm: str, group: str) -> dict[str, Any]:
    per_animal = []
    for animal in eligible_animals:
        record_rows = [record for record in records if str(record["animal"]) == animal]
        values = []
        reasons = []
        for record in record_rows:
            curve = record["record_contrasts"][group]["three_age_curves"][anchor][arm]
            if curve["support"]["status"] != "scored" or not all(curve["losses_by_ell"].get(str(ell)) is not None for ell in (1, 3, 5)):
                reasons.append(curve["support"].get("reason", "insufficient_support"))
            else:
                values.append(curve["losses_by_ell"])
        if not record_rows or reasons or len(values) != len(record_rows):
            per_animal.append({"animal": animal, "status": "undefined", "reason": ";".join(sorted(set(reasons))) or "missing_record_support",
                               "records": [record["sample_id"] for record in record_rows], "losses_by_ell": None})
        else:
            per_animal.append({"animal": animal, "status": "defined", "reason": "",
                               "records": [record["sample_id"] for record in record_rows],
                               "losses_by_ell": {str(ell): float(np.mean([value[str(ell)] for value in values]))
                                                  for ell in (1, 3, 5)}})
    return {"group": group, "anchor": anchor, "arm": arm,
            "eligible_animal_denominator": len(eligible_animals),
            "defined_n": sum(row["status"] == "defined" for row in per_animal),
            "undefined_causes": _count_undefined(per_animal), "animals": per_animal}


def build_animal_rollups(record_summaries: list[dict[str, Any]],
                         cohort_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_anesthesia: dict[str, Any] = {}
    for anesthesia in (0, 1):
        stratum_key = f"AN{anesthesia}"
        eligible = sorted({str(row["animal"]) for row in cohort_rows if int(row["anesthesia"]) == anesthesia}, key=int)
        records = [item for item in record_summaries if int(item["anesthesia"]) == anesthesia]
        group_rollups = {}
        for group in GROUP_NAMES:
            values_by_contrast: dict[str, list[dict[str, Any]]] = {}
            for record in records:
                group_data = record["record_contrasts"][group]
                contrast_data = group_data["contrasts"]
                r = contrast_data["R_late_5vs1"]
                r_losses = r.get("arm_losses", {})
                r_defined = (r.get("status") == "scored"
                             and r_losses.get("gain_ell1", {}).get("mse") is not None
                             and r_losses.get("gain_ell5", {}).get("mse") is not None)
                values_by_contrast.setdefault("R_late_5vs1", []).append({
                    "sample_id": record["sample_id"], "animal": record["animal"],
                    "defined": r_defined,
                    "arm_losses": {
                        "gain_ell1": r_losses.get("gain_ell1", {"mse": None, "mae": None}),
                        "gain_ell5": r_losses.get("gain_ell5", {"mse": None, "mae": None}),
                    },
                    "reason": r.get("reason") or r.get("status"),
                })
                for ell in (1, 3, 5):
                    udata = contrast_data["U_late_by_ell"][ell]
                    us = udata["support"]
                    ud = (us.get("status") == "scored" and udata.get("gain_loss") is not None
                          and udata.get("offset_loss") is not None)
                    values_by_contrast.setdefault(f"U_ell{ell}", []).append({
                        "sample_id": record["sample_id"], "animal": record["animal"], "defined": ud,
                        "arm_losses": {
                            f"gain_ell{ell}": {"mse": udata.get("gain_loss"), "mae": None},
                            f"offset_ell{ell}": {"mse": udata.get("offset_loss"), "mae": None},
                        },
                        "reason": udata.get("contrast", {}).get("reason") or us.get("reason"),
                    })
                    pdata = contrast_data["P_late_by_ell"][ell]
                    ps = pdata["support"]
                    pd = (ps.get("status") == "scored" and pdata.get("phase_loss") is not None
                          and pdata.get("offset_loss") is not None)
                    values_by_contrast.setdefault(f"P_ell{ell}", []).append({
                        "sample_id": record["sample_id"], "animal": record["animal"], "defined": pd,
                        "arm_losses": {
                            f"phase_ell{ell}": {"mse": pdata.get("phase_loss"), "mae": None},
                            f"offset_ell{ell}": {"mse": pdata.get("offset_loss"), "mae": None},
                        },
                        "reason": pdata.get("contrast", {}).get("reason") or ps.get("reason"),
                    })
                for diff_name in ("U1_minus_U5", "P1_minus_P5"):
                    diff = contrast_data[diff_name]
                    support = diff["support"]
                    losses = diff["arm_losses"]
                    defined = (support.get("status") == "scored" and bool(losses)
                               and all(loss.get("mse") is not None for loss in losses.values()))
                    values_by_contrast.setdefault(diff_name, []).append({
                        "sample_id": record["sample_id"], "animal": record["animal"],
                        "defined": defined, "arm_losses": losses,
                        "reason": diff.get("contrast", {}).get("reason") or support.get("reason"),
                    })
                ddata = contrast_data["D_late"]
                ds = ddata["support"]
                d_losses = ddata["arm_losses"]
                d_defined = (ds.get("status") == "scored" and bool(d_losses)
                             and all(loss.get("mse") is not None for loss in d_losses.values()))
                values_by_contrast.setdefault("D_late", []).append({
                    "sample_id": record["sample_id"], "animal": record["animal"],
                    "defined": d_defined, "arm_losses": d_losses,
                    "reason": ddata.get("contrast", {}).get("reason") or ds.get("reason"),
                })
            # Form ratios only after averaging each record's matched channel losses within animal.
            aggregate = {}
            for name, items in values_by_contrast.items():
                if name == "R_late_5vs1":
                    aggregate[name] = aggregate_loss_records(items,
                        ["gain_ell1", "gain_ell5"], name, eligible, group)
                elif name.startswith("U_") or name.startswith("P_"):
                    aggregate[name] = aggregate_loss_records(items,
                        list(items[0]["arm_losses"]) if items else [], name, eligible, group)
                elif name in ("U1_minus_U5", "P1_minus_P5"):
                    aggregate[name] = aggregate_loss_records(items,
                        list(items[0]["arm_losses"]) if items else [], name, eligible, group)
                elif name == "D_late":
                    aggregate[name] = aggregate_loss_records(items,
                        ["gain_ell1", "offset_ell1", "phase_ell1",
                         "gain_ell5", "offset_ell5", "phase_ell5"], name, eligible, group)
            derived = {name: aggregate[name] for name in
                       ("U1_minus_U5", "P1_minus_P5", "D_late") if name in aggregate}
            curves = {}
            for anchor in ("early", "mid", "late"):
                curves[anchor] = {arm: animal_loss_curve(records, eligible, anchor, arm, group)
                                  for arm in FIT_ARMS}
            group_rollups[group] = {
                "eligible_animals": eligible,
                "fixed_eligible_animal_denominator": len(eligible),
                "record_count": len([record for record in records]),
                "loss_first_contrasts": aggregate,
                "within_animal_age_differences": derived,
                "three_age_curves": curves,
                "diagnostic_arms": ["drift_nuisance_control", "five_coefficient_flexibility_reference"],
                "status_counts": _rollup_status_counts(records, group),
            }
        by_anesthesia[stratum_key] = {"eligible_animals": eligible,
                                      "eligible_animal_denominator": len(eligible),
                                      "record_count": len(records), "groups": group_rollups}
    return {"schema": "toyoshima_e5_animal_rollup_v1",
            "aggregation_order": "record/channel losses -> repeated-record animal mean on loss scale -> ratio/contrast -> descriptive distribution",
            "by_anesthesia": by_anesthesia,
            "population_inference": "No p-values, biological confidence intervals, population equivalence, or global acceptance.",
            "anesthesia_key_overwrite_avoided": True}

def label_rollup_scope(rollup: dict[str, Any], kind: str,
                       record_ids: list[str], cell_count: int) -> dict[str, Any]:
    if kind not in ("full", "smoke"):
        raise ValueError("rollup scope must be full or smoke")
    rollup["cohort_scope"] = {
        "label": ("partial_smoke_pipeline_boundary_only_not_a_scientific_cohort_result"
                  if kind == "smoke" else "primary20_full_cohort"),
        "sample_ids": list(record_ids),
        "record_count": len(record_ids),
        "cell_count": cell_count,
        "not_for_cohort_inference": kind == "smoke",
    }
    return rollup


def _rollup_status_counts(records: list[dict[str, Any]], group: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        group_data = record["record_contrasts"].get(group, {})
        for cell in record["cells"].values():
            for arm, data in cell["group_scores"].get(group, {}).get("arms", {}).items():
                status = str(data.get("status", "unknown"))
                counts[status] = counts.get(status, 0) + 1
        for contrast in group_data.get("contrasts", {}).values():
            if isinstance(contrast, dict) and "status" in contrast:
                status = str(contrast["status"])
                counts[status] = counts.get(status, 0) + 1
    return counts


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def read_npz_file(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def create_run_inputs() -> tuple[Archive, Archive, dict, dict, dict, dict, dict, dict]:
    audit = Audit()
    protocol, plan, _, _, _ = verify_design_inputs(audit)
    evidence, inputs, run_manifest, input_index, dataset = verify_inputs_and_evidence(audit)
    if audit.failures:
        evidence.close()
        inputs.close()
        raise PreflightError(f"post-freeze source-integrity check failed: {audit.failures[:3]}")
    source_protocol = inputs.json("source/protocol.json")
    protocol["_legacy_source_protocol"] = source_protocol
    primary_ids = [str(row["sample_id"]) for row in plan["records"]]
    rows = {str(row["sample_id"]): row for row in dataset["records"]}
    return evidence, inputs, protocol, plan, run_manifest, input_index, dataset, {sid: rows[sid] for sid in primary_ids}


def load_old_case(evidence: Archive, case_index: list[dict], sample_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    key = f"primary20/sample_{sample_id}"
    entry = next((item for item in case_index if item.get("case_key") == key), None)
    if entry is None:
        raise KeyError(f"old primary20 bridge case absent: {sample_id}")
    meta = evidence.json(entry["metadata_path"])
    required = (
        "calibration_mean", "calibration_scale", "src_input_beta", "src_input_scale", "src_input_intercept",
        "src_phase_beta", "src_phase_scale", "src_phase_intercept", "src_joint_beta", "src_joint_scale",
        "src_joint_intercept", "pred_early_far", "pred_recent_far",
    )
    arrays = evidence.npz(entry["arrays_path"], required)
    return meta, arrays


def run_case(evidence: Archive, inputs: Archive, protocol: dict[str, Any],
             row: dict[str, Any], old_case_index: list[dict],
             replay_record: dict[str, Any] | None = None,
             replay_npz: dict[str, np.ndarray] | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    sid = str(row["sample_id"])
    snapshot = inputs.npz(f"source/dataset/record_{sid}.npz")
    cache = inputs.npz(f"source/training_cache/record_{sid}.npz",
                       ("names", "calibration_mean", "calibration_scale", "mx_10", "my_10",
                        "cov_10", "cross_10", "count_10"))
    legacy_meta = legacy_arrays = None
    if replay_record is None:
        legacy_meta, legacy_arrays = load_old_case(evidence, old_case_index, sid)
        source_arrays = source_record_arrays(legacy_arrays)
    else:
        source_arrays = source_record_arrays(replay_npz)
    return process_record(row, snapshot, cache, protocol, source_arrays,
                          legacy_meta, legacy_arrays, replay_record, replay_npz)


def run_experiment(kind: str, go: bool) -> dict[str, Any]:
    if not go:
        raise RuntimeError("--go is required after the revision_2 freeze and parent GO")
    verify_freeze()
    if kind not in ("smoke", "full"):
        raise ValueError("run kind must be smoke or full")
    evidence, inputs, protocol, plan, run_manifest, input_index, dataset, primary_rows = create_run_inputs()
    try:
        old_case_index = evidence.json("reports/case_index.json")
        if kind == "smoke":
            expected_ids = ["9", "1", "23", "24"]
            selected = {sid: primary_rows[sid] for sid in expected_ids}
        else:
            expected_ids = sorted(primary_rows, key=int)
            selected = {sid: primary_rows[sid] for sid in expected_ids}
        expected_cells = len(expected_ids) * CELLS_PER_RECORD
        if kind == "full" and (len(expected_ids) != 20 or expected_cells != 220):
            raise RuntimeError("full run does not match the frozen 20-record/220-cell cohort")
        if list(selected) != expected_ids:
            raise RuntimeError("selected run records differ from the declared record order")
        runs_root = ROOT / "runs"
        runs_root.mkdir(exist_ok=True)
        run_id = f"{kind}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        run_root = runs_root / run_id
        run_root.mkdir()
        record_root = run_root / "records"
        record_root.mkdir()
        state_path = run_root / "run_state.json"
        state = {"schema": "toyoshima_e5_run_state_v1",
                 "implementation_revision": "revision_2_alias_registry",
                 "status": "IN_PROGRESS", "kind": kind,
                 "expected_records": len(selected), "completed_records": [],
                 "freeze_manifest_sha256": sha256_file(FREEZE_PATH),
                 "prior_v1_freeze_sha256": V1_FREEZE_SHA256,
                 "prior_v1_failed_run_state_sha256": V1_FAILED_RUN_STATE_SHA256,
                 "outcome_exposure": "Revision_2 outcomes are computed only after this revision freeze and explicit GO. The immutable v1 smoke computed sample9 fits/predictions/scores in RAM before KeyError; no per-record artifact or scientific score persisted or was inspected."}
        write_json(state_path, state)
        record_manifests = []
        summaries = []
        for sid, row in selected.items():
            metadata, arrays = run_case(evidence, inputs, protocol, row, old_case_index)
            npz_path = record_root / f"sample_{sid}.npz"
            json_path = record_root / f"sample_{sid}.json"
            payload = npz_bytes(arrays)
            npz_path.write_bytes(payload)
            write_json(json_path, metadata)
            record_manifest = {
                "sample_id": sid,
                "animal": metadata["animal"],
                "anesthesia": metadata["anesthesia"],
                "N": metadata["N"],
                "arrays_path": npz_path.relative_to(run_root).as_posix(),
                "arrays_bytes": len(payload),
                "arrays_sha256": sha256_bytes(payload),
                "metadata_path": json_path.relative_to(run_root).as_posix(),
                "metadata_bytes": json_path.stat().st_size,
                "metadata_sha256": sha256_file(json_path),
                "cells": metadata["coverage"]["unique_cells"],
                "legacy_calibration_blocks_reused": metadata["coverage"]["legacy_calibration_blocks_reused"],
                "new_calibration_blocks_fitted": metadata["coverage"]["new_calibration_blocks_fitted"],
                "legacy_far_cells_reused": metadata["coverage"]["legacy_far_cells_reused"],
                "new_prediction_cells": metadata["coverage"]["new_prediction_cells"],
            }
            record_manifests.append(record_manifest)
            summaries.append(metadata["record_summary"])
            state["completed_records"].append(sid)
            state["completed_cells"] = sum(int(item["cells"]) for item in record_manifests)
            state["outcome_exposure"] = "Partial revision_2 E5 outcomes persisted; preserve this attempt unchanged. The v1 sample9 RAM-only failure remains in the freeze ancestry."
            write_json(state_path, state)
            print(json.dumps({"record_completed": sid, "N": metadata["N"],
                              "cells": metadata["coverage"]["unique_cells"],
                              "legacy_far_cells_reused": metadata["coverage"]["legacy_far_cells_reused"],
                              "new_prediction_cells": metadata["coverage"]["new_prediction_cells"]},
                             sort_keys=True), flush=True)
        completed_ids = [str(item["sample_id"]) for item in record_manifests]
        if completed_ids != expected_ids:
            raise RuntimeError(f"completed records differ from expected run IDs: {completed_ids}")
        cells_completed = sum(int(item["cells"]) for item in record_manifests)
        if cells_completed != expected_cells:
            raise RuntimeError(f"completed cells differ from expected count: {cells_completed} != {expected_cells}")
        rollup = label_rollup_scope(
            build_animal_rollups(summaries, list(selected.values())),
            kind, expected_ids, cells_completed)
        write_json(run_root / "animal_rollups.json", rollup)
        smoke_replay = None
        if kind == "smoke":
            smoke_audit = Audit()
            replay_summaries, replayed_cells = replay_saved_records(
                run_root, record_manifests, expected_ids, expected_cells,
                selected, evidence, inputs, protocol, smoke_audit, "smoke_boundary_replay")
            replay_rollup = label_rollup_scope(
                build_animal_rollups(replay_summaries, list(selected.values())),
                kind, expected_ids, replayed_cells)
            stored_rollup = json.loads((run_root / "animal_rollups.json").read_text(encoding="utf-8"))
            compare_json_numeric(stored_rollup, jsonable(replay_rollup),
                                 smoke_audit, "smoke_boundary_replay.animal_rollups")
            smoke_replay = {
                "schema": "toyoshima_e5_smoke_roundtrip_v1",
                "implementation_revision": "revision_2_alias_registry",
                "status": "FAILED" if smoke_audit.failures else "SMOKE_NO_REFIT_ROUNDTRIP_PASSED",
                "cohort_scope": "partial_smoke_pipeline_boundary_only_not_a_scientific_cohort_result",
                "records": len(replay_summaries),
                "cells": replayed_cells,
                "expected_records": len(expected_ids),
                "expected_cells": expected_cells,
                "target_fit_calls": 0,
                "checks": smoke_audit.checks,
                "failures": smoke_audit.failures,
                "maxima": smoke_audit.maxima,
                "unsupported_matching_nan_counts": smoke_audit.unsupported_counts,
            }
            write_json(run_root / "smoke_replay.json", smoke_replay)
            if smoke_audit.failures:
                raise RuntimeError("smoke serialization/no-refit replay comparison failed")
        manifest = {
            "schema": "toyoshima_e5_run_manifest_v1",
            "implementation_revision": "revision_2_alias_registry",
            "status": "COMPLETE" if kind == "full" else "SMOKE_COMPLETE_NOT_FULL_COHORT",
            "freeze_manifest_sha256": sha256_file(FREEZE_PATH),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "source_plan_sha256": sha256_file(SOURCE_PLAN_PATH),
            "execution_contract_sha256": sha256_file(CONTRACT_PATH),
            "driver_sha256": sha256_file(DRIVER_PATH),
            "pure_core_sha256": sha256_file(PURE_CORE_PATH),
            "input_archive_sha256": input_index["archive_sha256"],
            "evidence_archive_sha256": run_manifest["run"]["archive_sha256"],
            "records_expected": len(expected_ids),
            "records_completed": len(record_manifests),
            "cells_expected": expected_cells,
            "cells_completed": cells_completed,
            "legacy_calibration_blocks_referenced": sum(item["legacy_calibration_blocks_reused"] for item in record_manifests),
            "new_unique_calibration_blocks_fitted": sum(item["new_calibration_blocks_fitted"] for item in record_manifests),
            "legacy_far_cells_reused": sum(item["legacy_far_cells_reused"] for item in record_manifests),
            "new_prediction_cells": sum(item["new_prediction_cells"] for item in record_manifests),
            "records": record_manifests,
            "rollup_path": "animal_rollups.json",
            "rollup_cohort_scope": rollup["cohort_scope"],
            "smoke_replay_path": "smoke_replay.json" if smoke_replay is not None else None,
            "smoke_replay_status": smoke_replay["status"] if smoke_replay is not None else None,
            "smoke_roundtrip_replay_performed": smoke_replay is not None,
            "no_refit_replay_required": kind == "full",
            "no_p_values_or_population_intervals": True,
            "cohort_eligibility_fixed": True,
        }
        write_json(run_root / "run_manifest.json", manifest)
        state["status"] = manifest["status"]
        state["run_manifest_sha256"] = sha256_file(run_root / "run_manifest.json")
        state["completed_cells"] = manifest["cells_completed"]
        write_json(state_path, state)
        return {"run_root": run_root.relative_to(ROOT).as_posix(), "manifest": manifest}
    except Exception as error:
        # Any already written per-record outcome remains untouched and explicitly partial.
        if "state_path" in locals() and state_path.exists():
            state["status"] = "PARTIAL_FAILED"
            state["failure_type"] = type(error).__name__
            state["failure_message"] = str(error)
            state["outcome_exposure"] = "Partial revision_2 E5 outcomes persisted; immutable artifacts preserved; v1 sample9 RAM-only attempt remains in freeze ancestry."
            write_json(state_path, state)
        raise
    finally:
        evidence.close()
        inputs.close()


def compare_saved_npz(expected: dict[str, np.ndarray], actual: dict[str, np.ndarray],
                      audit: Audit, sample_id: str) -> None:
    audit.check(f"replay.{sample_id}.array_keys", set(expected) == set(actual),
                {"expected": sorted(expected), "actual": sorted(actual)})
    for key in sorted(set(expected) & set(actual)):
        left, right = expected[key], actual[key]
        if left.dtype.kind in "USO" or right.dtype.kind in "USO" or left.dtype == bool or right.dtype == bool or left.dtype.kind in "iu" or right.dtype.kind in "iu":
            audit.check(f"replay.{sample_id}.{key}.exact", np.array_equal(left, right))
        else:
            category = "truth" if "truth" in key or "normalization" in key else "known" if key.endswith("known") else "prediction"
            audit.compare(f"replay.{sample_id}.{key}", left, right,
                          TOL[category]["atol"], TOL[category]["rtol"])


def compare_json_numeric(reference: Any, actual: Any, audit: Audit, label: str) -> None:
    if isinstance(reference, dict) and isinstance(actual, dict):
        audit.check(label + ".keys", set(reference) == set(actual),
                    None if set(reference) == set(actual) else {"reference": sorted(reference), "actual": sorted(actual)})
        for key in set(reference) & set(actual):
            compare_json_numeric(reference[key], actual[key], audit, f"{label}.{key}")
        return
    if isinstance(reference, list) and isinstance(actual, list):
        audit.check(label + ".length", len(reference) == len(actual))
        for index, (left, right) in enumerate(zip(reference, actual)):
            compare_json_numeric(left, right, audit, f"{label}[{index}]")
        return
    if isinstance(reference, (int, float)) and not isinstance(reference, bool) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        audit.compare(label, reference, actual, TOL["loss"]["atol"], TOL["loss"]["rtol"])
    else:
        audit.check(label, reference == actual, None if reference == actual else {"reference": reference, "actual": actual})

def replay_saved_records(run_root: Path, records: list[dict[str, Any]],
                        expected_ids: list[str], expected_cells: int,
                        primary_rows: dict[str, dict[str, Any]],
                        evidence: Archive, inputs: Archive, protocol: dict[str, Any],
                        audit: Audit, label: str) -> tuple[list[dict[str, Any]], int]:
    record_ids = [str(record["sample_id"]) for record in records]
    if record_ids != expected_ids:
        raise RuntimeError(f"{label} record IDs differ from expected cohort: "
                           f"expected {expected_ids}, got {record_ids}")
    if expected_cells != len(expected_ids) * CELLS_PER_RECORD:
        raise RuntimeError(f"{label} expected-cell contract is inconsistent")
    replay_summaries = []
    replayed_cells = 0
    for record in records:
        sid = str(record["sample_id"])
        npz_path = run_root / record["arrays_path"]
        json_path = run_root / record["metadata_path"]
        if sha256_file(npz_path) != record["arrays_sha256"] or sha256_file(json_path) != record["metadata_sha256"]:
            raise RuntimeError(f"saved record hash mismatch: {sid}")
        saved_meta = json.loads(json_path.read_text(encoding="utf-8"))
        saved_npz = read_npz_file(npz_path)
        saved_cells = int(saved_meta["coverage"]["unique_cells"])
        audit.check(f"{label}.{sid}.saved_cell_count",
                    saved_cells == CELLS_PER_RECORD and saved_cells == int(record["cells"]),
                    {"saved": saved_cells, "manifest": record.get("cells"),
                     "expected_per_record": CELLS_PER_RECORD})
        # Replay reconstructs predictions from persisted calibration fits; it never refits targets.
        record_meta, replay_npz = run_case(evidence, inputs, protocol, primary_rows[sid], [],
                                           replay_record=saved_meta, replay_npz=saved_npz)
        compare_saved_npz(saved_npz, replay_npz, audit, f"{label}.{sid}")
        compare_json_numeric(saved_meta["record_summary"], jsonable(record_meta["record_summary"]),
                             audit, f"{label}.{sid}.record_summary")
        actual_cells = int(record_meta["coverage"]["unique_cells"])
        audit.check(f"{label}.{sid}.cell_count",
                    actual_cells == CELLS_PER_RECORD and actual_cells == int(record["cells"]),
                    {"replayed": actual_cells, "manifest": record.get("cells"),
                     "expected_per_record": CELLS_PER_RECORD})
        replayed_cells += actual_cells
        replay_summaries.append(record_meta["record_summary"])
    audit.check(f"{label}.record_count", len(replay_summaries) == len(expected_ids))
    audit.check(f"{label}.cell_count", replayed_cells == expected_cells,
                {"replayed": replayed_cells, "expected": expected_cells})
    return replay_summaries, replayed_cells


def recompute_run(run_root: Path, go: bool) -> dict[str, Any]:
    if not go:
        raise RuntimeError("--go is required for post-freeze replay")
    verify_freeze()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    if not run_root.is_relative_to(ROOT) or not run_root.is_dir():
        raise ValueError("replay run directory must be within this experiment root")
    manifest_path = run_root / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("run manifest is absent; partial evidence cannot be called replay-complete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE":
        raise RuntimeError("full-run replay requires a COMPLETE full-cohort run")
    current_freeze_sha256 = sha256_file(FREEZE_PATH)
    run_freeze_sha256 = manifest.get("freeze_manifest_sha256")
    parent_freeze_hash_matches = run_freeze_sha256 == current_freeze_sha256
    if not parent_freeze_hash_matches:
        raise RuntimeError("run manifest freeze_manifest_sha256 differs from the current freeze file")
    evidence, inputs, protocol, plan, old_run_manifest, input_index, dataset, primary_rows = create_run_inputs()
    audit = Audit()
    try:
        cohort_ids = sorted(primary_rows, key=int)
        expected_cells = len(cohort_ids) * CELLS_PER_RECORD
        if len(cohort_ids) != 20 or expected_cells != 220:
            raise RuntimeError("verified primary cohort does not match the frozen 20-record/220-cell contract")
        manifest_counts = {
            "records_expected": len(cohort_ids),
            "records_completed": len(cohort_ids),
            "cells_expected": expected_cells,
            "cells_completed": expected_cells,
        }
        count_mismatches = {key: {"actual": manifest.get(key), "expected": value}
                            for key, value in manifest_counts.items()
                            if manifest.get(key) != value}
        if count_mismatches:
            raise RuntimeError(f"full-run manifest counts do not match the frozen cohort: {count_mismatches}")
        replay_summaries, replayed_cells = replay_saved_records(
            run_root, manifest.get("records", []), cohort_ids, expected_cells,
            primary_rows, evidence, inputs, protocol, audit, "replay")
        rollup = label_rollup_scope(
            build_animal_rollups(replay_summaries, list(primary_rows.values())),
            "full", cohort_ids, replayed_cells)
        rollup_path = manifest.get("rollup_path")
        if rollup_path != "animal_rollups.json":
            raise RuntimeError("full-run manifest does not bind the expected animal rollup")
        stored_rollup = json.loads((run_root / rollup_path).read_text(encoding="utf-8"))
        compare_json_numeric(stored_rollup, jsonable(rollup), audit, "replay.animal_rollups")
        result = {
            "schema": "toyoshima_e5_replay_v1",
            "status": "FAILED" if audit.failures else "RECOMPUTED_WITHOUT_REFITTING",
            "records": len(replay_summaries),
            "cells": replayed_cells,
            "expected_records": len(cohort_ids),
            "expected_cells": expected_cells,
            "target_fit_calls": 0,
            "failures": audit.failures,
            "checks": audit.checks,
            "maxima": audit.maxima,
            "unsupported_matching_nan_counts": audit.unsupported_counts,
            "freeze_manifest_sha256": current_freeze_sha256,
            "run_manifest_freeze_manifest_sha256": run_freeze_sha256,
            "input_archive_sha256": input_index["archive_sha256"],
            "evidence_archive_sha256": old_run_manifest["run"]["archive_sha256"],
            "parent_freeze_hash_matches": parent_freeze_hash_matches,
        }
        output = unique_report_path("replay")
        write_json(output, result)
        return {"report_path": output.relative_to(ROOT).as_posix(), "report": result}
    finally:
        evidence.close()
        inputs.close()



def command_preflight() -> dict[str, Any]:
    report = run_preflight()
    path = unique_report_path("preflight")
    write_json(path, report)
    return {"report_path": path.relative_to(ROOT).as_posix(), "report": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("freeze")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--go", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--go", action="store_true")
    replay = sub.add_parser("recompute")
    replay.add_argument("run_root", type=Path)
    replay.add_argument("--go", action="store_true")
    args = parser.parse_args()
    if args.command == "preflight":
        result = command_preflight()
    elif args.command == "freeze":
        result = create_freeze()
    elif args.command == "smoke":
        result = run_experiment("smoke", args.go)
    elif args.command == "run":
        result = run_experiment("full", args.go)
    else:
        result = recompute_run(args.run_root, args.go)
    print(json.dumps(jsonable(result), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

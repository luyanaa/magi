"""Independent metadata preflight and gated read-only signal loader."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from experiments.toyoshima_state_sufficiency.audit.dependency_integrity import (
    IntegrityReport,
    verify_pinned_inputs,
)
from experiments.toyoshima_state_sufficiency.audit.independent_metadata import (
    MetadataAuditReport,
    RecordAudit,
    audit_source_plan,
    metadata_census,
)
from experiments.toyoshima_state_sufficiency.audit.reference_pipeline import (
    RecordSpec,
    ReferencePipelineResult,
    run_reference_pipeline,
)

ROOT = Path(__file__).resolve().parents[3]
STUDY = "experiments/toyoshima_state_sufficiency"
PROTOCOL_SHA256 = "d026ab4f8ebd4936ff1031d59c8661d62811d7b75dc4af3c5d3db32c548f8917"
CANONICAL_PINS = {
    "CARD.zh-CN.md": "f7b96d1ba6f21eae412f81ed171f2beca493e02e02df951b2ccf2b7f10ba9a6d",
    "protocol.json": PROTOCOL_SHA256,
    "source_plan.json": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
}
PRODUCER_CODE_PINS = {
    "experiments/toyoshima_state_sufficiency/state_core.py": "892274332729801a439d23d368ec9eff921a8f0d3724db855bcdecdd685ddb4a",
    "experiments/toyoshima_state_sufficiency/runner.py": "7f6dd9254c283ca840445116bf08124d77fb56fbb4b3210165c234c7ef868a3a",
    "experiments/toyoshima_state_sufficiency/result_schema.json": "1b0eb2b06053756051c43cb566c745b4b3761aa71d1429ab4f5125c2b23370f3",
    "experiments/toyoshima_state_sufficiency/test_state_sufficiency.py": "a15a08289bde567d27d14ed1943c925b6445fb023dba3087a651199d261d183f",
}
HELPER_REFERENCE_PINS = {
    "experiments/toyoshima_invariant_direction/run_experiment.py": "780583eea7ee746ffe6dff91ac2803d2076479ebfa2464aa0713497bcf234f36",
    "experiments/toyoshima_observable_state/pure_core.py": "771c725732123c0bfa0b1ce1649ba6a8fcab6a52ca0353ad4bbbfec5587a742f",
    "experiments/toyoshima_observable_state/produce.py": "191a50b93521dcf70f6493cf071d723f82ad88704f0653d9010cb0e598369cbf",
}


class PreExtractionError(RuntimeError):
    """Raised when pinned metadata, dependencies, or source headers disagree."""


@dataclass(frozen=True)
class AuditBundle:
    root: Path
    protocol: Mapping[str, Any]
    source_plan: Mapping[str, Any]
    window_plan: Mapping[str, Any]
    metadata: MetadataAuditReport
    integrity: IntegrityReport
    signal_headers: Mapping[str, Mapping[str, Any]]
    producer_code_hashes: Mapping[str, str]
    helper_reference_hashes: Mapping[str, str]
    records: tuple[RecordSpec, ...]
    label_rows: Mapping[str, Mapping[str, int]]

    def metadata_receipt(self) -> dict[str, Any]:
        return {
            "status": self.metadata.status,
            "scope": self.metadata.scope,
            "metadata_census": metadata_census(self.metadata),
            "dependency_integrity": self.integrity.to_dict(),
            "signal_headers": {key: dict(value) for key, value in self.signal_headers.items()},
            "producer_code_hashes": dict(self.producer_code_hashes),
            "helper_reference_hashes": dict(self.helper_reference_hashes),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "signal_values_read": False,
            "features_extracted": False,
            "outcomes_scored": False,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreExtractionError(f"cannot read JSON metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PreExtractionError(f"expected JSON object: {path}")
    return value


def _resolve_root(root: str | Path | None) -> Path:
    resolved = ROOT if root is None else Path(root).resolve()
    if not (resolved / STUDY / "protocol.json").is_file():
        raise PreExtractionError(f"not a repository root for this study: {resolved}")
    return resolved

def _verify_canonical_pins(root: Path) -> None:
    failures: list[str] = []
    for filename, expected in CANONICAL_PINS.items():
        path = root / STUDY / filename
        if not path.is_file():
            failures.append(f"missing canonical artifact: {path}")
            continue
        actual = _sha256(path)
        if actual != expected:
            failures.append(f"canonical SHA mismatch {path}: expected {expected}, observed {actual}")
    if failures:
        raise PreExtractionError("canonical artifact pin verification failed:\n- " + "\n- ".join(failures))


def _verify_pinned_code(root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    failures: list[str] = []
    for relative, expected in PRODUCER_CODE_PINS.items():
        path = root / relative
        if not path.is_file():
            failures.append(f"missing producer code dependency: {relative}")
            continue
        actual = _sha256(path)
        observed[relative] = actual
        if actual != expected:
            failures.append(f"producer code SHA mismatch {relative}: expected {expected}, observed {actual}")
    if failures:
        raise PreExtractionError("producer code pin verification failed:\n- " + "\n- ".join(failures))
    return observed

def _verify_pinned_helpers(root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    failures: list[str] = []
    for relative, expected in HELPER_REFERENCE_PINS.items():
        path = root / relative
        if not path.is_file():
            failures.append(f"missing helper reference: {relative}")
            continue
        actual = _sha256(path)
        observed[relative] = actual
        if actual != expected:
            failures.append(f"helper SHA mismatch {relative}: expected {expected}, observed {actual}")
    if failures:
        raise PreExtractionError("helper reference verification failed:\n- " + "\n- ".join(failures))
    return observed


def _verify_signal_headers(
    root: Path, source_plan: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    headers: dict[str, dict[str, Any]] = {}
    for record in source_plan.get("records", []):
        record_id = str(record["sample_id"])
        path = (root / str(record["signal"]["path"])).resolve()
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise PreExtractionError(f"cannot inspect signal NPY header {path}: {exc}") from exc
        observed = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "array_nbytes": int(array.nbytes),
        }
        del array
        expected = {
            "shape": list(record["signal"]["shape"]),
            "dtype": str(record["signal"]["dtype"]),
            "array_nbytes": int(record["signal"]["array_nbytes"]),
        }
        if observed != expected:
            raise PreExtractionError(
                f"signal header mismatch for record {record_id}: observed={observed!r}, expected={expected!r}"
            )
        headers[record_id] = observed
    return headers


def audit_metadata_inputs(root: str | Path | None = None) -> AuditBundle:
    """Check pinned raw dependencies, literal IDs, geometry, and producer pins only."""
    repository = _resolve_root(root)
    protocol_path = repository / STUDY / "protocol.json"
    plan_path = repository / STUDY / "source_plan.json"
    protocol = _read_json(protocol_path)
    source_plan = _read_json(plan_path)
    _verify_canonical_pins(repository)
    integrity = verify_pinned_inputs(
        plan_path,
        protocol_path,
        expected_protocol_sha256=PROTOCOL_SHA256,
    )
    if not integrity.passed:
        raise PreExtractionError(
            "declared dependency path/hash verification failed: "
            f"missing={integrity.missing_files!r}, mismatched={integrity.mismatched_files!r}"
        )

    signal_headers = _verify_signal_headers(repository, source_plan)

    dependency = source_plan.get("dependencies", {}).get("window_plan", {})
    window_path = repository / str(dependency.get("path", ""))
    if not window_path.is_file():
        raise PreExtractionError(f"window plan is missing: {window_path}")
    window_plan = _read_json(window_path)
    records = source_plan.get("records")
    if not isinstance(records, list) or not records:
        raise PreExtractionError("source plan records must be a nonempty array")
    labels_dir = (repository / str(records[0]["labels"]["path"])).resolve().parent
    metadata = audit_source_plan(source_plan, window_plan, protocol, labels_dir)

    record_audits = {record.sample_id: record for record in metadata.records}
    specs: list[RecordSpec] = []
    label_rows: dict[str, dict[str, int]] = {}
    for planned in records:
        record_id = str(planned["sample_id"])
        audited: RecordAudit = record_audits[record_id]
        geometry = audited.geometry
        specs.append(
            RecordSpec(
                record_id=record_id,
                animal=audited.animal,
                an=audited.anesthesia,
                frames=geometry.frames,
                first_frame=geometry.first_frame,
                half_period_frames=geometry.half_period_frames,
            )
        )
        label_rows[record_id] = {
            row.label: int(row.line_1based) - 1
            for row in audited.primary_label_rows
            if row.status == "present" and row.line_1based is not None
        }
    producer_hashes = _verify_pinned_code(repository)
    helper_hashes = _verify_pinned_helpers(repository)
    return AuditBundle(
        root=repository,
        protocol=protocol,
        source_plan=source_plan,
        window_plan=window_plan,
        metadata=metadata,
        integrity=integrity,
        signal_headers=signal_headers,
        producer_code_hashes=producer_hashes,
        helper_reference_hashes=helper_hashes,
        records=tuple(specs),
        label_rows=label_rows,
    )


def load_signal_arrays(
    bundle: AuditBundle, *, reviewed_go: bool = False
) -> dict[str, np.ndarray]:
    """Open configured arrays read-only only after an explicit Main GO."""
    if not reviewed_go:
        raise PreExtractionError("signal arrays require explicit reviewed_go=True")
    traces: dict[str, np.ndarray] = {}
    records_by_id = {str(row["sample_id"]): row for row in bundle.source_plan["records"]}
    for record in bundle.records:
        planned = records_by_id[record.record_id]
        path = (bundle.root / str(planned["signal"]["path"])).resolve()
        try:
            trace = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise PreExtractionError(f"cannot open configured signal array {path}: {exc}") from exc
        expected_shape = tuple(int(value) for value in planned["signal"]["shape"])
        if trace.dtype != np.dtype(np.float32) or trace.shape != expected_shape:
            raise PreExtractionError(
                f"signal header changed for record {record.record_id}: "
                f"dtype={trace.dtype}, shape={trace.shape}, expected float32 {expected_shape}"
            )
        if trace.shape[1] != record.frames:
            raise PreExtractionError(f"signal frame count disagrees with geometry for record {record.record_id}")
        traces[record.record_id] = trace
    return traces


def run_independent_reference(
    bundle: AuditBundle, *, reviewed_go: bool = False
) -> ReferencePipelineResult:
    """Load configured arrays and independently produce reference rows after GO."""
    traces = load_signal_arrays(bundle, reviewed_go=reviewed_go)
    labels = tuple(bundle.protocol["data_and_unit_contract"]["primary_literal_labels"])
    return run_reference_pipeline(bundle.records, traces, bundle.label_rows, labels)

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROUND_ROOT = Path(__file__).resolve().parent
DESIGN_ROOT = ROOT / "experiments" / "toyoshima_conditional_history_ch1_design"
PROTOCOL_PATH = DESIGN_ROOT / "protocol.json"
B1_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_round"
CAL_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_calibration_round"
CAL_DESIGN_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_calibration_design"
DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
for _root in (str(B1_ROOT), str(CAL_ROOT)):
    if _root not in sys.path:
        sys.path.insert(0, _root)
import calibration_core as cal_core  # type: ignore[import-not-found]
import data as b1_data  # type: ignore[import-not-found]
import kernel_core as b1_core  # type: ignore[import-not-found]
import pipeline as b1_pipeline  # type: ignore[import-not-found]
import ch1_pipeline

PROTOCOL_SHA256 = "af76e1fb4d2c1d1899209703e208e08345f09da5df554c9098c176c9c0d7ab8d"
CAL_DGM_PROTOCOL_SHA256 = "8f776874712f5b3ee112a1562bca879c11e2300a6251fd635bc369fe091275dd"
B1_MODEL_PROTOCOL_SHA256 = "dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620"
DEPENDENCY_SHA256 = {
    "experiments/toyoshima_state_kernel_b1_round/kernel_core.py": "8381b79f7f039d889ecc8a035833adef2cb16f92db7aa566801a3b6530046922",
    "experiments/toyoshima_state_kernel_b1_round/pipeline.py": "0e402b41f538dfc850578e7516384d2167dda5d77e0f6d3b87384299a18b3640",
    "experiments/toyoshima_state_kernel_b1_calibration_round/calibration_core.py": "398003667c00da3bb0f4e41b5e65494d63edbee1a7caef9b36e725bfe7fa4b94",
    "experiments/toyoshima_state_kernel_b1_calibration_design/protocol.json": CAL_DGM_PROTOCOL_SHA256,
    "experiments/toyoshima_state_kernel_b1_design/model_protocol.json": B1_MODEL_PROTOCOL_SHA256,
}
SOURCE_FILES = (
    "experiments/toyoshima_conditional_history_ch1_round/ch1_pipeline.py",
    "experiments/toyoshima_conditional_history_ch1_round/runner.py",
    "experiments/toyoshima_conditional_history_ch1_round/tests/test_ch1_boundaries.py",
)
PREFLIGHT_AUTH_SCHEMA = "omp.toyoshima.conditional_history_ch1_preflight_execution_authorization.v1"
REAL_AUTH_SCHEMA = "omp.toyoshima.conditional_history_ch1_real_execution_authorization.v1"


class RunnerFailure(RuntimeError):
    def __init__(self, message: str, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def strict_json_load(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes(), parse_constant=_reject_constant)
    except Exception as error:
        raise RunnerFailure(f"cannot read strict JSON {path}: {error}", "invalid_json") from error


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise RunnerFailure("non-finite value cannot be serialized", "nonfinite_artifact")
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def implementation_source_sha256() -> str:
    files: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = ROOT / relative
        if not path.is_file():
            raise RunnerFailure(f"implementation source file is missing: {relative}", "source_file_missing")
        files[relative] = sha256_file(path)
    return canonical_sha256(files)


def _require_round_file(path: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROUND_ROOT.resolve())
    except ValueError as error:
        raise RunnerFailure(f"{label} must be inside the new CH1 round root", "artifact_scope_mismatch") from error
    if not resolved.is_file():
        raise RunnerFailure(f"{label} is missing: {resolved}", "artifact_missing")
    return resolved




def _write_json_create_only(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    try:
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise RunnerFailure(f"create-only artifact already exists: {path}", "artifact_collision") from error


def _write_json_replace(path: Path, payload: Any) -> None:
    raw = json.dumps(json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_npz_create_only(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            np.savez_compressed(handle, **{key: np.asarray(value) for key, value in arrays.items()})
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise RunnerFailure(f"create-only score archive already exists: {path}", "artifact_collision") from error


def _new_id(prefix: str, source_sha: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{prefix}_{stamp}_{source_sha[:10]}"


def _load_protocol() -> tuple[dict[str, Any], str]:
    raw = PROTOCOL_PATH.read_bytes()
    digest = sha256_bytes(raw)
    if digest != PROTOCOL_SHA256:
        raise RunnerFailure("frozen CH1 protocol SHA-256 changed", "protocol_identity_mismatch", {"expected": PROTOCOL_SHA256, "observed": digest})
    protocol = json.loads(raw, parse_constant=_reject_constant)
    if protocol.get("protocol_id") != "CH-1" or protocol.get("status", {}).get("design") != "frozen_before_ch1_execution":
        raise RunnerFailure("CH1 protocol identity or frozen status is invalid", "protocol_contract_error")
    if protocol.get("permissions", {}).get("real_data_decode_authorized") is not False or protocol.get("permissions", {}).get("training_authorized") is not False:
        raise RunnerFailure("design-only protocol must not grant real decode or training", "permission_contract_error")
    return protocol, digest


def _load_frozen_protocols(protocol: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    expected_docs = protocol["source_documents"]
    cal_path = (DESIGN_ROOT / str(expected_docs["synthetic_control_protocol"])).resolve()
    b1_path = (DESIGN_ROOT / str(expected_docs["frozen_b1_model_protocol"])).resolve()
    cal_raw = cal_path.read_bytes()
    b1_raw = b1_path.read_bytes()
    cal_digest = sha256_bytes(cal_raw)
    b1_digest = sha256_bytes(b1_raw)
    if cal_digest != CAL_DGM_PROTOCOL_SHA256 or b1_digest != B1_MODEL_PROTOCOL_SHA256:
        raise RunnerFailure("frozen read-only source protocol identity changed", "source_identity_mismatch", {"cal_dgm": cal_digest, "b1_model": b1_digest})
    cal_protocol = json.loads(cal_raw, parse_constant=_reject_constant)
    b1_protocol, b1_protocol_digest, _ = b1_data.read_model_protocol()
    if b1_protocol_digest != b1_digest:
        raise RunnerFailure("B1 data module parsed a different model protocol", "source_identity_mismatch")
    source_pin = cal_protocol["read_only_sources"]["b1_model_protocol"]
    if source_pin["sha256"] != b1_digest:
        raise RunnerFailure("CAL synthetic DGM protocol no longer pins the B1 model protocol", "source_identity_mismatch")
    if Path(b1_data.DATA_ROOT).resolve() != DATA_ROOT.resolve():
        raise RunnerFailure("processed B1 source root differs from CH1 allowlist", "source_root_mismatch")
    return cal_protocol, b1_protocol, {"cal_dgm_protocol_sha256": cal_digest, "b1_model_protocol_sha256": b1_digest}


def _assert_frozen_dependency_hashes() -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in DEPENDENCY_SHA256.items():
        path = ROOT / relative
        if not path.is_file():
            raise RunnerFailure(f"pinned read-only dependency is missing: {relative}", "source_file_missing")
        digest = sha256_file(path)
        observed[relative] = digest
        if digest != expected:
            raise RunnerFailure(f"pinned read-only dependency changed: {relative}", "source_identity_mismatch", {"expected": expected, "observed": digest})
    expected_modules = (
        (b1_data, B1_ROOT / "data.py", "B1 data source module"),
        (b1_core, B1_ROOT / "kernel_core.py", "B1 GMM core"),
        (b1_pipeline, B1_ROOT / "pipeline.py", "B1 pipeline primitives"),
        (cal_core, CAL_ROOT / "calibration_core.py", "CAL synthetic DGM module"),
        (ch1_pipeline, ROUND_ROOT / "ch1_pipeline.py", "CH1 implementation module"),
        (ch1_pipeline.b1_core, B1_ROOT / "kernel_core.py", "CH1 GMM dependency"),
        (ch1_pipeline.b1_pipeline, B1_ROOT / "pipeline.py", "CH1 primitive dependency"),
        (ch1_pipeline.cal_core, CAL_ROOT / "calibration_core.py", "CH1 synthetic DGM dependency"),
    )
    for module, expected_path, label in expected_modules:
        if module.__file__ is None or Path(module.__file__).resolve() != expected_path.resolve():
            raise RunnerFailure(f"imported {label} differs from its pinned source path", "import_identity_mismatch")
    return observed


def _npy_header(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            elif version == (3, 0):
                shape, fortran, dtype = np.lib.format._read_array_header(handle, version, max_header_size=10000)
            else:
                raise RunnerFailure(f"unsupported NPY header version in {path.name}", "npy_header_failure")
    except RunnerFailure:
        raise
    except Exception as error:
        raise RunnerFailure(f"cannot read NPY header for {path.name}: {error}", "npy_header_failure") from error
    dimensions = [int(value) for value in shape]
    if dtype.hasobject or any(value < 0 for value in dimensions):
        raise RunnerFailure(f"unsafe NPY header for {path.name}", "npy_header_failure")
    return {"shape": dimensions, "dtype": str(dtype), "fortran_order": bool(fortran), "version": list(version)}


def _file_identity(path: Path, name: str) -> dict[str, Any]:
    if not path.is_file():
        raise RunnerFailure(f"required source file is missing: {path}", "source_file_missing")
    return {
        "path": path.relative_to(ROOT.parent).as_posix(),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "role": name,
    }


def _allowed_data_paths(record_id: str) -> dict[str, Path]:
    if record_id not in ("4", "6"):
        raise RunnerFailure("record id is outside the frozen CH1 data scope", "data_scope_failure", {"record": record_id})
    paths = {
        "signal": DATA_ROOT / "calcium" / f"{record_id}.npy",
        "labels": DATA_ROOT / "calcium_ids" / f"{record_id}.txt",
        "stimulus": DATA_ROOT / "stimulus" / f"{record_id}.npy",
        "trials": DATA_ROOT / "stimulus_trials" / f"{record_id}.json",
        "manifest": DATA_ROOT / "manifest.csv",
    }
    root = DATA_ROOT.resolve()
    for path in paths.values():
        resolved = path.resolve()
        if root not in resolved.parents:
            raise RunnerFailure(f"data path escaped the CH1 source allowlist: {path}", "source_root_mismatch")
    return paths


def _manifest_row(manifest_path: Path, record_id: str) -> dict[str, str]:
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if str(row.get("sample_id")) == record_id]
    if len(rows) != 1:
        raise RunnerFailure(f"manifest must contain exactly one sample_id={record_id}", "manifest_mismatch")
    return rows[0]


def _inspect_data_sources(protocol: Mapping[str, Any], b1_protocol: Mapping[str, Any], *, load_stimuli: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    identities: dict[str, Any] = {}
    stimuli: dict[str, np.ndarray] = {}
    manifest_path = DATA_ROOT / "manifest.csv"
    manifest_identity = _file_identity(manifest_path, "record manifest")
    for record_id in ("4", "6"):
        expected = protocol["data_contract"]["record_metadata"][record_id]
        b1_record = b1_protocol["records"][record_id]
        for field, value in (("channels", int(expected["channels"])), ("frames", int(expected["frames"]))):
            if int(b1_record[field]) != value:
                raise RunnerFailure(f"CH1 and B1 protocol metadata differ for record {record_id}/{field}", "protocol_contract_error")
        if b1_record["cycle_edges_frame"] != expected["cycle_edges_frame"]:
            raise RunnerFailure(f"CH1 and B1 cycle edges differ for record {record_id}", "protocol_contract_error")
        if float(b1_record["analysis_phase_first_frame_rounded"]) != float(expected["phase_first_frame_rounded"]):
            raise RunnerFailure(f"CH1 and B1 first phase fields differ for record {record_id}", "protocol_contract_error")
        if float(b1_record["analysis_phase_half_period_frames_rounded"]) != float(expected["phase_half_period_frames_rounded"]):
            raise RunnerFailure(f"CH1 and B1 phase period fields differ for record {record_id}", "protocol_contract_error")

        paths = _allowed_data_paths(record_id)
        files = {name: _file_identity(path, name) for name, path in paths.items()}
        signal_header = _npy_header(paths["signal"])
        stimulus_header = _npy_header(paths["stimulus"])
        expected_signal_shape = [int(expected["channels"]), int(expected["frames"])]
        if signal_header["shape"] != expected_signal_shape or signal_header["dtype"] != "float32":
            raise RunnerFailure(f"record {record_id} processed calcium header differs from CH1 protocol", "signal_header_mismatch", {"observed": signal_header})
        if stimulus_header["shape"] != [1, int(expected["frames"])] or stimulus_header["dtype"] != "float32":
            raise RunnerFailure(f"record {record_id} stored stimulus header differs from CH1 protocol", "stimulus_header_mismatch", {"observed": stimulus_header})
        labels = paths["labels"].read_text(encoding="utf-8").splitlines()
        if len(labels) != int(expected["channels"]) or any(not label.strip() for label in labels) or len(set(labels)) != len(labels):
            raise RunnerFailure(f"record {record_id} literal channel label order is invalid", "channel_label_mismatch")
        trials = json.loads(paths["trials"].read_bytes(), parse_constant=_reject_constant)
        if not isinstance(trials, list) or not all(isinstance(item, list) and len(item) == 2 for item in trials):
            raise RunnerFailure(f"record {record_id} trial metadata has invalid structure", "trial_metadata_mismatch")
        row = _manifest_row(paths["manifest"], record_id)
        if row.get("origin") != "cleandata_smoothened2" or row.get("condition") != "salt" or int(row.get("frames", "-1")) != int(expected["frames"]):
            raise RunnerFailure(f"record {record_id} manifest origin/condition/frame count differs", "manifest_mismatch", {"row": row})
        if Decimal(row["rate_hz"]) != Decimal(str(b1_record["rate_hz_exact"])):
            raise RunnerFailure(f"record {record_id} exact rate differs from frozen B1 metadata", "manifest_mismatch")
        if Decimal(row["stimulus_first_frame"]) != Decimal(str(expected["phase_first_frame_rounded"])):
            raise RunnerFailure(f"record {record_id} rounded first phase differs from manifest", "manifest_mismatch")
        if Decimal(row["stimulus_period_frames"]) != Decimal(str(expected["phase_half_period_frames_rounded"])):
            raise RunnerFailure(f"record {record_id} rounded half-period differs from manifest", "manifest_mismatch")

        if load_stimuli:
            if sha256_file(paths["stimulus"]) != files["stimulus"]["sha256"]:
                raise RunnerFailure(f"record {record_id} stored stimulus changed before load", "source_identity_mismatch")
            stored = np.load(paths["stimulus"], allow_pickle=False)
            if stored.shape != (1, int(expected["frames"])) or stored.dtype != np.dtype("float32"):
                raise RunnerFailure(f"record {record_id} stored stimulus changed after header preflight", "stimulus_header_mismatch")
            values = np.asarray(stored[0], dtype=np.float64)
            del stored
            if values.shape != (int(expected["frames"]),) or not np.isfinite(values).all():
                raise RunnerFailure(f"record {record_id} stored stimulus values are invalid", "nonfinite_input")
            stimuli[record_id] = values
        identities[record_id] = {
            "files": files,
            "signal_header_only": signal_header,
            "stimulus_header": stimulus_header,
            "literal_channel_count": len(labels),
            "literal_channel_labels_sha256": files["labels"]["sha256"],
            "manifest_record": {key: row[key] for key in ("sample_id", "subject", "session", "origin", "condition", "rate_hz", "dt_s", "stimulus_first_frame", "stimulus_period_frames", "frames")},
            "trial_interval_count": len(trials),
            "trial_metadata_decoded": True,
            "neural_payload_decoded": False,
        }
    return {"manifest": manifest_identity, "records": identities}, stimuli


def _load_templates(cal_protocol: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    templates = cal_core.load_templates(cal_protocol)
    expected_templates = {"6_1": ("6", 1), "6_2": ("6", 2), "4_1": ("4", 1), "4_2": ("4", 2)}
    metadata = []
    for label in ("6_1", "6_2", "4_1", "4_2"):
        template = templates[label]
        expected_record, expected_fold = expected_templates[label]
        if template.record_id != expected_record or template.outer_fold != expected_fold:
            raise RunnerFailure(f"synthetic source template {label} crosses record/fold identity", "template_scope_mismatch")
        if np.linalg.matrix_rank(template.observer_L) != 3 or not template.spectral_radius < 1.0:
            raise RunnerFailure(f"synthetic source template {label} fails observer/stability checks", "template_contract_error")
        metadata.append({
            "template_id": label,
            "record": template.record_id,
            "outer_fold": template.outer_fold,
            "source_path": template.source_path,
            "source_sha256": template.source_sha256,
            "source_temperature": float(template.source_temperature),
            "observer_rank": int(np.linalg.matrix_rank(template.observer_L)),
            "spectral_radius": float(template.spectral_radius),
            "latent_source_coordinates": "matched saved state_h chart coordinates; synthetic teacher parameters only",
        })
    return templates, metadata


def _preflight_source_bundle(protocol: Mapping[str, Any], *, load_stimuli: bool) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    dependency_hashes = _assert_frozen_dependency_hashes()
    cal_protocol, b1_protocol, protocol_sources = _load_frozen_protocols(protocol)
    data_identity, stimuli = _inspect_data_sources(protocol, b1_protocol, load_stimuli=load_stimuli)
    templates, template_metadata = _load_templates(cal_protocol)
    identity = {
        "ch1_protocol_sha256": PROTOCOL_SHA256,
        "read_only_protocols": protocol_sources,
        "dependencies": dependency_hashes,
        "data": data_identity,
        "synthetic_templates": template_metadata,
    }
    return identity, stimuli, cal_protocol, {"templates": templates, "b1_protocol": b1_protocol}


def _fixture_scope(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    fixtures = protocol["verification_preflight"]["fixtures"]
    expected = [
        {"profile": "verification", "dgm_id": "sourceVAR2", "record": 6, "outer_fold": 1, "template": "6_1", "innovation": "K_AR095", "replicate": 0},
        {"profile": "verification", "dgm_id": "matched_lambda0p5", "lambda": 0.5, "record": 4, "outer_fold": 2, "template": "4_2", "innovation": "K_I", "replicate": 0},
    ]
    if fixtures != expected or int(protocol["verification_preflight"]["maximum_complete_synthetic_dataset_fixtures"]) != 2:
        raise RunnerFailure("frozen CH1 fixture scope differs from the two approved datasets", "fixture_scope_mismatch")
    return expected


def _preflight_auth_payload(protocol_sha: str, implementation_sha: str, source_identity_sha: str, fixtures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema": PREFLIGHT_AUTH_SCHEMA,
        "scope_id": "CH1_IMPLEMENTATION_CHECKS_ONLY",
        "created_utc": utc_now(),
        "basis": "User instruction authorizes metadata-only preflight, deterministic oracle checks, and exactly the two named NONPRODUCTION fixtures; it explicitly withholds real Y decode, training, replay, and production authorization.",
        "protocol_sha256": protocol_sha,
        "implementation_source_sha256": implementation_sha,
        "source_identity_sha256": source_identity_sha,
        "authorized_fixture_scope": json_safe(fixtures),
        "metadata_only_source_preflight_authorized": True,
        "deterministic_oracle_checks_authorized": True,
        "synthetic_generation_authorized": True,
        "real_neural_payload_decode_authorized": False,
        "real_training_authorized": False,
        "production_authorized": False,
        "replay_authorized": False,
        "old_cal_authorization_reused": False,
        "additional_datasets_or_retries_authorized": False,
    }


def run_preflight() -> dict[str, Any]:
    protocol, protocol_sha = _load_protocol()
    implementation_sha = implementation_source_sha256()
    fixture_scope = _fixture_scope(protocol)
    run_id = _new_id("preflight", implementation_sha)
    run_root = ROUND_ROOT / "preflight" / run_id
    try:
        run_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RunnerFailure(f"preflight output already exists: {run_root}", "artifact_collision") from error
    status_path = run_root / "status.json"
    _write_json_create_only(status_path, {"status": "running", "run_id": run_id, "created_utc": utc_now()})
    try:
        source_identity, stimuli, cal_protocol, loaded = _preflight_source_bundle(protocol, load_stimuli=True)
        del stimuli
        source_identity_sha = canonical_sha256(source_identity)
        auth = _preflight_auth_payload(protocol_sha, implementation_sha, source_identity_sha, fixture_scope)
        auth_path = run_root / "preflight_execution_authorization.json"
        _write_json_create_only(auth_path, auth)
        preflight = {
            "schema": "omp.toyoshima.conditional_history_ch1_preflight_v1",
            "status": "passed_metadata_only",
            "created_utc": utc_now(),
            "preflight_id": run_id,
            "protocol_sha256": protocol_sha,
            "implementation_source_sha256": implementation_sha,
            "source_identity_sha256": source_identity_sha,
            "source_identity": source_identity,
            "preflight_execution_authorization_path": auth_path.relative_to(ROOT).as_posix(),
            "preflight_execution_authorization_sha256": sha256_file(auth_path),
            "real_neural_payload_decoded": False,
            "real_pca_or_target_computed": False,
            "real_fit_started": False,
            "stored_stimulus_payload_loaded": True,
            "raw_CFP_YFP_or_new_data_used": False,
            "source_templates_loaded_as_synthetic_teacher_parameters_only": True,
            "synthetic_DGM_protocol_sha256": CAL_DGM_PROTOCOL_SHA256,
            "template_ids": sorted(loaded["templates"]),
            "fixture_scope": fixture_scope,
            "production_authorized": False,
        }
        preflight_path = run_root / "preflight.json"
        _write_json_create_only(preflight_path, preflight)
        _write_json_replace(status_path, {"status": "passed", "run_id": run_id, "preflight_path": preflight_path.relative_to(ROOT).as_posix(), "completed_utc": utc_now()})
        return {
            "status": "passed_metadata_only",
            "preflight_path": preflight_path.relative_to(ROOT).as_posix(),
            "preflight_execution_authorization_path": auth_path.relative_to(ROOT).as_posix(),
            "preflight_sha256": sha256_file(preflight_path),
            "preflight_execution_authorization_sha256": sha256_file(auth_path),
            "implementation_source_sha256": implementation_sha,
            "protocol_sha256": protocol_sha,
            "real_neural_payload_decoded": False,
            "production_authorized": False,
        }
    except Exception as error:
        failure = _failure_payload(error)
        _write_json_create_only(run_root / "failure.json", failure)
        _write_json_replace(status_path, {"status": failure["status"], "run_id": run_id, "completed_utc": utc_now()})
        raise


def _failure_payload(error: Exception) -> dict[str, Any]:
    if isinstance(error, (RunnerFailure, ch1_pipeline.CH1Failure, b1_core.NumericalFailure)):
        status = str(error.status)
    else:
        status = "unexpected_exception"
    return {
        "status": status,
        "error_type": type(error).__name__,
        "error": str(error),
        "context": json_safe(getattr(error, "context", {})),
        "traceback": traceback.format_exc(),
    }


def _load_preflight(path: Path, protocol: Mapping[str, Any], implementation_sha: str) -> tuple[dict[str, Any], Path]:
    path = _require_round_file(path, "CH1 metadata preflight")
    preflight = strict_json_load(path)
    if preflight.get("schema") != "omp.toyoshima.conditional_history_ch1_preflight_v1" or preflight.get("status") != "passed_metadata_only":
        raise RunnerFailure("CH1 metadata preflight is missing or not passed", "preflight_not_passed")
    if preflight.get("protocol_sha256") != PROTOCOL_SHA256 or preflight.get("implementation_source_sha256") != implementation_sha:
        raise RunnerFailure("preflight is bound to another CH1 protocol or implementation", "receipt_binding_mismatch")
    if preflight.get("real_neural_payload_decoded") is not False or preflight.get("real_fit_started") is not False:
        raise RunnerFailure("preflight does not attest the real-Y boundary", "data_boundary_failure")
    auth_path = _require_round_file(
        ROOT / str(preflight["preflight_execution_authorization_path"]),
        "CH1 implementation preflight authorization",
    )
    auth = strict_json_load(auth_path)
    if auth.get("schema") != PREFLIGHT_AUTH_SCHEMA or auth.get("scope_id") != "CH1_IMPLEMENTATION_CHECKS_ONLY":
        raise RunnerFailure("implementation preflight receipt has an unknown scope", "preflight_authorization_failure")
    if auth.get("protocol_sha256") != PROTOCOL_SHA256 or auth.get("implementation_source_sha256") != implementation_sha:
        raise RunnerFailure("implementation preflight receipt is stale", "receipt_binding_mismatch")
    if auth.get("production_authorized") is not False or auth.get("real_training_authorized") is not False or auth.get("real_neural_payload_decode_authorized") is not False:
        raise RunnerFailure("preflight receipt cannot grant real-data execution", "preflight_authorization_failure")
    if sha256_file(auth_path) != preflight.get("preflight_execution_authorization_sha256"):
        raise RunnerFailure("preflight implementation receipt hash differs", "receipt_hash_mismatch")
    return preflight, auth_path


def _verify_source_identity(preflight: Mapping[str, Any], protocol: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    source_identity, stimuli, cal_protocol, loaded = _preflight_source_bundle(protocol, load_stimuli=True)
    observed = canonical_sha256(source_identity)
    if observed != preflight.get("source_identity_sha256"):
        raise RunnerFailure("source metadata or pinned template identity changed after preflight", "source_identity_mismatch", {"expected": preflight.get("source_identity_sha256"), "observed": observed})
    return source_identity, stimuli, cal_protocol, loaded


def _support_checks(protocol: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for record_id in ("4", "6"):
        record = protocol["data_contract"]["record_metadata"][record_id]
        edges = np.asarray(record["cycle_edges_frame"], dtype=np.int64)
        record_result: dict[str, Any] = {}
        expected = protocol["support"]["expected_origin_counts_by_stage"][record_id]
        expected_test_cycles = protocol["support"]["expected_test_cycle_origin_counts"][record_id]
        for outer_fold in (1, 2):
            fold = protocol["folds"][f"outer_{outer_fold}"]
            ranges = {
                "inner": (fold["inner_fit_cycles"], fold["inner_calibration_cycles"], fold["inner_validation_cycles"]),
                "final": (fold["final_fit_cycles"], fold["final_calibration_cycles"], fold["test_cycles"]),
            }
            folded: dict[str, Any] = {}
            for stage_name, stage_ranges in ranges.items():
                origins = [ch1_pipeline.origins_for_cycle_range(edges, item) for item in stage_ranges]
                counts = [int(row.size) for row in origins]
                labels = ("inner_fit", "inner_calibration", "inner_validation") if stage_name == "inner" else ("final_fit", "final_calibration", "test")
                count_map = dict(zip(labels, counts, strict=True))
                if count_map != {key: int(value) for key, value in expected[f"outer_{outer_fold}"].items() if key in count_map}:
                    raise RunnerFailure(f"CH1 {stage_name} support count differs from frozen protocol", "support_mismatch", {"record": record_id, "fold": outer_fold, "observed": count_map})
                for cycle_range, rows in zip(stage_ranges, origins, strict=True):
                    start, stop = int(cycle_range[0]), int(cycle_range[1])
                    if rows.size and (int(rows.min()) < max(int(edges[start]), 58) or int(rows.max()) >= int(edges[stop]) - 29):
                        raise RunnerFailure("enumerated CH1 origin violates endpoint contract", "support_mismatch")
                    if rows.size and (np.any(rows + 29 >= int(edges[stop])) or np.any(rows < 58)):
                        raise RunnerFailure("CH1 target/history support crosses a frame block", "support_mismatch")
                folded[stage_name] = {"counts": count_map, "origin_rule": "max(edge[start],58) <= u < edge[stop]-29"}
            test_range = fold["test_cycles"]
            test_origins = ch1_pipeline.origins_for_cycle_range(edges, test_range)
            test_cycles = ch1_pipeline.origin_cycle_ids(test_origins, edges)
            per_cycle = [int(np.count_nonzero(test_cycles == cycle)) for cycle in range(*test_range)]
            if per_cycle != [int(value) for value in expected_test_cycles[f"outer_{outer_fold}"]]:
                raise RunnerFailure("CH1 test cycle origin counts differ from frozen protocol", "support_mismatch", {"record": record_id, "fold": outer_fold, "observed": per_cycle})
            folded["test_cycle_origin_counts"] = per_cycle
            folded["inner_final_origin_lists_are_independently_enumerated"] = True
            record_result[str(outer_fold)] = folded
        result[record_id] = record_result
    return {"status": "passed", "records": result}




def run_verify(preflight_path: Path) -> dict[str, Any]:
    protocol, protocol_sha = _load_protocol()
    implementation_sha = implementation_source_sha256()
    preflight, _preflight_auth_path = _load_preflight(preflight_path, protocol, implementation_sha)
    verify_id = _new_id("verify", implementation_sha)
    verify_root = ROUND_ROOT / "verification" / verify_id
    verify_root.mkdir(parents=True, exist_ok=False)
    status_path = verify_root / "status.json"
    _write_json_create_only(status_path, {"status": "running", "verification_id": verify_id, "started_utc": utc_now()})
    try:
        current_identity, _stimuli, cal_protocol, loaded = _verify_source_identity(preflight, protocol)
        oracle = ch1_pipeline.deterministic_oracle_checks(protocol, loaded["templates"])
        support = _support_checks(protocol)
        expected = protocol["synthetic_controls"]["matchedResidualLag3"]["oracle_delta_CH_by_lambda"]
        if oracle["expected_delta_lambda0"] != float(expected["0.0"]):
            raise RunnerFailure("lambda=0 oracle differs from frozen CH1 protocol", "oracle_identity_failure")
        if abs(oracle["expected_delta_lambda0p5"] - float(expected["0.5"])) > 1e-14:
            raise RunnerFailure("lambda=.5 oracle differs from frozen CH1 protocol", "oracle_identity_failure")
        proof = {
            "schema": "omp.toyoshima.conditional_history_ch1_deterministic_proof_v1",
            "status": "passed",
            "verification_id": verify_id,
            "created_utc": utc_now(),
            "protocol_sha256": protocol_sha,
            "implementation_source_sha256": implementation_sha,
            "preflight_sha256": sha256_file(preflight_path),
            "preflight_execution_authorization_sha256": preflight["preflight_execution_authorization_sha256"],
            "source_identity_sha256": canonical_sha256(current_identity),
            "source_identity": current_identity,
            "oracle_checks": oracle,
            "support_checks": support,
            "template_ids": sorted(loaded["templates"]),
            "calibration_DGM_protocol_sha256": sha256_file(CAL_DESIGN_ROOT / "protocol.json"),
            "real_neural_payload_decoded": False,
            "real_pca_or_target_computed": False,
            "synthetic_trajectory_generated": False,
            "production_authorized": False,
        }
        proof_path = verify_root / "deterministic_proof.json"
        _write_json_create_only(proof_path, proof)
        receipt = {
            "schema": "omp.toyoshima.conditional_history_ch1_phase1_verification_v1",
            "status": "passed",
            "verification_id": verify_id,
            "deterministic_proof_path": proof_path.relative_to(ROOT).as_posix(),
            "deterministic_proof_sha256": sha256_file(proof_path),
            "protocol_sha256": protocol_sha,
            "implementation_source_sha256": implementation_sha,
            "preflight_path": preflight_path.resolve().relative_to(ROOT).as_posix(),
            "preflight_sha256": sha256_file(preflight_path),
            "preflight_execution_authorization_sha256": preflight["preflight_execution_authorization_sha256"],
            "source_identity_sha256": proof["source_identity_sha256"],
            "real_neural_payload_decoded": False,
            "synthetic_trajectory_generated": False,
            "fixtures_run": False,
            "production_authorized": False,
            "created_utc": utc_now(),
        }
        receipt_path = verify_root / "verification_receipt.json"
        _write_json_create_only(receipt_path, receipt)
        _write_json_replace(status_path, {"status": "passed", "verification_id": verify_id, "receipt_path": receipt_path.relative_to(ROOT).as_posix(), "completed_utc": utc_now()})
        return {
            "status": "passed",
            "verification_receipt_path": receipt_path.relative_to(ROOT).as_posix(),
            "verification_receipt_sha256": sha256_file(receipt_path),
            "proof_path": proof_path.relative_to(ROOT).as_posix(),
            "protocol_sha256": protocol_sha,
            "implementation_source_sha256": implementation_sha,
            "real_neural_payload_decoded": False,
            "synthetic_trajectory_generated": False,
        }
    except Exception as error:
        failure = _failure_payload(error)
        _write_json_create_only(verify_root / "failure.json", failure)
        _write_json_replace(status_path, {"status": failure["status"], "verification_id": verify_id, "completed_utc": utc_now()})
        raise


def _load_verification(path: Path, preflight_path: Path, preflight: Mapping[str, Any], implementation_sha: str) -> dict[str, Any]:
    path = _require_round_file(path, "CH1 phase-1 verification receipt")
    preflight_path = _require_round_file(preflight_path, "CH1 metadata preflight")
    receipt = strict_json_load(path)
    if receipt.get("schema") != "omp.toyoshima.conditional_history_ch1_phase1_verification_v1" or receipt.get("status") != "passed":
        raise RunnerFailure("CH1 phase-1 verification receipt is missing or not passed", "verification_not_passed")
    if receipt.get("protocol_sha256") != PROTOCOL_SHA256 or receipt.get("implementation_source_sha256") != implementation_sha:
        raise RunnerFailure("verification receipt is bound to another protocol or source", "receipt_binding_mismatch")
    if (
        receipt.get("real_neural_payload_decoded") is not False
        or receipt.get("synthetic_trajectory_generated") is not False
        or receipt.get("fixtures_run") is not False
        or receipt.get("production_authorized") is not False
    ):
        raise RunnerFailure("phase-1 receipt is not a deterministic-only CH1 proof", "verification_not_passed")
    if (
        receipt.get("preflight_path") != preflight_path.resolve().relative_to(ROOT).as_posix()
        or receipt.get("preflight_sha256") != sha256_file(preflight_path)
        or receipt.get("preflight_execution_authorization_sha256") != preflight.get("preflight_execution_authorization_sha256")
        or receipt.get("source_identity_sha256") != preflight.get("source_identity_sha256")
    ):
        raise RunnerFailure("verification receipt is bound to another preflight/source identity", "receipt_binding_mismatch")
    proof_path = _require_round_file(ROOT / str(receipt["deterministic_proof_path"]), "CH1 deterministic proof")
    proof = strict_json_load(proof_path)
    if (
        proof.get("schema") != "omp.toyoshima.conditional_history_ch1_deterministic_proof_v1"
        or proof.get("status") != "passed"
        or proof.get("protocol_sha256") != PROTOCOL_SHA256
        or proof.get("implementation_source_sha256") != implementation_sha
        or proof.get("preflight_sha256") != sha256_file(preflight_path)
        or proof.get("preflight_execution_authorization_sha256") != preflight.get("preflight_execution_authorization_sha256")
        or proof.get("source_identity_sha256") != preflight.get("source_identity_sha256")
        or proof.get("verification_id") != receipt.get("verification_id")
        or proof.get("source_identity") != preflight.get("source_identity")
        or canonical_sha256(proof.get("source_identity")) != preflight.get("source_identity_sha256")
        or proof.get("real_neural_payload_decoded") is not False
        or proof.get("real_pca_or_target_computed") is not False
        or proof.get("synthetic_trajectory_generated") is not False
        or proof.get("production_authorized") is not False
        or sha256_file(proof_path) != receipt.get("deterministic_proof_sha256")
    ):
        raise RunnerFailure("deterministic proof is stale, mismatched, or outside the CH1 source boundary", "receipt_hash_mismatch")
    return receipt


def _validate_real_authorization_scope(
    authorization: Mapping[str, Any], protocol: Mapping[str, Any]
) -> None:
    if authorization.get("schema") != REAL_AUTH_SCHEMA:
        raise RunnerFailure(
            "authorization schema is not the independent CH1 real-task authorization",
            "authorization_schema_mismatch",
        )
    if (
        authorization.get("scope_id") != "CH1_REAL_FOUR_RECORD_FOLD_TASKS"
        or authorization.get("authorized_real_tasks") != protocol["folds"]["real_tasks"]
    ):
        raise RunnerFailure(
            "authorization scope does not exactly match the four CH1 tasks",
            "authorization_scope_mismatch",
        )


def _load_fixture_gate(
    authorization: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    preflight: Mapping[str, Any],
    preflight_path: Path,
    verification: Mapping[str, Any],
    verification_path: Path,
) -> dict[str, str]:
    fixture_receipt_path = _require_round_file(
        ROOT / str(authorization.get("fixture_receipt_path", "")), "CH1 fixture receipt"
    )
    readiness_path = _require_round_file(
        ROOT / str(authorization.get("training_readiness_path", "")), "CH1 training readiness"
    )
    if readiness_path != (ROUND_ROOT / "training_readiness.json").resolve():
        raise RunnerFailure("authorization must bind the current CH1 training readiness", "artifact_scope_mismatch")
    proof_path = _require_round_file(
        ROOT / str(verification["deterministic_proof_path"]), "CH1 deterministic proof"
    )
    fixture_receipt_sha = sha256_file(fixture_receipt_path)
    readiness_sha = sha256_file(readiness_path)
    proof_sha = sha256_file(proof_path)
    bindings = {
        "fixture_receipt_path": fixture_receipt_path.relative_to(ROOT).as_posix(),
        "fixture_receipt_sha256": fixture_receipt_sha,
        "training_readiness_path": readiness_path.relative_to(ROOT).as_posix(),
        "training_readiness_sha256": readiness_sha,
        "deterministic_proof_path": proof_path.relative_to(ROOT).as_posix(),
        "deterministic_proof_sha256": proof_sha,
    }
    if any(authorization.get(key) != value for key, value in bindings.items()):
        raise RunnerFailure("authorization does not bind the passed CH1 fixture/proof artifacts", "authorization_binding_mismatch")

    receipt = strict_json_load(fixture_receipt_path)
    readiness = strict_json_load(readiness_path)
    fixtures = _fixture_scope(protocol)
    preflight_relative = preflight_path.resolve().relative_to(ROOT).as_posix()
    verification_relative = verification_path.resolve().relative_to(ROOT).as_posix()
    proof_relative = verification["deterministic_proof_path"]
    proof_expected_sha = verification["deterministic_proof_sha256"]
    if (
        receipt.get("schema") != "omp.toyoshima.conditional_history_ch1_fixture_receipt_v1"
        or receipt.get("status") != "passed"
        or receipt.get("protocol_sha256") != PROTOCOL_SHA256
        or receipt.get("implementation_source_sha256") != implementation_source_sha256()
        or receipt.get("source_identity_sha256") != preflight.get("source_identity_sha256")
        or receipt.get("preflight_path") != preflight_relative
        or receipt.get("preflight_sha256") != sha256_file(preflight_path)
        or receipt.get("preflight_execution_authorization_sha256") != preflight.get("preflight_execution_authorization_sha256")
        or receipt.get("verification_receipt_path") != verification_relative
        or receipt.get("verification_receipt_sha256") != sha256_file(verification_path)
        or receipt.get("deterministic_proof_path") != proof_relative
        or receipt.get("deterministic_proof_sha256") != proof_expected_sha
        or receipt.get("fixture_scope") != fixtures
        or receipt.get("attempted_fixtures") != 2
        or receipt.get("generated_complete_datasets") != 2
        or receipt.get("failures") != []
        or receipt.get("real_neural_payload_decoded") is not False
        or receipt.get("real_tasks_started") is not False
        or receipt.get("production_authorized") is not False
    ):
        raise RunnerFailure("fixture receipt is stale, partial, failed, or outside the exact two-fixture scope", "fixture_gate_failure")

    run_id = receipt.get("fixture_run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"fixtures_[0-9]{8}T[0-9]{12}Z_[0-9a-f]{10}", run_id):
        raise RunnerFailure("fixture run id is invalid", "fixture_gate_failure")
    fixture_root = ROUND_ROOT / "verification_fixtures" / run_id
    if fixture_receipt_path != (fixture_root / "fixture_receipt.json").resolve():
        raise RunnerFailure("fixture receipt path does not match its run id", "fixture_gate_failure")
    progress = strict_json_load(_require_round_file(fixture_root / "progress.json", "CH1 fixture progress"))
    if (
        progress.get("status") != "passed"
        or progress.get("planned") != 2
        or progress.get("completed") != 2
        or progress.get("succeeded") != 2
        or progress.get("failed") != 0
        or progress.get("generated_complete_datasets") != 2
        or progress.get("receipt_path") != fixture_receipt_path.relative_to(ROOT).as_posix()
    ):
        raise RunnerFailure("fixture progress does not show two complete successful runs", "fixture_gate_failure")

    results = receipt.get("fixture_results")
    expected_ids = [_fixture_task_id(fixture) for fixture in fixtures]
    if not isinstance(results, list) or len(results) != 2 or [item.get("task_id") for item in results] != expected_ids:
        raise RunnerFailure("fixture receipt does not contain both exact predeclared fixtures", "fixture_gate_failure")
    if (
        readiness.get("schema") != "omp.toyoshima.conditional_history_ch1_training_readiness_v1"
        or readiness.get("status") != "fixtures_passed_waiting_for_parent_review_and_real_execution_authorization"
        or readiness.get("protocol_sha256") != PROTOCOL_SHA256
        or readiness.get("implementation_source_sha256") != receipt.get("implementation_source_sha256")
        or readiness.get("source_identity_sha256") != preflight.get("source_identity_sha256")
        or readiness.get("preflight_path") != preflight_relative
        or readiness.get("preflight_sha256") != sha256_file(preflight_path)
        or readiness.get("verification_receipt_path") != verification_relative
        or readiness.get("verification_receipt_sha256") != sha256_file(verification_path)
        or readiness.get("deterministic_proof_path") != proof_relative
        or readiness.get("deterministic_proof_sha256") != proof_expected_sha
        or readiness.get("fixture_receipt_path") != fixture_receipt_path.relative_to(ROOT).as_posix()
        or readiness.get("fixture_receipt_sha256") != fixture_receipt_sha
        or readiness.get("fixture_results") != results
        or readiness.get("planned_real_tasks") != protocol["folds"]["real_tasks"]
        or readiness.get("real_tasks_started") is not False
        or readiness.get("real_neural_payload_decoded") is not False
        or readiness.get("real_training_authorized") is not False
        or readiness.get("production_authorized") is not False
        or readiness.get("old_cal_authorization_migrated") is not False
    ):
        raise RunnerFailure("training readiness is not bound to the passed fixture/proof chain", "fixture_gate_failure")

    expected_grid = [
        (int(k), float(eta))
        for k in protocol["model"]["candidate_grid"]["mixture_components"]
        for eta in protocol["model"]["candidate_grid"]["eta"]
    ]
    score_keys = {
        "origins", "origin_cycle_ids", "nll_baseline", "nll_history", "delta_ch",
        "nll_oracle_baseline", "nll_oracle_history", "excess_baseline", "excess_history",
    }
    for fixture, result in zip(fixtures, results, strict=True):
        task_id = _fixture_task_id(fixture)
        task_root = fixture_root / task_id
        required_files = {"status.json", "task_audit_and_models.json", "per_origin_scores.npz", "fixture_summary.json"}
        if not task_root.is_dir() or {path.name for path in task_root.iterdir()} != required_files:
            raise RunnerFailure(f"fixture task is partial or has failed artifacts: {task_id}", "fixture_gate_failure")
        status_path = _require_round_file(task_root / "status.json", "CH1 fixture status")
        audit_path = _require_round_file(task_root / "task_audit_and_models.json", "CH1 fixture audit")
        score_path = _require_round_file(task_root / "per_origin_scores.npz", "CH1 fixture score archive")
        summary_path = _require_round_file(task_root / "fixture_summary.json", "CH1 fixture summary")
        if any(
            sha256_file(path) != result.get(key)
            for path, key in (
                (status_path, "status_sha256"),
                (audit_path, "task_audit_sha256"),
                (score_path, "per_origin_scores_sha256"),
                (summary_path, "fixture_summary_sha256"),
            )
        ):
            raise RunnerFailure(f"fixture task artifact hash changed: {task_id}", "fixture_gate_failure")
        status = strict_json_load(status_path)
        summary_file = strict_json_load(summary_path)
        summary_receipt = {key: value for key, value in result.items() if key not in ("fixture_summary_sha256", "status_sha256")}
        if (
            status.get("status") != "completed"
            or status.get("task_id") != task_id
            or status.get("synthetic_only") is not True
            or status.get("fixture_summary_path") != summary_path.relative_to(ROOT).as_posix()
            or summary_file != summary_receipt
            or result.get("status") != "completed"
            or result.get("comparison_status") != "estimable"
            or result.get("record") != str(fixture["record"])
            or result.get("outer_fold") != int(fixture["outer_fold"])
            or result.get("synthetic_only") is not True
            or result.get("production_authorized") is not False
        ):
            raise RunnerFailure(f"fixture summary/status is incomplete or mismatched: {task_id}", "fixture_gate_failure")
        audit = strict_json_load(audit_path)
        dgm = audit.get("synthetic_dgm", {})
        if (
            audit.get("status") != "completed"
            or audit.get("comparison_status") != "estimable"
            or audit.get("synthetic_only") is not True
            or audit.get("production_authorized") is not False
            or audit.get("synthetic_y_persisted") is not False
            or dgm.get("dgm_id") != fixture["dgm_id"]
            or dgm.get("lambda") != fixture.get("lambda")
            or dgm.get("innovation_bracket") != fixture["innovation"]
            or dgm.get("observer_source_template") != fixture["template"]
            or set(audit.get("head_status", {})) != set(ch1_pipeline.HEADS)
            or set(audit.get("final_models", {})) != set(ch1_pipeline.HEADS)
        ):
            raise RunnerFailure(f"fixture audit is incomplete or out of scope: {task_id}", "fixture_gate_failure")
        for head in ch1_pipeline.HEADS:
            selection = audit.get("inner_selection", {}).get(head, {})
            if (
                audit["head_status"][head].get("status") != "scored"
                or selection.get("status") != "selected"
                or selection.get("profile") != "normative_ch1"
                or audit.get("final_calibration", {}).get(head, {}).get("status") != "ok"
                or len(audit["final_calibration"][head].get("candidates", [])) != 81
                or [(int(row.get("components", -1)), float(row.get("eta", math.nan))) for row in selection.get("candidate_audits", [])] != expected_grid
            ):
                raise RunnerFailure(f"fixture head lacks complete normative finite scoring: {task_id}/{head}", "fixture_gate_failure")
        expected_count = sum(
            int(value)
            for value in protocol["support"]["expected_test_cycle_origin_counts"][str(fixture["record"])][
                f"outer_{int(fixture['outer_fold'])}"
            ]
        )
        with np.load(score_path, allow_pickle=False) as archive:
            if set(archive.files) != score_keys:
                raise RunnerFailure(f"fixture score archive is incomplete: {task_id}", "fixture_gate_failure")
            arrays = {key: np.asarray(archive[key]) for key in score_keys}
        count = int(arrays["origins"].size)
        expected_edges = np.asarray(
            protocol["data_contract"]["record_metadata"][str(fixture["record"])]["cycle_edges_frame"],
            dtype=np.int64,
        )
        expected_origins = ch1_pipeline.origins_for_cycle_range(
            expected_edges, protocol["folds"][f"outer_{int(fixture['outer_fold'])}"]["test_cycles"]
        )
        expected_cycle_ids = ch1_pipeline.origin_cycle_ids(expected_origins, expected_edges)
        if (
            count != expected_count
            or count != int(result.get("test_origin_count", -1))
            or count != int(audit.get("support", {}).get("test_origins", -1))
            or arrays["origin_cycle_ids"].shape != (count,)
            or any(arrays[key].shape != (count,) for key in score_keys - {"origins", "origin_cycle_ids"})
            or not np.array_equal(arrays["origins"], expected_origins)
            or not np.array_equal(arrays["origin_cycle_ids"], expected_cycle_ids)
            or not all(np.isfinite(value).all() for value in arrays.values())
            or not np.array_equal(arrays["delta_ch"], arrays["nll_history"] - arrays["nll_baseline"])
            or result.get("finite_all_supported_origin_scores") != {"nll_baseline": True, "nll_history": True, "delta_ch": True}
        ):
            raise RunnerFailure(f"fixture lacks complete finite paired/oracle scores: {task_id}", "fixture_gate_failure")
    return bindings



def _fixture_task_id(fixture: Mapping[str, Any]) -> str:
    dgm = str(fixture["dgm_id"])
    template = str(fixture["template"])
    bracket = str(fixture["innovation"])
    lambda_key = "" if "lambda" not in fixture else f"_lambda{str(fixture['lambda']).replace('.', 'p')}"
    return f"NONPRODUCTION__{dgm}__{template}__{bracket}{lambda_key}__rep{int(fixture['replicate']):04d}"


def _trajectory_rng(fixture: Mapping[str, Any]) -> tuple[str, int, np.random.Generator]:
    lambda_token = "na" if "lambda" not in fixture else str(fixture["lambda"])
    namespace = (
        f"CH-1|profile=verification|dgm={fixture['dgm_id']}|lambda={lambda_token}|"
        f"template={fixture['template']}|innovation={fixture['innovation']}|"
        f"replicate={int(fixture['replicate'])}|stream=trajectory"
    )
    seed = cal_core.derive_seed(namespace)
    return namespace, seed, np.random.Generator(np.random.PCG64(seed))


def _synthetic_oracle_scores(
    fixture: Mapping[str, Any],
    protocol: Mapping[str, Any],
    cal_protocol: Mapping[str, Any],
    template: Any,
    latent: np.ndarray,
    u_nom: np.ndarray,
    task_audit: Mapping[str, Any],
    score_arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    record_id = str(fixture["record"])
    record = protocol["data_contract"]["record_metadata"][record_id]
    origins = np.asarray(score_arrays["origins"], dtype=np.int64)
    chart = b1_core.PCAChart.from_json_dict(task_audit["final_chart"])
    matrix, offset = ch1_pipeline.observer_affine(template, chart)
    target_stage = offset + latent[origins + ch1_pipeline.H] @ matrix
    if target_stage.shape != (origins.size, 3) or not np.isfinite(target_stage).all():
        raise RunnerFailure("synthetic fixture target is not native 3D", "oracle_score_shape")
    oracle_base = np.empty(origins.size, dtype=np.float64)
    oracle_history = np.empty(origins.size, dtype=np.float64)
    if fixture["dgm_id"] == "sourceVAR2":
        drivers = b1_pipeline.driver_features(
            u_nom,
            origins,
            ch1_pipeline.H,
            float(record["phase_first_frame_rounded"]),
            float(record["phase_half_period_frames_rounded"]),
        )
        covariance_stage = matrix.T @ template.Q @ matrix
        for row, origin in enumerate(origins):
            mean_source = template.b + template.A @ latent[origin] + template.B @ latent[origin - ch1_pipeline.H] + template.G @ drivers[row]
            mean_stage = offset + mean_source @ matrix
            nll = -ch1_pipeline.gaussian_logpdf(target_stage[row], mean_stage, covariance_stage)
            oracle_base[row] = nll
            oracle_history[row] = nll
        oracle_kind = "sourceVAR2_exact_one_step_same_law"
        lambda_value = 0.0
    else:
        lambda_value = float(fixture["lambda"])
        mean_path = cal_core.cal2_mean_path(cal_protocol, record_id)
        target_means = mean_path[origins + ch1_pipeline.H]
        old_residuals = latent[origins - ch1_pipeline.TWO_H] - mean_path[origins - ch1_pipeline.TWO_H]
        for row in range(origins.size):
            base_law, history_law = ch1_pipeline.matched_lag_laws(target_means[row], old_residuals[row], lambda_value)
            stage_base = ch1_pipeline.push_gaussian_to_stage(*base_law, matrix, offset)
            stage_history = ch1_pipeline.push_gaussian_to_stage(*history_law, matrix, offset)
            oracle_base[row] = -ch1_pipeline.gaussian_logpdf(target_stage[row], *stage_base)
            oracle_history[row] = -ch1_pipeline.gaussian_logpdf(target_stage[row], *stage_history)
        oracle_kind = "matched_residual_lag3_exact_one_step_laws"
    if not np.isfinite(oracle_base).all() or not np.isfinite(oracle_history).all():
        raise RunnerFailure("synthetic oracle NLL contains nonfinite values", "nonfinite_score")
    arrays = {
        "nll_oracle_baseline": oracle_base,
        "nll_oracle_history": oracle_history,
        "excess_baseline": np.asarray(score_arrays["nll_baseline"], dtype=np.float64) - oracle_base if "nll_baseline" in score_arrays else np.empty(0, dtype=np.float64),
        "excess_history": np.asarray(score_arrays["nll_history"], dtype=np.float64) - oracle_history if "nll_history" in score_arrays else np.empty(0, dtype=np.float64),
    }
    cycle_ids = np.asarray(score_arrays["origin_cycle_ids"], dtype=np.int64)
    test_cycles = protocol["folds"][f"outer_{int(fixture['outer_fold'])}"]["test_cycles"]
    oracle_delta = oracle_history - oracle_base
    if lambda_value == 0.5:
        expected = 1.5 * math.log(1.0 - lambda_value * lambda_value)
    else:
        expected = 0.0
    oracle_summary = {
        "kind": oracle_kind,
        "lambda": lambda_value,
        "expected_state_average_delta_CH": float(expected),
        "observed_fixture_oracle_delta_cycle_equal_mean": ch1_pipeline.cycle_equal_mean(oracle_delta, cycle_ids, test_cycles),
        "oracle_delta_cycle_means": ch1_pipeline.cycle_summary(oracle_delta, cycle_ids, test_cycles)["cycle_means"],
        "score_direction_is_not_fixture_acceptance": True,
        "stage_chart_map": {"matrix": matrix.tolist(), "offset": offset.tolist()},
    }
    return arrays, oracle_summary


def _fixture_summary(task_audit: Mapping[str, Any], score_arrays: Mapping[str, np.ndarray], oracle_summary: Mapping[str, Any]) -> dict[str, Any]:
    finite_scores = {key: bool(np.isfinite(np.asarray(score_arrays[key])).all()) for key in ("nll_baseline", "nll_history", "delta_ch") if key in score_arrays}
    valid = (
        task_audit.get("status") == "completed"
        and task_audit.get("comparison_status") == "estimable"
        and finite_scores == {"nll_baseline": True, "nll_history": True, "delta_ch": True}
        and len(np.asarray(score_arrays["origins"])) == int(task_audit["support"]["test_origins"])
    )
    return {
        "status": "completed" if valid else "failed",
        "comparison_status": task_audit.get("comparison_status", "not_estimable"),
        "task_id": task_audit["task_id"],
        "record": task_audit["record"],
        "outer_fold": task_audit["outer_fold"],
        "finite_all_supported_origin_scores": finite_scores,
        "test_origin_count": int(np.asarray(score_arrays.get("origins", [])).size),
        "selected": {head: detail.get("selected") for head, detail in task_audit.get("inner_selection", {}).items() if detail.get("status") == "selected"},
        "delta_CH": task_audit.get("delta_ch_summary"),
        "oracle": json_safe(oracle_summary),
        "failure_context": {head: detail.get("failure") for head, detail in task_audit.get("head_status", {}).items() if detail.get("status") == "failed"},
        "finite_score_direction_is_not_an_engineering_gate": True,
    }


def run_fixtures(preflight_path: Path, verification_path: Path) -> dict[str, Any]:
    protocol, protocol_sha = _load_protocol()
    implementation_sha = implementation_source_sha256()
    preflight, auth_path = _load_preflight(preflight_path, protocol, implementation_sha)
    verification = _load_verification(verification_path, preflight_path, preflight, implementation_sha)
    fixtures = _fixture_scope(protocol)
    _source_identity, stimuli, cal_protocol, loaded = _verify_source_identity(preflight, protocol)
    templates = loaded["templates"]
    run_id = _new_id("fixtures", implementation_sha)
    fixture_root = ROUND_ROOT / "verification_fixtures" / run_id
    fixture_root.mkdir(parents=True, exist_ok=False)
    progress_path = fixture_root / "progress.json"
    progress = {"schema": "omp.toyoshima.conditional_history_ch1_fixture_progress_v1", "status": "running", "planned": 2, "completed": 0, "succeeded": 0, "failed": 0, "generated_complete_datasets": 0, "current_task_id": None, "phase": "starting", "protocol_sha256": protocol_sha, "implementation_source_sha256": implementation_sha}
    _write_json_create_only(progress_path, progress)
    fixture_summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    generated_datasets = 0
    for index, fixture in enumerate(fixtures, start=1):
        task_id = _fixture_task_id(fixture)
        task_root = fixture_root / task_id
        task_root.mkdir(parents=True, exist_ok=False)
        status_path = task_root / "status.json"
        _write_json_create_only(status_path, {"status": "running", "task_id": task_id, "phase": "trajectory_generation", "synthetic_only": True, "started_utc": utc_now()})
        progress.update({"current_task_id": task_id, "phase": "trajectory_generation"})
        _write_json_replace(progress_path, progress)
        print(json.dumps({"event": "CH1_FIXTURE_STARTED", "task_id": task_id, "fixture_index": index, "planned": 2, "synthetic_only": True, "implementation_source_sha256": implementation_sha}, sort_keys=True, separators=(",", ":")), flush=True)
        latent: np.ndarray | None = None
        synthetic_y: np.ndarray | None = None
        audit: dict[str, Any] | None = None
        scores: dict[str, np.ndarray] | None = None
        oracle_arrays: dict[str, np.ndarray] | None = None
        try:
            template = templates[str(fixture["template"])]
            if template.record_id != str(fixture["record"]) or template.outer_fold != int(fixture["outer_fold"]):
                raise RunnerFailure("fixture template does not match its frozen record/fold", "template_scope_mismatch")
            k_matrix = cal_core.correlation_matrix(str(fixture["innovation"]))
            namespace, seed, rng = _trajectory_rng(fixture)
            if fixture["dgm_id"] == "sourceVAR2":
                record = cal_core.record_spec(cal_protocol, str(fixture["record"]))
                latent = cal_core.generate_cal1_latent(template, stimuli[str(fixture["record"])], record, k_matrix, rng)
            else:
                latent = cal_core.generate_cal2_latent(
                    cal_protocol, str(fixture["record"]), float(fixture["lambda"]), k_matrix, rng
                )
            if latent.shape != (6000, 3) or not np.isfinite(latent).all():
                raise RunnerFailure("synthetic latent path is not complete finite 6000x3", "trajectory_generation_failure")
            synthetic_y = template.observer(latent)
            if synthetic_y.shape != (6000, int(protocol["data_contract"]["record_metadata"][str(fixture["record"])]["channels"])):
                raise RunnerFailure("source observer produced the wrong channel shape", "observer_shape_mismatch")
            if not np.isfinite(synthetic_y).all():
                raise RunnerFailure("source observer produced nonfinite synthetic Y", "observer_nonfinite")
            generated_datasets += 1
            progress.update({"phase": "native_fit", "generated_complete_datasets": generated_datasets})
            _write_json_replace(progress_path, progress)
            audit, scores = ch1_pipeline.run_fold(
                synthetic_y,
                stimuli[str(fixture["record"])],
                protocol,
                str(fixture["record"]),
                int(fixture["outer_fold"]),
                task_id=task_id,
                synthetic_only=True,
                observer_template=template,
                latent=latent,
            )
            progress.update({"phase": "synthetic_oracle_scoring"})
            _write_json_replace(progress_path, progress)
            oracle_arrays, oracle_summary = _synthetic_oracle_scores(
                fixture, protocol, cal_protocol, template, latent, stimuli[str(fixture["record"])], audit, scores
            )
            scores.update(oracle_arrays)
            audit["synthetic_dgm"] = {
                "dgm_id": fixture["dgm_id"],
                "lambda": fixture.get("lambda"),
                "innovation_bracket": fixture["innovation"],
                "trajectory_seed_namespace": namespace,
                "trajectory_seed": seed,
                "trajectory_shared_by_heads": True,
                "head_name_in_trajectory_seed": False,
                "synthetic_Y_created_once_and_shared": True,
                "observer_source_template": template.label,
                "oracle_summary": oracle_summary,
            }
            summary = _fixture_summary(audit, scores, oracle_summary)
            summary.update({
                "dgm_id": fixture["dgm_id"],
                "lambda": fixture.get("lambda"),
                "innovation": fixture["innovation"],
                "template": fixture["template"],
                "trajectory_seed_namespace": namespace,
                "trajectory_seed": seed,
                "synthetic_only": True,
                "production_authorized": False,
            })
            audit_path = task_root / "task_audit_and_models.json"
            score_path = task_root / "per_origin_scores.npz"
            summary_path = task_root / "fixture_summary.json"
            _write_json_create_only(audit_path, audit)
            _write_npz_create_only(score_path, scores)
            summary["task_audit_sha256"] = sha256_file(audit_path)
            summary["per_origin_scores_sha256"] = sha256_file(score_path)
            _write_json_create_only(summary_path, summary)
            completed = summary["status"] == "completed"
            if not completed:
                failures.append({"task_id": task_id, "status": "failed", "failure_context": summary["failure_context"]})
            _write_json_replace(status_path, {"status": summary["status"], "task_id": task_id, "phase": "terminal", "synthetic_only": True, "completed_utc": utc_now(), "fixture_summary_path": summary_path.relative_to(ROOT).as_posix()})
            summary["fixture_summary_sha256"] = sha256_file(summary_path)
            summary["status_sha256"] = sha256_file(status_path)
            fixture_summaries.append(summary)
        except Exception as error:
            failure = _failure_payload(error)
            failures.append({"task_id": task_id, "status": failure["status"], "failure_context": failure})
            _write_json_create_only(task_root / "failure.json", failure)
            _write_json_replace(status_path, {"status": failure["status"], "task_id": task_id, "phase": "terminal", "synthetic_only": True, "completed_utc": utc_now()})
        progress["completed"] = index
        progress["succeeded"] = sum(item.get("status") == "completed" for item in fixture_summaries)
        progress["failed"] = len(failures)
        progress["phase"] = "fixture_terminal"
        _write_json_replace(progress_path, progress)
        latent = None
        synthetic_y = None
        audit = None
        scores = None
        oracle_arrays = None

    all_passed = len(fixture_summaries) == 2 and not failures and all(item["status"] == "completed" for item in fixture_summaries)
    receipt = {
        "schema": "omp.toyoshima.conditional_history_ch1_fixture_receipt_v1",
        "status": "passed" if all_passed else "failed",
        "fixture_run_id": run_id,
        "created_utc": utc_now(),
        "protocol_sha256": protocol_sha,
        "implementation_source_sha256": implementation_sha,
        "source_identity_sha256": preflight["source_identity_sha256"],
        "deterministic_proof_path": verification["deterministic_proof_path"],
        "deterministic_proof_sha256": verification["deterministic_proof_sha256"],
        "preflight_path": preflight_path.resolve().relative_to(ROOT).as_posix(),
        "preflight_sha256": sha256_file(preflight_path),
        "preflight_execution_authorization_sha256": sha256_file(auth_path),
        "verification_receipt_path": verification_path.resolve().relative_to(ROOT).as_posix(),
        "verification_receipt_sha256": sha256_file(verification_path),
        "fixture_scope": fixtures,
        "fixture_results": fixture_summaries,
        "failures": failures,
        "attempted_fixtures": len(fixtures),
        "generated_complete_datasets": generated_datasets,
        "real_neural_payload_decoded": False,
        "real_tasks_started": False,
        "production_authorized": False,
        "fixtures_are_finite_fit_oracle_calibration": False,
    }
    receipt_path = fixture_root / "fixture_receipt.json"
    _write_json_create_only(receipt_path, receipt)
    progress.update({"status": "passed" if all_passed else "failed", "phase": "terminal", "current_task_id": None, "completed": 2, "succeeded": sum(item.get("status") == "completed" for item in fixture_summaries), "failed": len(failures), "generated_complete_datasets": generated_datasets, "receipt_path": receipt_path.relative_to(ROOT).as_posix()})
    _write_json_replace(progress_path, progress)
    readiness = {
        "schema": "omp.toyoshima.conditional_history_ch1_training_readiness_v1",
        "status": "fixtures_passed_waiting_for_parent_review_and_real_execution_authorization" if all_passed else "not_ready_fixture_or_oracle_failure",
        "protocol_sha256": protocol_sha,
        "implementation_source_sha256": implementation_sha,
        "source_identity_sha256": preflight["source_identity_sha256"],
        "preflight_path": preflight_path.resolve().relative_to(ROOT).as_posix(),
        "preflight_sha256": sha256_file(preflight_path),
        "verification_receipt_path": verification_path.resolve().relative_to(ROOT).as_posix(),
        "verification_receipt_sha256": sha256_file(verification_path),
        "deterministic_proof_path": verification["deterministic_proof_path"],
        "deterministic_proof_sha256": verification["deterministic_proof_sha256"],
        "fixture_receipt_path": receipt_path.relative_to(ROOT).as_posix(),
        "fixture_receipt_sha256": sha256_file(receipt_path),
        "fixture_results": fixture_summaries,
        "planned_real_tasks": protocol["folds"]["real_tasks"],
        "real_tasks_started": False,
        "real_neural_payload_decoded": False,
        "real_training_authorized": False,
        "production_authorized": False,
        "old_cal_authorization_migrated": False,
        "finite_fixture_score_direction_is_not_an_acceptance_gate": True,
        "synthetic_fixtures_are_not_finite_bias_or_false_positive_calibration": True,
    }
    _write_json_create_only(ROUND_ROOT / "training_readiness.json", readiness)
    return {
        "status": receipt["status"],
        "fixture_receipt_path": receipt_path.relative_to(ROOT).as_posix(),
        "fixture_receipt_sha256": sha256_file(receipt_path),
        "progress_path": progress_path.relative_to(ROOT).as_posix(),
        "training_readiness_path": (ROUND_ROOT / "training_readiness.json").relative_to(ROOT).as_posix(),
        "succeeded": progress["succeeded"],
        "failed": progress["failed"],
        "implementation_source_sha256": implementation_sha,
        "production_authorized": False,
    }


def _profile_contract(protocol: Mapping[str, Any]) -> dict[str, Any]:
    model = protocol["model"]
    calibration = protocol["calibration_and_selection"]["temperature_grid"]
    return {
        "heads": list(ch1_pipeline.HEADS),
        "components": [int(value) for value in model["candidate_grid"]["mixture_components"]],
        "eta": [float(value) for value in model["candidate_grid"]["eta"]],
        "K2_seeds": [int(value) for value in model["k2"]["seeds"]],
        "K2_max_iterations": int(model["k2"]["max_iterations"]),
        "K2_tolerance": float(b1_core.EM_TOLERANCE),
        "temperature_count": int(calibration["count"]),
        "temperature_grid": list(ch1_pipeline.TEMPERATURES),
        "selection": "calibrate native 3D then select by native 3D validation NLL",
    }


def validate_real_authorization(
    authorization: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    preflight: Mapping[str, Any],
    preflight_sha: str,
    verification: Mapping[str, Any],
    verification_sha: str,
    implementation_sha: str,
    fixture_gate: Mapping[str, str] | None = None,
) -> None:
    _validate_real_authorization_scope(authorization, protocol)
    if fixture_gate is None:
        raise RunnerFailure("completed CH1 fixture evidence is required before real execution", "fixture_gate_failure")
    required_bindings = {
        "protocol_sha256": PROTOCOL_SHA256,
        "implementation_source_sha256": implementation_sha,
        "preflight_sha256": preflight_sha,
        "source_identity_sha256": preflight["source_identity_sha256"],
        "verification_receipt_sha256": verification_sha,
        **fixture_gate,
    }
    for key, expected in required_bindings.items():
        if authorization.get(key) != expected:
            raise RunnerFailure(f"CH1 execution authorization binding differs for {key}", "authorization_binding_mismatch", {"expected": expected, "observed": authorization.get(key)})
    if authorization.get("profile_sha256") != canonical_sha256(_profile_contract(protocol)):
        raise RunnerFailure("authorization does not bind the complete frozen CH1 profile", "authorization_profile_mismatch")
    if authorization.get("real_data_decode_authorized") is not True or authorization.get("training_authorized") is not True:
        raise RunnerFailure("CH1 authorization does not explicitly permit real-data decode and training", "authorization_scope_mismatch")
    if authorization.get("synthetic_only") is not False or authorization.get("production_authorized") is not True:
        raise RunnerFailure("CH1 authorization flags do not describe the real four-task scope", "authorization_scope_mismatch")
    if authorization.get("old_cal_authorization_migrated") is not False:
        raise RunnerFailure("old CAL authorization cannot migrate to CH1", "authorization_scope_mismatch")
    if (
        verification.get("status") != "passed"
        or verification.get("real_neural_payload_decoded") is not False
        or verification.get("fixtures_run") is not False
    ):
        raise RunnerFailure("Phase 1 receipt does not establish deterministic-only CH1 verification", "verification_not_passed")


def _load_real_arrays_after_gate(
    record_ids: Sequence[str],
    source_identity: Mapping[str, Any],
    decode_audit: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    y_by_record: dict[str, np.ndarray] = {}
    stimulus_by_record: dict[str, np.ndarray] = {}
    decode_audit.update({"real_neural_payload_decoded": False, "decoded_records": [], "records": {}})
    for record_id in record_ids:
        key = str(record_id)
        expected_files = source_identity["data"]["records"][key]["files"]
        paths = _allowed_data_paths(key)
        record_audit = {
            "signal_path": expected_files["signal"]["path"],
            "signal_sha256": expected_files["signal"]["sha256"],
            "signal_hash_verified": False,
            "signal_load_attempted": False,
            "signal_payload_decoded": False,
            "signal_shape_validated": False,
            "stimulus_path": expected_files["stimulus"]["path"],
            "stimulus_sha256": expected_files["stimulus"]["sha256"],
            "stimulus_hash_verified": False,
            "stimulus_load_attempted": False,
            "stimulus_payload_loaded": False,
            "inputs_finite_validated": False,
        }
        decode_audit["records"][key] = record_audit
        for name in ("signal", "stimulus"):
            observed = sha256_file(paths[name])
            if observed != expected_files[name]["sha256"]:
                raise RunnerFailure(f"record {key} {name} changed after authorization", "source_identity_mismatch")
            record_audit[f"{name}_hash_verified"] = True
        header = _npy_header(paths["signal"])
        expected_header = source_identity["data"]["records"][key]["signal_header_only"]
        if header["shape"] != expected_header["shape"] or header["dtype"] != expected_header["dtype"]:
            raise RunnerFailure(f"record {key} processed signal header changed before authorized decode", "signal_header_mismatch")
        record_audit["signal_load_attempted"] = True
        decode_audit.setdefault("decode_started_utc", utc_now())
        # First CH1 code path that opens calcium numeric payload; reached only after the independent real-task gate.
        raw = np.load(paths["signal"], allow_pickle=False)
        record_audit["signal_payload_decoded"] = True
        decode_audit["real_neural_payload_decoded"] = True
        decode_audit["decoded_records"].append(key)
        if list(raw.shape) != header["shape"] or str(raw.dtype) != header["dtype"]:
            raise RunnerFailure(f"record {key} calcium NPY changed during authorized load", "signal_header_mismatch")
        record_audit["signal_shape_validated"] = True
        y = np.asarray(raw.T, dtype=np.float64)
        del raw
        record_audit["stimulus_load_attempted"] = True
        stimulus = np.load(paths["stimulus"], allow_pickle=False)
        record_audit["stimulus_payload_loaded"] = True
        if stimulus.shape != (1, y.shape[0]) or stimulus.dtype != np.dtype("float32"):
            raise RunnerFailure(f"record {key} stored stimulus changed during authorized load", "stimulus_header_mismatch")
        u_nom = np.asarray(stimulus[0], dtype=np.float64)
        del stimulus
        if y.shape != (6000, header["shape"][0]) or not np.isfinite(y).all() or u_nom.shape != (6000,) or not np.isfinite(u_nom).all():
            raise RunnerFailure(f"record {key} decoded inputs are invalid", "nonfinite_data")
        record_audit["inputs_finite_validated"] = True
        y_by_record[key] = y
        stimulus_by_record[key] = u_nom
    return y_by_record, stimulus_by_record


def _run_real_tasks(args: argparse.Namespace) -> dict[str, Any]:
    if not args.execute:
        raise RunnerFailure("real CH1 tasks require the explicit --execute flag", "execution_flag_required")
    protocol, protocol_sha = _load_protocol()
    implementation_sha = implementation_source_sha256()
    auth_path = Path(args.authorization).resolve()
    try:
        auth_path.relative_to(ROUND_ROOT.resolve())
    except ValueError as error:
        raise RunnerFailure("CH1 authorization must reside inside the new CH1 round root", "authorization_path_scope_mismatch") from error
    if not auth_path.is_file() or sha256_file(auth_path) != args.authorization_sha256:
        raise RunnerFailure("CH1 authorization file hash does not match the supplied binding", "authorization_hash_mismatch")
    authorization = strict_json_load(auth_path)
    _validate_real_authorization_scope(authorization, protocol)
    preflight_path = Path(args.preflight).resolve()
    if not preflight_path.is_file() or sha256_file(preflight_path) != args.preflight_sha256:
        raise RunnerFailure("CH1 preflight file hash does not match the supplied binding", "preflight_hash_mismatch")
    preflight, _preflight_auth_path = _load_preflight(preflight_path, protocol, implementation_sha)
    verification_path = Path(args.verification).resolve()
    if not verification_path.is_file() or sha256_file(verification_path) != args.verification_sha256:
        raise RunnerFailure("CH1 Phase 1 receipt hash does not match the supplied binding", "verification_hash_mismatch")
    verification = _load_verification(verification_path, preflight_path, preflight, implementation_sha)
    fixture_gate = _load_fixture_gate(
        authorization,
        protocol=protocol,
        preflight=preflight,
        preflight_path=preflight_path,
        verification=verification,
        verification_path=verification_path,
    )
    validate_real_authorization(
        authorization,
        protocol=protocol,
        preflight=preflight,
        preflight_sha=args.preflight_sha256,
        verification=verification,
        verification_sha=args.verification_sha256,
        implementation_sha=implementation_sha,
        fixture_gate=fixture_gate,
    )
    source_identity, _stimuli, _cal_protocol, _loaded = _verify_source_identity(preflight, protocol)
    if canonical_sha256(source_identity) != preflight["source_identity_sha256"]:
        raise RunnerFailure("source identity changed before authorized CH1 execution", "source_identity_mismatch")

    run_id = str(args.run_id)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
        raise RunnerFailure("run id must be 1-80 safe ASCII letters, digits, dot, underscore, or hyphen", "invalid_run_id")
    run_root = ROUND_ROOT / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    progress_path = run_root / "progress.json"
    planned_task_ids = [
        f"CH1_record{task['record']}_fold{int(task['outer_fold'])}"
        for task in protocol["folds"]["real_tasks"]
    ]
    progress = {
        "schema": "omp.toyoshima.conditional_history_ch1_real_progress_v1",
        "status": "running",
        "run_id": run_id,
        "planned": 4,
        "attempted": 0,
        "started": 0,
        "completed": 0,
        "succeeded": 0,
        "failed": 0,
        "unstarted": 4,
        "planned_task_ids": planned_task_ids,
        "current_task_id": None,
        "phase": "loading_authorized_real_sources",
        "protocol_sha256": protocol_sha,
        "implementation_source_sha256": implementation_sha,
        "production_authorized": True,
    }
    _write_json_create_only(progress_path, progress)
    manifest = {
        "schema": "omp.toyoshima.conditional_history_ch1_real_run_v1",
        "status": "running",
        "run_id": run_id,
        "created_utc": utc_now(),
        "protocol_sha256": protocol_sha,
        "implementation_source_sha256": implementation_sha,
        "authorization_path": auth_path.relative_to(ROOT).as_posix(),
        "authorization_sha256": args.authorization_sha256,
        "preflight_path": preflight_path.resolve().relative_to(ROOT).as_posix(),
        "preflight_sha256": args.preflight_sha256,
        "verification_receipt_path": verification_path.resolve().relative_to(ROOT).as_posix(),
        "verification_receipt_sha256": args.verification_sha256,
        "source_identity_sha256": preflight["source_identity_sha256"],
        "production_authorized": True,
        "fixture_receipt_path": fixture_gate["fixture_receipt_path"],
        "fixture_receipt_sha256": fixture_gate["fixture_receipt_sha256"],
        "training_readiness_path": fixture_gate["training_readiness_path"],
        "training_readiness_sha256": fixture_gate["training_readiness_sha256"],
        "deterministic_proof_path": fixture_gate["deterministic_proof_path"],
        "deterministic_proof_sha256": fixture_gate["deterministic_proof_sha256"],
        "real_neural_payload_decoded_records": [],
        "real_payload_decode_audit": {"real_neural_payload_decoded": False, "decoded_records": [], "records": {}},
        "task_plan": protocol["folds"]["real_tasks"],
        "synthetic_tasks_in_production_plan": 0,
        "old_cal_authorization_migrated": False,
        "real_neural_payload_decoded": False,
    }
    _write_json_create_only(run_root / "run_manifest.json", manifest)
    record_ids = ("4", "6")
    decode_audit: dict[str, Any] = {}
    try:
        y_by_record, stimulus_by_record = _load_real_arrays_after_gate(record_ids, source_identity, decode_audit)
        manifest["real_neural_payload_decoded"] = decode_audit["real_neural_payload_decoded"]
        manifest["real_neural_payload_decoded_records"] = list(decode_audit["decoded_records"])
        manifest["real_payload_decode_audit"] = decode_audit
        if "decode_started_utc" in decode_audit:
            manifest["real_data_decode_started_utc"] = decode_audit["decode_started_utc"]
        manifest["real_data_decode_completed_utc"] = utc_now()
        _write_json_replace(run_root / "run_manifest.json", manifest)
    except Exception as error:
        failure = _failure_payload(error)
        manifest["status"] = failure["status"]
        manifest["real_neural_payload_decoded"] = bool(decode_audit.get("real_neural_payload_decoded", False))
        manifest["real_neural_payload_decoded_records"] = list(decode_audit.get("decoded_records", []))
        manifest["real_payload_decode_audit"] = decode_audit
        manifest["failure_stage"] = "real_source_load"
        manifest["failure"] = failure
        if "decode_started_utc" in decode_audit:
            manifest["real_data_decode_started_utc"] = decode_audit["decode_started_utc"]
        _write_json_create_only(run_root / "source_load_failure.json", failure)
        _write_json_replace(run_root / "run_manifest.json", manifest)
        _write_json_replace(
            progress_path,
            {
                **progress,
                "status": "failed_before_task_execution",
                "phase": "source_load_failed",
                "attempted": 0,
                "started": 0,
                "completed": 0,
                "succeeded": 0,
                "failed": 0,
                "unstarted": 4,
                "unstarted_task_ids": planned_task_ids,
                "current_task_id": None,
            },
        )
        raise

    task_results: list[dict[str, Any]] = []
    for index, task in enumerate(protocol["folds"]["real_tasks"], start=1):
        record_id = str(task["record"])
        outer_fold = int(task["outer_fold"])
        task_id = f"CH1_record{record_id}_fold{outer_fold}"
        task_root = run_root / "tasks" / task_id
        task_root.mkdir(parents=True, exist_ok=False)
        status_path = task_root / "status.json"
        _write_json_create_only(status_path, {"status": "running", "task_id": task_id, "phase": "native_fit", "synthetic_only": False, "production_authorized": True, "started_utc": utc_now()})
        progress.update({"current_task_id": task_id, "phase": "native_fit", "attempted": index, "started": index, "unstarted": 4 - index})
        _write_json_replace(progress_path, progress)
        try:
            audit, scores = ch1_pipeline.run_fold(
                y_by_record[record_id],
                stimulus_by_record[record_id],
                protocol,
                record_id,
                outer_fold,
                task_id=task_id,
                synthetic_only=False,
                production_authorized=True,
            )
            _write_json_create_only(task_root / "task_audit_and_models.json", audit)
            _write_npz_create_only(task_root / "per_origin_scores.npz", scores)
            result = {"task_id": task_id, "record": record_id, "outer_fold": outer_fold, "status": audit["status"], "comparison_status": audit["comparison_status"], "delta_CH": audit["delta_ch_summary"], "support": audit["support"]}
            task_results.append(result)
            _write_json_replace(status_path, {"status": audit["status"], "task_id": task_id, "phase": "terminal", "production_authorized": True, "completed_utc": utc_now()})
        except Exception as error:
            failure = _failure_payload(error)
            _write_json_create_only(task_root / "failure.json", failure)
            task_results.append({"task_id": task_id, "record": record_id, "outer_fold": outer_fold, "status": failure["status"], "failure_context": failure})
            _write_json_replace(status_path, {"status": failure["status"], "task_id": task_id, "phase": "terminal", "production_authorized": True, "completed_utc": utc_now()})
        progress["completed"] = index
        progress["attempted"] = index
        progress["started"] = index
        progress["unstarted"] = 4 - index
        progress["succeeded"] = sum(item["status"] == "completed" for item in task_results)
        progress["failed"] = index - progress["succeeded"]
        progress["phase"] = "task_terminal"
        _write_json_replace(progress_path, progress)

    all_complete = len(task_results) == 4 and all(item["status"] == "completed" for item in task_results)
    final = {
        **manifest,
        "status": "completed" if all_complete else "completed_with_failures",
        "completed_utc": utc_now(),
        "tasks": task_results,
        "success_count": sum(item["status"] == "completed" for item in task_results),
        "failure_count": sum(item["status"] != "completed" for item in task_results),
        "cross_record_or_fold_pooling": False,
        "science_winner_gate": False,
    }
    _write_json_create_only(run_root / "results.json", final)
    _write_json_replace(run_root / "run_manifest.json", final)
    _write_json_replace(progress_path, {**progress, "status": final["status"], "phase": "terminal", "current_task_id": None, "attempted": 4, "started": 4, "completed": 4, "unstarted": 0})
    _write_json_create_only(run_root / "training_readiness.json", {
        "schema": "omp.toyoshima.conditional_history_ch1_run_readiness_v1",
        "status": "four_real_tasks_completed" if all_complete else "real_task_failures_preserved",
        "run_id": run_id,
        "protocol_sha256": protocol_sha,
        "implementation_source_sha256": implementation_sha,
        "authorization_sha256": args.authorization_sha256,
        "planned_tasks": 4,
        "succeeded": final["success_count"],
        "failed": final["failure_count"],
        "real_neural_payload_decoded": True,
        "real_training_authorized": True,
        "production_authorized": True,
        "scientific_winner_gate": False,
    })
    return {"status": final["status"], "run_root": run_root.relative_to(ROOT).as_posix(), "progress_path": progress_path.relative_to(ROOT).as_posix(), "success_count": final["success_count"], "failure_count": final["failure_count"], "implementation_source_sha256": implementation_sha}


def _run_preflight_command(_args: argparse.Namespace) -> int:
    result = run_preflight()
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


def _run_verify_command(args: argparse.Namespace) -> int:
    result = run_verify(Path(args.preflight))
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


def _run_fixtures_command(args: argparse.Namespace) -> int:
    result = run_fixtures(Path(args.preflight), Path(args.verification))
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "passed" else 2


def _run_real_command(args: argparse.Namespace) -> int:
    result = _run_real_tasks(args)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "completed" else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CH-1 one-step conditional-history implementation and execution runner")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="metadata/source preflight and bounded implementation-check receipt; no calcium payload decode")
    verify = subparsers.add_parser("verify", help="deterministic CH1 oracle, support, and source-boundary checks")
    verify.add_argument("--preflight", required=True)
    fixtures = subparsers.add_parser("fixtures", help="run exactly the two complete NONPRODUCTION CH1 fixtures")
    fixtures.add_argument("--preflight", required=True)
    fixtures.add_argument("--verification", required=True)
    run = subparsers.add_parser("run", help="run the four explicitly authorized CH1 record-fold tasks")
    run.add_argument("--execute", action="store_true", required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--authorization", required=True)
    run.add_argument("--authorization-sha256", required=True)
    run.add_argument("--preflight", required=True)
    run.add_argument("--preflight-sha256", required=True)
    run.add_argument("--verification", required=True)
    run.add_argument("--verification-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            return _run_preflight_command(args)
        if args.command == "verify":
            return _run_verify_command(args)
        if args.command == "fixtures":
            return _run_fixtures_command(args)
        if args.command == "run":
            return _run_real_command(args)
        parser.error("unknown command")
    except Exception as error:
        failure = _failure_payload(error)
        print(json.dumps(failure, sort_keys=True, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""B1 source identity checks, metadata-only preflight, and guarded real-array loading."""
from __future__ import annotations

import csv
from decimal import Decimal, ROUND_FLOOR
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DESIGN_DIR = ROOT / "experiments" / "toyoshima_state_kernel_b1_design"
PATTERN_DIR = ROOT / "experiments" / "toyoshima_pattern_window_round"
DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
MODEL_PROTOCOL_PATH = DESIGN_DIR / "model_protocol.json"
PATTERN_PROTOCOL_PATH = PATTERN_DIR / "protocol.json"
OLD_PREFLIGHT_PATHS = {"6": PATTERN_DIR / "preflight_record6.json", "4": PATTERN_DIR / "preflight_record4.json"}


class PreflightError(RuntimeError):
    """A source, metadata, or runtime readiness mismatch."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON constant is forbidden: {value}")


def strict_json_loads(raw: bytes | str) -> Any:
    return json.loads(raw, parse_constant=_reject_constant)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return sha256_bytes(raw)


def read_model_protocol() -> tuple[dict[str, Any], str, bytes]:
    raw = MODEL_PROTOCOL_PATH.read_bytes()
    protocol = strict_json_loads(raw)
    if not isinstance(protocol, dict) or protocol.get("schema") != "toyoshima_b1_kernel_model_protocol_v1":
        raise PreflightError("B1 model protocol has an unexpected structural schema")
    if not isinstance(protocol.get("records"), dict) or set(protocol["records"]) != {"4", "6"}:
        raise PreflightError("B1 protocol must define records 4 and 6")
    if not isinstance(protocol.get("specification_status"), str) or not isinstance(protocol.get("execution_release"), bool):
        raise PreflightError("B1 design status metadata is structurally invalid")
    for key in ("frames", "channels"):
        for record_id in ("4", "6"):
            value = protocol["records"][record_id].get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise PreflightError(f"B1 protocol structural integer {record_id}.{key} is invalid")
    coordinates = protocol["coordinates"]
    retained = coordinates.get("pca", {}).get("retained_components")
    if isinstance(retained, bool) or not isinstance(retained, int) or retained != 3:
        raise PreflightError("B1 protocol retained PCA dimension is not three")
    driver_dimensions = protocol["driver_encoding"].get("dimensions", {})
    for key, expected in (("one_h", 37), ("two_h", 66)):
        value = driver_dimensions.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value != expected:
            raise PreflightError(f"B1 protocol {key} driver dimension is structurally invalid")
    folds = protocol["common_support_and_splits"].get("outer_folds")
    if not isinstance(folds, list) or len(folds) != 2:
        raise PreflightError("B1 protocol must contain two outer-fold structures")
    for record_id in ("4", "6"):
        edges = protocol["records"][record_id].get("cycle_edges_frame")
        if not isinstance(edges, list) or any(isinstance(edge, bool) or not isinstance(edge, int) for edge in edges):
            raise PreflightError(f"B1 record {record_id} cycle edges are not structural integers")
    return protocol, sha256_bytes(raw), raw


def _input_paths(record_id: str) -> dict[str, Path]:
    if record_id not in ("4", "6"):
        raise PreflightError(f"unsupported B1 record id {record_id!r}")
    return {
        "signal": DATA_ROOT / "calcium" / f"{record_id}.npy",
        "labels": DATA_ROOT / "calcium_ids" / f"{record_id}.txt",
        "stimulus": DATA_ROOT / "stimulus" / f"{record_id}.npy",
        "trials": DATA_ROOT / "stimulus_trials" / f"{record_id}.json",
        "manifest": DATA_ROOT / "manifest.csv",
    }


def _hash_inputs(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise PreflightError(f"required source file is missing: {path}")
        stat = path.stat()
        result[name] = {"sha256": sha256_file(path), "bytes": int(stat.st_size), "path": path.relative_to(ROOT.parent).as_posix()}
    return result


def _npy_header(path: Path) -> tuple[list[int], str]:
    try:
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, _fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
            elif version == (3, 0):
                shape, _fortran_order, dtype = np.lib.format._read_array_header(handle, version, max_header_size=10000)
            else:
                raise PreflightError(f"unsupported NPY header version for {path.name}: {version}")
    except PreflightError:
        raise
    except Exception as error:
        raise PreflightError(f"cannot inspect NPY header for {path.name}: {error}") from error
    dimensions = [int(value) for value in shape]
    if dtype.hasobject or any(value < 0 for value in dimensions):
        raise PreflightError(f"NPY header for {path.name} has an unsafe dtype or shape")
    return dimensions, str(dtype)


def _manifest_record(path: Path, record_id: str) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if str(row.get("sample_id")) == record_id]
    if len(rows) != 1:
        raise PreflightError(f"manifest must contain exactly one sample_id={record_id} row")
    return rows[0]


def _expected_trials(frame_count: int, first_frame: Decimal, period_frames: Decimal) -> list[list[int]]:
    if period_frames <= 0:
        raise PreflightError("qualification-clock half-period must be positive")
    number = int(math.ceil((Decimal(frame_count) - first_frame) / period_frames)) + 1
    edges = [int((first_frame + Decimal(k) * period_frames).to_integral_value(rounding=ROUND_FLOOR)) for k in range(number)]
    windows: list[list[int]] = []
    for low, high in zip(edges[:-1], edges[1:]):
        low = max(0, min(frame_count, low))
        high = max(0, min(frame_count, high))
        if high > low:
            windows.append([low, high])
    return windows


def _cycle_edges(frame_count: int, first_frame: float, half_period: float) -> list[int]:
    full = 2.0 * float(half_period)
    count = int(math.floor((float(frame_count) - float(first_frame)) / full))
    return [math.floor(float(first_frame) + k * full) for k in range(count + 1)]


def _historical_preflight(record_id: str) -> tuple[dict[str, Any], str]:
    path = OLD_PREFLIGHT_PATHS[record_id]
    if not path.is_file():
        raise PreflightError(f"existing metadata preflight is missing: {path}")
    raw = path.read_bytes()
    payload = strict_json_loads(raw)
    if payload.get("schema") != "toyoshima_pattern_window_metadata_preflight_v1":
        raise PreflightError(f"historical metadata preflight schema mismatch for record {record_id}")
    if payload.get("real_neural_payload_decoded") is not False or payload.get("real_pca_or_target_computed") is not False:
        raise PreflightError(f"historical preflight does not attest a metadata-only boundary for record {record_id}")
    return payload, sha256_bytes(raw)


def inspect_record(protocol: Mapping[str, Any], protocol_sha256: str, record_id: str) -> dict[str, Any]:
    """Inspect hashes/headers/labels/metadata only; never decode NPY numeric payload."""
    record = protocol["records"][record_id]
    old, old_preflight_sha = _historical_preflight(record_id)
    paths = _input_paths(record_id)
    inputs = _hash_inputs(paths)
    historical_inputs = old["source_identity"]["inputs"]
    for name, identity in inputs.items():
        expected = historical_inputs[name]
        if identity["sha256"] != expected["sha256"] or identity["bytes"] != int(expected["bytes"]):
            raise PreflightError(f"source bytes differ from the existing preflight identity: record{record_id}/{name}")

    signal_shape, signal_dtype = _npy_header(paths["signal"])
    stimulus_shape, stimulus_dtype = _npy_header(paths["stimulus"])
    expected_signal_header = old["signal_header"]
    expected_stimulus_header = old["stored_input_header"]
    if signal_shape != expected_signal_header["shape_channel_first"] or signal_dtype != expected_signal_header["dtype"]:
        raise PreflightError(f"record{record_id} signal NPY header differs from existing metadata")
    if stimulus_shape != expected_stimulus_header["shape"] or stimulus_dtype != expected_stimulus_header["dtype"]:
        raise PreflightError(f"record{record_id} stored-input NPY header differs from existing metadata")
    if signal_shape != [int(record["channels"]), int(record["frames"])]:
        raise PreflightError(f"record{record_id} signal shape does not match B1 record dimensions")
    if len(stimulus_shape) != 2 or stimulus_shape[-1] != int(record["frames"]):
        raise PreflightError(f"record{record_id} stored-input header does not span all B1 frames")

    labels = paths["labels"].read_text(encoding="utf-8").splitlines()
    if labels != old["literal_channel_labels_in_original_order"] or len(labels) != int(record["channels"]):
        raise PreflightError(f"record{record_id} literal channel labels differ from existing preflight")
    if any(not label.strip() for label in labels) or len(set(labels)) != len(labels):
        raise PreflightError(f"record{record_id} labels contain an empty or duplicate channel")

    manifest = _manifest_record(paths["manifest"], record_id)
    old_manifest = old["record"]
    for field, expected in old_manifest.items():
        if str(manifest.get(field)) != str(expected):
            raise PreflightError(f"record{record_id} manifest field {field} differs from existing preflight")
    if Decimal(manifest["rate_hz"]) != Decimal(str(record["rate_hz_exact"])):
        raise PreflightError(f"record{record_id} exact sample rate differs from B1 protocol")
    for field, expected in (("stimulus_first_frame", record["analysis_phase_first_frame_rounded"]),
                            ("stimulus_period_frames", record["analysis_phase_half_period_frames_rounded"])):
        if Decimal(manifest[field]) != Decimal(str(expected)):
            raise PreflightError(f"record{record_id} analysis-phase rounded field differs for {field}")
    if int(manifest["frames"]) != int(record["frames"]):
        raise PreflightError(f"record{record_id} manifest frame count differs from B1 protocol")

    exact_rate = Decimal(manifest["rate_hz"])
    exact_first = exact_rate * Decimal(manifest["stimulus_first_s"])
    exact_half = exact_rate * Decimal(manifest["stimulus_period_s"])
    stored_trials = strict_json_loads(paths["trials"].read_bytes())
    expected_trials = _expected_trials(int(record["frames"]), exact_first, exact_half)
    if stored_trials != expected_trials or stored_trials != old["trial_metadata_clock"]["stored_trial_intervals_half_open"]:
        raise PreflightError(f"record{record_id} trial metadata differs from exact rate × seconds eligibility clock")
    rounded_trials = _expected_trials(
        int(record["frames"]), Decimal(str(record["analysis_phase_first_frame_rounded"])),
        Decimal(str(record["analysis_phase_half_period_frames_rounded"])),
    )
    mismatch_indices = [index for index, (exact, rounded) in enumerate(zip(stored_trials, rounded_trials)) if exact != rounded]
    expected_mismatches = old["trial_metadata_clock"]["rounded_manifest_interval_mismatch_indices_zero_based"]
    if len(stored_trials) != len(rounded_trials) or mismatch_indices != expected_mismatches:
        raise PreflightError(f"record{record_id} trial-clock discrepancy indices differ from existing metadata")
    analysis_edges = _cycle_edges(int(record["frames"]), record["analysis_phase_first_frame_rounded"], record["analysis_phase_half_period_frames_rounded"])
    exact_edges = _cycle_edges(int(record["frames"]), float(exact_first), float(exact_half))
    expected_edges = [int(value) for value in record["cycle_edges_frame"]]
    if analysis_edges != expected_edges or exact_edges != expected_edges:
        raise PreflightError(f"record{record_id} full-cycle edges differ from the frozen B1 protocol")

    old_protocol_raw = PATTERN_PROTOCOL_PATH.read_bytes()
    old_protocol_sha = sha256_bytes(old_protocol_raw)
    if old_protocol_sha != old["protocol_sha256"]:
        raise PreflightError(f"record{record_id} historical preflight no longer matches its source protocol")
    source_identity = {
        "inputs": inputs,
        "manifest_sha256": inputs["manifest"]["sha256"],
        "historical_preflight_sha256": old_preflight_sha,
        "historical_protocol_sha256": old_protocol_sha,
    }
    bundle_components = {
        "record_id": record_id,
        "model_protocol_sha256": protocol_sha256,
        "source_identity": source_identity,
        "literal_channel_labels_in_original_order": labels,
        "signal_header": {"shape_channel_first": signal_shape, "dtype": signal_dtype},
        "stored_input_header": {"shape": stimulus_shape, "dtype": stimulus_dtype},
        "manifest_record": manifest,
        "trial_metadata_clock": {
            "first_frame_exact_rate_times_seconds": float(exact_first),
            "half_period_exact_rate_times_seconds": float(exact_half),
            "stored_trial_intervals_half_open": stored_trials,
            "rounded_manifest_interval_mismatch_indices_zero_based": mismatch_indices,
            "cycle_edges_frame_analysis_clock": analysis_edges,
            "cycle_edges_frame_qualification_clock": exact_edges,
        },
    }
    return {
        "schema": "toyoshima_b1_metadata_preflight_v1",
        "status": "metadata_headers_labels_and_source_hashes_verified_no_neural_numeric_decode",
        "real_neural_payload_decoded": False,
        "real_pca_or_target_computed": False,
        "record_id": record_id,
        "model_protocol_sha256": protocol_sha256,
        "source_bundle_sha256": canonical_sha256(bundle_components),
        "source_identity": source_identity,
        "record": manifest,
        "signal_header": {"shape_channel_first": signal_shape, "dtype": signal_dtype},
        "literal_channel_count": len(labels),
        "literal_channel_labels_in_original_order": labels,
        "stored_input_header": {"shape": stimulus_shape, "dtype": stimulus_dtype},
        "trial_metadata_clock": bundle_components["trial_metadata_clock"],
        "analysis_phase_clock": {
            "rate_hz_exact": float(record["rate_hz_exact"]),
            "first_frame_rounded": float(record["analysis_phase_first_frame_rounded"]),
            "half_period_frames_rounded": float(record["analysis_phase_half_period_frames_rounded"]),
            "stored_u_nom_rebuild": False,
        },
        "preflight_read_boundary": "Full-file SHA-256; NPY header only; labels, manifest, and trial metadata. No neural numeric values, PCA, targets, fit, or score decoded/computed.",
        "raw_yfp_cfp_or_new_data_used": False,
    }


def inspect_all_records(protocol: Mapping[str, Any], protocol_sha256: str) -> dict[str, dict[str, Any]]:
    return {record_id: inspect_record(protocol, protocol_sha256, record_id) for record_id in ("6", "4")}


def load_real_arrays(protocol: Mapping[str, Any], protocol_sha256: str, expected_preflight: Mapping[str, Any], record_id: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load real arrays only after the caller has verified affirmative execution hashes."""
    current = inspect_record(protocol, protocol_sha256, record_id)
    if json.dumps(current, sort_keys=True, allow_nan=False) != json.dumps(expected_preflight, sort_keys=True, allow_nan=False):
        raise PreflightError("source metadata or file identity changed after readiness was recorded")
    paths = _input_paths(record_id)
    # The authorization/hash gate is owned by runner.py and must complete before this function is called.
    signal = np.load(paths["signal"], allow_pickle=False)
    if list(signal.shape) != current["signal_header"]["shape_channel_first"] or str(signal.dtype) != current["signal_header"]["dtype"]:
        raise PreflightError("signal header changed after metadata preflight")
    y = np.asarray(signal.T, dtype=np.float64)
    del signal
    stored_input = np.load(paths["stimulus"], allow_pickle=False)
    if list(stored_input.shape) != current["stored_input_header"]["shape"] or str(stored_input.dtype) != current["stored_input_header"]["dtype"]:
        raise PreflightError("stored-input header changed after metadata preflight")
    u_nom = np.asarray(stored_input[0], dtype=np.float64)
    del stored_input
    if y.shape != (int(protocol["records"][record_id]["frames"]), int(protocol["records"][record_id]["channels"])) or u_nom.shape != (y.shape[0],):
        raise PreflightError("decoded signal or nominal input dimensions differ from frozen metadata")
    if not np.isfinite(y).all() or not np.isfinite(u_nom).all():
        raise PreflightError("decoded signal or nominal input contains nonfinite values")
    return y, u_nom, list(current["literal_channel_labels_in_original_order"])

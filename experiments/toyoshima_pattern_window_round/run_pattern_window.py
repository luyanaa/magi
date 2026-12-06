"""Metadata-only preflight and explicit Gate1-protected pattern-window runner."""
from __future__ import annotations

import os

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _thread_var in THREAD_VARIABLES:
    os.environ[_thread_var] = "1"

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import traceback
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy

import pattern_window_core as core

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
PROTOCOL_PATH = EXPERIMENT_DIR / "protocol.json"
PREFLIGHT_PATHS = {
    "6": EXPERIMENT_DIR / "preflight_record6.json",
    "4": EXPERIMENT_DIR / "preflight_record4.json",
}
RELEASE_PATH = EXPERIMENT_DIR / "release_manifest.json"
LEGACY_ROOTS = {
    "pilot": ROOT / "experiments" / "toyoshima_closure_pilot_round",
    "replication": ROOT / "experiments" / "toyoshima_independent_replication_round",
}


class PreflightError(RuntimeError):
    """Frozen metadata, file identity, or source structure does not match."""


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON numeric constant is forbidden: {value}")


def strict_json_loads(raw: bytes | str) -> Any:
    return json.loads(raw, parse_constant=_reject_json_constant)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"cannot JSON-encode {type(value).__name__}")


def write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_protocol() -> tuple[dict[str, Any], str]:
    raw = PROTOCOL_PATH.read_bytes()
    protocol = strict_json_loads(raw)
    expected_keys = {
        "schema", "status", "scope", "records", "clocks", "horizons", "contrasts",
        "chronology", "transforms_and_target", "features", "ridge_and_selection",
        "covariance", "scores", "reporting", "failure_policy", "artifacts",
        "source_conventions", "runtime_and_gate",
    }
    if not isinstance(protocol, dict) or set(protocol) != expected_keys:
        raise PreflightError("protocol top-level schema keys differ from the frozen strict contract")
    if protocol["schema"] != "toyoshima_pattern_window_protocol_v1" or protocol["status"] != "frozen_before_real_neural_decode":
        raise PreflightError("protocol schema or frozen status is incorrect")
    return protocol, hashlib.sha256(raw).hexdigest()


def _input_paths(sample_id: str) -> dict[str, Path]:
    return {
        "signal": DATA_ROOT / "calcium" / f"{sample_id}.npy",
        "labels": DATA_ROOT / "calcium_ids" / f"{sample_id}.txt",
        "stimulus": DATA_ROOT / "stimulus" / f"{sample_id}.npy",
        "trials": DATA_ROOT / "stimulus_trials" / f"{sample_id}.json",
        "manifest": DATA_ROOT / "manifest.csv",
    }


def _hash_paths(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    hashes: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise PreflightError(f"required source file is missing: {name}")
        hashes[name] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
    return hashes


def _npy_header(path: Path) -> tuple[list[int], str]:
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    shape, dtype = list(mapped.shape), str(mapped.dtype)
    del mapped
    return shape, dtype


def _manifest_record(path: Path, sample_id: str) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if str(row.get("sample_id")) == sample_id]
    if len(rows) != 1:
        raise PreflightError(f"manifest must contain exactly one sample_id={sample_id} row")
    return rows[0]


def _expected_trial_windows(n_frames: int, first_frame: Decimal, period_frames: Decimal) -> list[list[int]]:
    if period_frames <= 0:
        raise PreflightError("trial half-period must be positive")
    number = int(math.ceil((Decimal(n_frames) - first_frame) / period_frames)) + 1
    edges = [math.floor(first_frame + Decimal(k) * period_frames) for k in range(number)]
    windows: list[list[int]] = []
    for low, high in zip(edges[:-1], edges[1:]):
        low = max(0, min(n_frames, int(low)))
        high = max(0, min(n_frames, int(high)))
        if high > low:
            windows.append([low, high])
    return windows


def _legacy_identities(protocol: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    expected_sources = protocol["source_conventions"]["existing_code_sha256"]
    expected_protocols = {
        "pilot_protocol.json": protocol["source_conventions"]["pilot_protocol_sha256"],
        "replication_protocol.json": protocol["source_conventions"]["replication_protocol_sha256"],
    }
    source_paths = {
        "pilot_core.py": LEGACY_ROOTS["pilot"] / "pilot_core.py",
        "run_pilot.py": LEGACY_ROOTS["pilot"] / "run_pilot.py",
        "independent_replication.py": LEGACY_ROOTS["replication"] / "independent_replication.py",
    }
    protocol_paths = {
        "pilot_protocol.json": LEGACY_ROOTS["pilot"] / "protocol.json",
        "replication_protocol.json": LEGACY_ROOTS["replication"] / "protocol.json",
    }
    code_identities: dict[str, Any] = {}
    for name, path in source_paths.items():
        actual = sha256_file(path)
        if actual != expected_sources[name]:
            raise PreflightError(f"sealed legacy code identity changed: {name}")
        code_identities[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": actual}
    protocol_identities: dict[str, Any] = {}
    for name, path in protocol_paths.items():
        actual = sha256_file(path)
        if actual != expected_protocols[name]:
            raise PreflightError(f"sealed legacy protocol identity changed: {name}")
        protocol_identities[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": actual}
    return code_identities, protocol_identities


def inspect_record(protocol: Mapping[str, Any], protocol_sha: str, sample_id: str) -> dict[str, Any]:
    if sample_id not in protocol["records"]:
        raise PreflightError(f"sample_id={sample_id} is not one of the frozen records")
    record = protocol["records"][sample_id]
    paths = _input_paths(sample_id)
    input_hashes = _hash_paths(paths)
    for name, expected_sha in record["expected_input_hashes"].items():
        observed = input_hashes[name]
        if observed["sha256"] != expected_sha or observed["bytes"] != int(record["expected_input_bytes"][name]):
            raise PreflightError(f"raw source identity differs from frozen contract: sample{sample_id}/{name}")

    signal_shape, signal_dtype = _npy_header(paths["signal"])
    stimulus_shape, stimulus_dtype = _npy_header(paths["stimulus"])
    if signal_shape != record["signal_shape_channel_first"] or signal_dtype != record["signal_dtype"]:
        raise PreflightError(f"sample{sample_id} signal header mismatch: {signal_shape}/{signal_dtype}")
    if stimulus_shape != record["stimulus_shape"] or stimulus_dtype != record["stimulus_dtype"]:
        raise PreflightError(f"sample{sample_id} stored-input header mismatch: {stimulus_shape}/{stimulus_dtype}")
    labels = paths["labels"].read_text(encoding="utf-8").splitlines()
    if len(labels) != int(record["channels"]) or len(set(labels)) != len(labels) or any(not label.strip() for label in labels):
        raise PreflightError(f"sample{sample_id} literal labels are empty, duplicated, or wrong-count")

    manifest_row = _manifest_record(paths["manifest"], sample_id)
    exact_fields = {
        "sample_id": record["sample_id"],
        "animal": record["animal"],
        "origin": record["origin"],
        "condition": record["condition"],
        "sample_name": record["sample_name"],
        "anesthesia": record["anesthesia"],
    }
    for key, expected in exact_fields.items():
        if str(manifest_row[key]) != str(expected):
            raise PreflightError(f"sample{sample_id} manifest mismatch for {key}")
    if Decimal(manifest_row["rate_hz"]) != Decimal(str(record["rate_hz_exact"])):
        raise PreflightError(f"sample{sample_id} exact rate_hz differs from the frozen contract")
    if manifest_row["fps"] != record["manifest_fps_displayed"]:
        raise PreflightError(f"sample{sample_id} displayed manifest fps differs from the frozen contract")
    if int(manifest_row["frames"]) != int(record["frames"]) or signal_shape[1] != int(record["frames"]):
        raise PreflightError(f"sample{sample_id} frame count differs from frozen manifest/header")
    for key, expected in (
        ("dt_s", record["dt_s"]),
        ("stimulus_first_frame", record["analysis_phase_first_frame_manifest_rounded"]),
        ("stimulus_period_frames", record["analysis_phase_half_period_frames_manifest_rounded"]),
        ("stimulus_first_s", record["first_switch_seconds"]),
        ("stimulus_period_s", record["half_period_seconds"]),
    ):
        if Decimal(manifest_row[key]) != Decimal(str(expected)):
            raise PreflightError(f"sample{sample_id} manifest timing mismatch for {key}")

    exact_rate = Decimal(manifest_row["rate_hz"])
    exact_first = exact_rate * Decimal(manifest_row["stimulus_first_s"])
    exact_half = exact_rate * Decimal(manifest_row["stimulus_period_s"])
    stored_trials = strict_json_loads(paths["trials"].read_bytes())
    if not isinstance(stored_trials, list):
        raise PreflightError("stored trial intervals must be a JSON list")
    expected_trials = _expected_trial_windows(signal_shape[1], exact_first, exact_half)
    if stored_trials != expected_trials:
        raise PreflightError(f"sample{sample_id} stored intervals disagree with exact rate_hz x seconds")
    rounded_trials = _expected_trial_windows(
        signal_shape[1],
        Decimal(str(record["analysis_phase_first_frame_manifest_rounded"])),
        Decimal(str(record["analysis_phase_half_period_frames_manifest_rounded"])),
    )
    mismatch_indices = [index for index, (exact, rounded) in enumerate(zip(stored_trials, rounded_trials)) if exact != rounded]
    if len(stored_trials) != len(rounded_trials) or mismatch_indices != record["trial_rounding_mismatch_indices_zero_based"]:
        raise PreflightError(f"sample{sample_id} trial-clock mismatch indices differ from frozen contract")
    analysis_edges = core.cycle_edges(
        signal_shape[1],
        float(record["analysis_phase_first_frame_manifest_rounded"]),
        float(record["analysis_phase_half_period_frames_manifest_rounded"]),
    )
    exact_trial_edges = core.cycle_edges(signal_shape[1], float(exact_first), float(exact_half))
    frozen_edges = np.asarray(record["cycle_edges_frame"], dtype=np.int64)
    if not np.array_equal(analysis_edges, frozen_edges) or not np.array_equal(exact_trial_edges, frozen_edges):
        raise PreflightError(f"sample{sample_id} full-cycle edge clocks do not agree with frozen edges")
    if analysis_edges.size - 1 != int(record["expected_complete_cycle_count"]):
        raise PreflightError(f"sample{sample_id} complete-cycle count differs from frozen contract")

    legacy_code, legacy_protocols = _legacy_identities(protocol)
    current_code = {
        "pattern_window_core.py": {"path": (EXPERIMENT_DIR / "pattern_window_core.py").relative_to(ROOT).as_posix(), "sha256": sha256_file(EXPERIMENT_DIR / "pattern_window_core.py")},
        "run_pattern_window.py": {"path": (EXPERIMENT_DIR / "run_pattern_window.py").relative_to(ROOT).as_posix(), "sha256": sha256_file(EXPERIMENT_DIR / "run_pattern_window.py")},
    }
    bundle_components = {
        "inputs": input_hashes,
        "legacy_code": legacy_code,
        "legacy_protocols": legacy_protocols,
        "current_implementation": current_code,
    }
    bundle_json = json.dumps(bundle_components, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    bundle_sha = hashlib.sha256(bundle_json).hexdigest()
    return {
        "schema": "toyoshima_pattern_window_metadata_preflight_v1",
        "status": "metadata_header_labels_and_raw_hashes_verified_no_neural_numeric_decode",
        "real_neural_payload_decoded": False,
        "real_pca_or_target_computed": False,
        "protocol_sha256": protocol_sha,
        "source_bundle_sha256": bundle_sha,
        "source_identity": bundle_components,
        "record": {key: manifest_row[key] for key in (
            "sample_id", "animal", "origin", "condition", "rate_hz", "dt_s", "sample_name", "anesthesia",
            "fps", "stimulus_first_frame", "stimulus_first_s", "stimulus_period_frames", "stimulus_period_s", "frames",
        )},
        "signal_header": {"shape_channel_first": signal_shape, "dtype": signal_dtype},
        "literal_channel_count": len(labels),
        "literal_channel_labels_in_original_order": labels,
        "stored_input_header": {"shape": stimulus_shape, "dtype": stimulus_dtype},
        "trial_metadata_clock": {
            "first_frame_exact_rate_times_seconds": float(exact_first),
            "half_period_exact_rate_times_seconds": float(exact_half),
            "interval_count": len(stored_trials),
            "stored_trial_intervals_half_open": stored_trials,
            "rounded_manifest_interval_mismatch_indices_zero_based": mismatch_indices,
            "cycle_edges_frame_from_analysis_clock": analysis_edges.tolist(),
            "cycle_edges_frame_from_exact_trial_clock": exact_trial_edges.tolist(),
        },
        "analysis_phase_clock": {
            "rate_hz_exact": float(record["rate_hz_exact"]),
            "first_frame_manifest_rounded": float(record["analysis_phase_first_frame_manifest_rounded"]),
            "half_period_frames_manifest_rounded": float(record["analysis_phase_half_period_frames_manifest_rounded"]),
            "stored_u_nom_rebuild": False,
        },
        "preflight_read_boundary": "Signal .npy header and full-file bytes only; labels, manifest, stored-input .npy header and full-file bytes, and trial metadata inspected. No neural numeric array values, PCA, targets, or scores decoded/computed.",
        "raw_yfp_cfp_or_new_data_used": False,
    }


def create_preflights(protocol: Mapping[str, Any], protocol_sha: str) -> dict[str, str]:
    payloads = {
        sample_id: inspect_record(protocol, protocol_sha, sample_id)
        for sample_id in ("6", "4")
    }
    hashes: dict[str, str] = {}
    for sample_id, payload in payloads.items():
        path = PREFLIGHT_PATHS[sample_id]
        write_json_exclusive(path, payload)
        hashes[sample_id] = sha256_file(path)
    return hashes


def verify_saved_preflight(protocol: Mapping[str, Any], protocol_sha: str, sample_id: str) -> tuple[dict[str, Any], str]:
    path = PREFLIGHT_PATHS[sample_id]
    saved = strict_json_loads(path.read_bytes())
    current = inspect_record(protocol, protocol_sha, sample_id)
    if json.dumps(saved, sort_keys=True, allow_nan=False) != json.dumps(current, sort_keys=True, allow_nan=False):
        raise PreflightError(f"sample{sample_id} current metadata/source identities differ from frozen preflight")
    return current, sha256_file(path)


def _check_gate1_release(
    protocol: Mapping[str, Any],
    protocol_sha: str,
    sample_id: str,
    preflight_sha: str,
    source_bundle_sha: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if not RELEASE_PATH.is_file():
        raise PreflightError("frozen Gate1 candidate release manifest is missing")
    release_sha = sha256_file(RELEASE_PATH)
    if args.gate1_protocol_sha != protocol_sha:
        raise PreflightError("explicit Gate1 release protocol SHA does not match frozen protocol")
    if args.gate1_preflight_sha != preflight_sha:
        raise PreflightError("explicit Gate1 release preflight SHA does not match this record")
    if args.gate1_source_bundle_sha != source_bundle_sha:
        raise PreflightError("explicit Gate1 release source-bundle SHA does not match this record")
    if args.gate1_release_manifest_sha != release_sha:
        raise PreflightError("explicit Gate1 release-manifest SHA does not match frozen candidate manifest")
    release = strict_json_loads(RELEASE_PATH.read_bytes())
    if release.get("status") != "gate1_candidate_waiting_for_explicit_release":
        raise PreflightError("release manifest is not the frozen Gate1 candidate")
    if release.get("protocol_sha256") != protocol_sha:
        raise PreflightError("release manifest protocol SHA differs")
    if release.get("preflight_sha256", {}).get(sample_id) != preflight_sha:
        raise PreflightError("release manifest preflight SHA differs")
    if release.get("source_bundle_sha256", {}).get(sample_id) != source_bundle_sha:
        raise PreflightError("release manifest source-bundle SHA differs")
    implementation = release.get("implementation_sha256", {})
    for name, path in (
        ("pattern_window_core.py", EXPERIMENT_DIR / "pattern_window_core.py"),
        ("run_pattern_window.py", EXPERIMENT_DIR / "run_pattern_window.py"),
    ):
        if implementation.get(name) != sha256_file(path):
            raise PreflightError(f"implementation changed after Gate1 freeze: {name}")
    return {"release_manifest_sha256": release_sha, "protocol_sha256": protocol_sha}


def _save_npz_exclusive(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def run_record(sample_id: str, args: argparse.Namespace) -> dict[str, Any]:
    protocol, protocol_sha = read_protocol()
    pinned = protocol["runtime_and_gate"]["pinned_versions"]
    if (
        platform.python_version() != pinned["python"]
        or np.__version__ != pinned["numpy"]
        or scipy.__version__ != pinned["scipy"]
    ):
        raise PreflightError("Python/NumPy/SciPy runtime differs from the frozen Gate1 candidate")
    preflight, preflight_sha = verify_saved_preflight(protocol, protocol_sha, sample_id)
    gate_identity = _check_gate1_release(
        protocol,
        protocol_sha,
        sample_id,
        preflight_sha,
        preflight["source_bundle_sha256"],
        args,
    )
    if sample_id == "4":
        prior_receipt = EXPERIMENT_DIR / "runs" / "record6_pattern_window" / "run_receipt.json"
        prior_failure = EXPERIMENT_DIR / "runs" / "record6_pattern_window" / "run_failure.json"
        if not prior_receipt.is_file() and not prior_failure.is_file():
            raise PreflightError("sample6 run must complete or preserve failure before independent sample4 execution")

    run_dir = EXPERIMENT_DIR / "runs" / f"record{sample_id}_pattern_window"
    run_dir.mkdir(parents=True, exist_ok=False)
    started = {
        "schema": "toyoshima_pattern_window_run_started_v1",
        "status": "started_after_explicit_gate1_hash_match",
        "record_sample_id": sample_id,
        "protocol_sha256": protocol_sha,
        "preflight_sha256": preflight_sha,
        "source_bundle_sha256": preflight["source_bundle_sha256"],
        "gate1_release_identity": gate_identity,
        "neural_numeric_decode_started": False,
    }
    write_json_exclusive(run_dir / "run_started.json", started)
    stage = "source_load_after_gate1"
    neural_numeric_decode_started = False
    try:
        record = protocol["records"][sample_id]
        paths = _input_paths(sample_id)
        if _hash_paths(paths) != preflight["source_identity"]["inputs"]:
            raise PreflightError("raw source bytes changed immediately before neural payload load")
        signal = np.load(paths["signal"], allow_pickle=False)
        neural_numeric_decode_started = True
        if list(signal.shape) != record["signal_shape_channel_first"] or str(signal.dtype) != record["signal_dtype"]:
            raise PreflightError("signal changed after Gate1 hash verification")
        y = np.asarray(signal.T, dtype=np.float64)
        del signal
        labels = preflight["literal_channel_labels_in_original_order"]
        stimulus = np.load(paths["stimulus"], allow_pickle=False)
        if list(stimulus.shape) != record["stimulus_shape"] or str(stimulus.dtype) != record["stimulus_dtype"]:
            raise PreflightError("stored nominal input changed after Gate1 hash verification")
        u_nom = np.asarray(stimulus[0], dtype=np.float64)
        del stimulus
        stage = "real_pca_target_fit_and_score"
        results, fold_artifacts = core.analyze_record(y, u_nom, record, labels, protocol["chronology"]["outer_folds"])
        stage = "save_per_origin_and_replay_artifacts"
        artifact_index: dict[str, Any] = {}
        for (fold_index, horizon_name), arrays in sorted(fold_artifacts.items()):
            filename = f"outer_{fold_index}_{horizon_name}.npz"
            path = run_dir / filename
            _save_npz_exclusive(path, arrays)
            artifact_index[f"outer_{fold_index}/{horizon_name}"] = {
                "path": filename,
                "sha256": sha256_file(path),
                "bytes": int(path.stat().st_size),
                "array_names": sorted(arrays),
            }
        stage = "save_results"
        write_json_exclusive(run_dir / "results.json", {
            "schema": "toyoshima_pattern_window_results_v1",
            "status": results["status"],
            "record": results["record"],
            "horizons": results["horizons"],
            "folds": results["folds"],
            "contrast_summaries": results.get("contrast_summaries", {}),
            "neutral_phase_diagnostics": results.get("neutral_phase_diagnostics", {}),
            "artifact_index": artifact_index,
            "data_scope": "single-record independent refit; no cross-record parameters or channel mapping",
        })
        receipt = {
            "schema": "toyoshima_pattern_window_run_receipt_v1",
            "status": results["status"],
            "real_neural_numeric_payload_decoded": neural_numeric_decode_started,
            "real_pca_target_and_scores_computed": True,
            "run_id": run_dir.name,
            "protocol_sha256": protocol_sha,
            "preflight_sha256": preflight_sha,
            "source_bundle_sha256": preflight["source_bundle_sha256"],
            "gate1_release_identity": gate_identity,
            "source_hashes_at_run": preflight["source_identity"],
            "record": preflight["record"],
            "runtime": {
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "pca_solver": "numpy.linalg.eigh",
                "rng_bit_generator": "PCG64",
                "thread_limits": {name: os.environ.get(name) for name in THREAD_VARIABLES},
                "process_workers": 1,
            },
            "artifact_index": artifact_index,
            "explicit_contrasts": [f"record{sample_id}/H10", f"record{sample_id}/H30"],
        }
        write_json_exclusive(run_dir / "run_receipt.json", receipt)
        return receipt
    except Exception as error:
        failure = {
            "schema": "toyoshima_pattern_window_run_failure_v1",
            "status": "failed_preserved_no_automatic_retry",
            "record_sample_id": sample_id,
            "protocol_sha256": protocol_sha,
            "preflight_sha256": preflight_sha,
            "source_bundle_sha256": preflight["source_bundle_sha256"],
            "stage": stage,
            "neural_numeric_decode_started": neural_numeric_decode_started,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        write_json_exclusive(run_dir / "run_failure.json", failure)
        raise


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight_parser = subparsers.add_parser("preflight", help="metadata/header/hash-only source preflight")
    preflight_parser.set_defaults(command="preflight")
    run_parser = subparsers.add_parser("run", help="execute exactly one gated record")
    run_parser.add_argument("--sample-id", required=True, choices=("6", "4"))
    run_parser.add_argument("--gate1-protocol-sha", required=True)
    run_parser.add_argument("--gate1-preflight-sha", required=True)
    run_parser.add_argument("--gate1-source-bundle-sha", required=True)
    run_parser.add_argument("--gate1-release-manifest-sha", required=True)
    run_parser.set_defaults(command="run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        protocol, protocol_sha = read_protocol()
        if args.command == "preflight":
            preflight_hashes = create_preflights(protocol, protocol_sha)
            output = {
                "status": "metadata_only_preflights_created_no_neural_decode",
                "protocol_sha256": protocol_sha,
                "preflight_sha256": preflight_hashes,
            }
            print(json.dumps(output, indent=2, allow_nan=False))
            return 0
        receipt = run_record(args.sample_id, args)
        print(json.dumps(receipt, indent=2, allow_nan=False))
        return 0
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

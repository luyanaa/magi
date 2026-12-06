"""Metadata-only preflight and gate-protected single-record Card A runner."""
from __future__ import annotations

import os

# Set before importing the sealed NumPy/SciPy engine.
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _thread_var in THREAD_VARS:
    os.environ[_thread_var] = "1"

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
OLD_DIR = ROOT / "experiments" / "toyoshima_closure_pilot_round"
PROTOCOL_PATH = EXPERIMENT_DIR / "protocol.json"
PREFLIGHT_DEFAULT = EXPERIMENT_DIR / "preflight_record4.json"
CORE_PATH = OLD_DIR / "pilot_core.py"
SERIALIZER_PATH = OLD_DIR / "run_pilot.py"
PINNED_CORE_SHA256 = "e119304a44716b8847e46c932b5bc129cb516c67485d54c260ac455e568772fd"
PINNED_SERIALIZER_SHA256 = "dd6fef4e4708b3433adc73c8fa1c004587e9800cfab459948cb8fea960237ec6"


class PreflightError(RuntimeError):
    """A frozen metadata, hash, or execution-gate contract failed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_identity() -> dict[str, Any]:
    core_sha = sha256_file(CORE_PATH)
    serializer_sha = sha256_file(SERIALIZER_PATH)
    if core_sha != PINNED_CORE_SHA256 or serializer_sha != PINNED_SERIALIZER_SHA256:
        raise PreflightError("sealed Card A engine or model serializer differs from its supplied read-only pin")
    components = {
        "independent_runner": {
            "path": "experiments/toyoshima_independent_replication_round/independent_replication.py",
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "card_a_engine": {
            "path": "experiments/toyoshima_closure_pilot_round/pilot_core.py",
            "sha256": core_sha,
        },
        "model_serializer": {
            "path": "experiments/toyoshima_closure_pilot_round/run_pilot.py",
            "sha256": serializer_sha,
        },
    }
    canonical = json.dumps(components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"components": components, "source_bundle_sha256": hashlib.sha256(canonical).hexdigest()}


# Verify the read-only code pins before importing either module.
_SOURCE_IDENTITY = _source_identity()
sys.path.insert(0, str(OLD_DIR))
import run_pilot as _sealed_serializer  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from pilot_core import BASE_SEED, GaussianRidge, Schedule, cycle_edges, lag_frames, run_card_a  # noqa: E402

THREAD_LIMITS = {name: "1" for name in THREAD_VARS}


def _owned_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    try:
        relative = resolved.relative_to(EXPERIMENT_DIR.resolve())
    except ValueError as error:
        raise PreflightError("output and receipt paths must stay inside the independent replication root") from error
    if not relative.parts or "review" in relative.parts:
        raise PreflightError("this runner cannot write at its root or anywhere inside review/")
    return resolved


def _write_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    _sealed_serializer.write_json_exclusive(path, payload)


def _read_protocol() -> tuple[dict[str, Any], str]:
    raw = PROTOCOL_PATH.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _record(rows: list[dict[str, str]], sample_id: str) -> dict[str, str]:
    found = [row for row in rows if str(row.get("sample_id")) == sample_id]
    if len(found) != 1:
        raise PreflightError(f"manifest must contain exactly one sample_id={sample_id} row")
    return found[0]


def _input_paths(protocol: Mapping[str, Any]) -> dict[str, Path]:
    names = protocol["source"]["paths"]
    return {name: DATA_ROOT / relative for name, relative in names.items()}


def _hash_inputs(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    hashes: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise PreflightError(f"required local input is missing: {name}")
        hashes[name] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
    return hashes


def _npy_header(path: Path) -> tuple[list[int], str]:
    # mmap reads only the .npy header; this function never indexes array values.
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    shape, dtype = list(array.shape), str(array.dtype)
    del array
    return shape, dtype


def _expected_trial_windows(n_frames: int, first_frame: float, half_period_frames: float) -> list[list[int]]:
    start = float(first_frame)
    period = float(half_period_frames)
    edges = [math.floor(start + k * period) for k in range(int(math.ceil((n_frames - start) / period)) + 1)]
    windows = []
    for low, high in zip(edges[:-1], edges[1:]):
        low = max(0, min(n_frames, int(low)))
        high = max(0, min(n_frames, int(high)))
        if high > low:
            windows.append([low, high])
    return windows


def _selection_audit(rows: list[dict[str, str]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    selection = protocol["selection"]
    reference = _record(rows, str(selection["baseline_sample_id"]))
    reference_rate = Decimal(reference["rate_hz"])
    if reference_rate != Decimal(str(selection["reference_rate_hz"])):
        raise PreflightError("selection baseline rate differs from the frozen exact record-6 rate")
    candidate_rows = []
    for row in rows:
        if (
            row["origin"] != reference["origin"]
            or row["condition"] != reference["condition"]
            or row["anesthesia"] != str(selection["anesthesia"])
            or row["animal"] == reference["animal"]
            or Decimal(row["stimulus_first_s"]) != Decimal(str(selection["first_switch_seconds"]))
            or Decimal(row["stimulus_period_s"]) != Decimal(str(selection["half_period_seconds"]))
        ):
            continue
        sample_id = str(row["sample_id"])
        path = DATA_ROOT / "calcium" / f"{sample_id}.npy"
        shape, _dtype = _npy_header(path)
        if len(shape) != 2:
            raise PreflightError(f"candidate sample_id={sample_id} signal header is not rank two")
        rate = Decimal(row["rate_hz"])
        full_precision_first = float(rate * Decimal(row["stimulus_first_s"]))
        full_precision_half_period = float(rate * Decimal(row["stimulus_period_s"]))
        cycle_count = int(cycle_edges(int(shape[1]), full_precision_first, full_precision_half_period).size - 1)
        candidate_rows.append({
            "sample_id": sample_id,
            "animal": str(row["animal"]),
            "sample_name": row["sample_name"],
            "rate_hz": row["rate_hz"],
            "abs_rate_diff": str(abs(rate - reference_rate)),
            "signal_shape": shape,
            "complete_60s_cycles": cycle_count,
            "eligible": cycle_count >= int(selection["minimum_complete_cycles"]),
        })
    if candidate_rows != selection["expected_candidate_audit_header_only"]:
        raise PreflightError("header-only candidate audit differs from the frozen verified metadata contract")
    eligible = [row for row in candidate_rows if row["eligible"]]
    eligible.sort(key=lambda row: (Decimal(row["abs_rate_diff"]), int(row["sample_id"])))
    if [row["sample_id"] for row in eligible] != selection["expected_eligible_order"]:
        raise PreflightError("eligible candidate ranking differs from the frozen verified metadata contract")
    if not eligible:
        raise PreflightError("metadata selection rule produced no eligible physical-animal candidate")
    winner = eligible[0]
    if winner["sample_id"] != str(selection["frozen_sample_id"]) or winner["animal"] != str(selection["frozen_animal"]):
        raise PreflightError("metadata selection winner differs from frozen record 4; no substitute is permitted")
    return {
        "baseline_sample_id": str(selection["baseline_sample_id"]),
        "baseline_animal": str(reference["animal"]),
        "eligibility_clock": "exact candidate rate_hz multiplied by manifest first-switch and half-period seconds",
        "eligible_candidates_ranked": eligible,
        "metadata_candidates_including_ineligible": candidate_rows,
        "winner_sample_id": winner["sample_id"],
        "winner_animal": winner["animal"],
    }


def _precision_tolerance(raw: str) -> tuple[int, float]:
    token = raw.strip()
    places = len(token.partition(".")[2]) if "." in token else 0
    return places, 0.5 * (10.0 ** (-places)) + 1e-12


def _assert_close(observed: float, expected: float, field: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=tolerance):
        raise PreflightError(f"manifest contract mismatch for {field}: expected {expected!r}, got {observed!r}")


def preflight(output_path: Path) -> dict[str, Any]:
    output_path = _owned_path(output_path)
    protocol, protocol_sha = _read_protocol()
    if protocol.get("status") != "frozen_pre_target_card_a_only":
        raise PreflightError("protocol must be frozen after independent metadata review before preflight")
    source_identity = _source_identity()
    if source_identity != _SOURCE_IDENTITY:
        raise PreflightError("runner or sealed analysis source changed after process initialization")
    paths = _input_paths(protocol)
    input_hashes = _hash_inputs(paths)
    if input_hashes != protocol["source"]["input_hashes"]:
        raise PreflightError("selected-record input hashes differ from the frozen protocol")
    rows = _manifest_rows(paths["manifest"])
    selection = _selection_audit(rows, protocol)
    record = _record(rows, str(protocol["source"]["sample_id"]))
    source = protocol["source"]
    expected_record = source["expected_manifest"]
    for key in ("sample_id", "animal", "origin", "condition", "anesthesia", "sample_name"):
        if str(record[key]) != str(expected_record[key]):
            raise PreflightError(f"manifest structural mismatch for {key}")
    signal_shape, signal_dtype = _npy_header(paths["signal"])
    if signal_shape != source["expected_signal_shape"] or signal_dtype != source["expected_signal_dtype"]:
        raise PreflightError(f"selected signal header mismatch: shape={signal_shape}, dtype={signal_dtype}")
    if signal_shape[1] != int(source["expected_manifest"]["frames"]):
        raise PreflightError("selected signal header frame count differs from its frozen manifest value")
    fps = float(source["fps"])
    rate_hz = float(record["rate_hz"])
    if rate_hz != fps:
        raise PreflightError("frozen fps must equal this record's exact manifest rate_hz")
    manifest_fps = float(record["fps"])
    fps_places, fps_tolerance = _precision_tolerance(record["fps"])
    if abs(manifest_fps - fps) > fps_tolerance:
        raise PreflightError("manifest fps differs from frozen exact rate beyond its displayed decimal precision")
    for key, expected in (("dt_s", source["dt_s"]), ("stimulus_first_frame", source["first_frame"]), ("stimulus_period_frames", source["half_period_frames"]), ("stimulus_first_s", source["first_switch_seconds"]), ("stimulus_period_s", source["half_period_seconds"])):
        _assert_close(float(record[key]), float(expected), key)
    if int(record["frames"]) != int(source["expected_manifest"]["frames"]):
        raise PreflightError("manifest frame count differs from the frozen record contract")
    labels = paths["labels"].read_text(encoding="utf-8").splitlines()
    if labels != source["expected_label_order"]:
        raise PreflightError("literal channel labels or row order differ from the frozen record contract")
    if len(set(labels)) != len(labels) or any(not label.strip() for label in labels):
        raise PreflightError("literal channel labels are empty or non-unique")
    stimulus_shape, stimulus_dtype = _npy_header(paths["stimulus"])
    if stimulus_shape != source["expected_stimulus_shape"] or stimulus_dtype != source["expected_stimulus_dtype"]:
        raise PreflightError("stored nominal stimulus header differs from the frozen contract")
    trials = json.loads(paths["trials"].read_text(encoding="utf-8"))
    trial_clock = source["trial_clock"]
    full_precision_first = fps * float(source["first_switch_seconds"])
    full_precision_half_period = fps * float(source["half_period_seconds"])
    _assert_close(full_precision_first, float(trial_clock["first_frame_full_precision"]), "full-precision trial first frame")
    _assert_close(full_precision_half_period, float(trial_clock["half_period_frames_full_precision"]), "full-precision trial half-period")
    expected_trials = _expected_trial_windows(signal_shape[1], full_precision_first, full_precision_half_period)
    if trials != expected_trials:
        raise PreflightError("stored frame-index trials disagree with the exact rate_hz-times-seconds trial clock")
    rounded_trials = _expected_trial_windows(signal_shape[1], float(source["first_frame"]), float(source["half_period_frames"]))
    rounding_mismatch_indices = [index for index, (exact, rounded) in enumerate(zip(trials, rounded_trials)) if exact != rounded]
    if len(trials) != len(rounded_trials) or rounding_mismatch_indices != trial_clock["rounded_manifest_mismatch_indices_zero_based"]:
        raise PreflightError("trial-clock rounding difference differs from the frozen metadata contract")
    if len(trials) != int(trial_clock["expected_interval_count"]):
        raise PreflightError("stored nominal trial interval count differs from the frozen metadata contract")
    edges = cycle_edges(signal_shape[1], float(source["first_frame"]), float(source["half_period_frames"]))
    edge_list = edges.astype(int).tolist()
    if edge_list != protocol["chronology"]["cycle_boundaries_frames"] or edges.size - 1 != 17:
        raise PreflightError("selected record does not match the frozen 17-cycle Card A support")
    buffer_length = int(math.ceil(fps * 60.0)) + 1
    if buffer_length != int(protocol["state_and_features"]["buffer_length_frames"]):
        raise PreflightError("selected-record native full-cycle buffer length differs from the frozen contract")
    frozen_lags = protocol["state_and_features"]["record6_lags_frames_from_current"]
    if lag_frames(buffer_length).astype(int).tolist() != frozen_lags:
        raise PreflightError("sealed Card A engine tap list differs from the frozen full-buffer contract")
    fold_support = []
    for fold in protocol["chronology"]["outer_folds"]:
        train_stop = int(fold["train_cycle_prefix"][1])
        start_cycle, stop_cycle = map(int, fold["heldout_cycles"])
        fold_support.append({
            "id": str(fold["id"]),
            "train_prefix_cycles": [0, train_stop],
            "train_prefix_frames": [int(edges[0]), int(edges[train_stop])],
            "heldout_cycles": [start_cycle, stop_cycle],
            "heldout_frames": [int(edges[start_cycle]), int(edges[stop_cycle])],
        })
    result = {
        "schema": "toyoshima_independent_replication_preflight_v1",
        "status": "metadata_header_and_hash_preflight_complete_no_calcium_payload_read",
        "real_target_payload_evaluated": False,
        "neural_numeric_payload_decoded": False,
        "protocol_sha256": protocol_sha,
        "source_identity": source_identity,
        "selection_audit": selection,
        "record": {key: record[key] for key in ("sample_id", "animal", "origin", "condition", "rate_hz", "dt_s", "sample_name", "anesthesia", "fps", "stimulus_first_frame", "stimulus_first_s", "stimulus_period_frames", "stimulus_period_s", "frames")},
        "fps_precision_check": {"exact_rate_hz_used": fps, "manifest_fps_value": manifest_fps, "manifest_fps_decimal_places": fps_places, "allowed_rounding_tolerance_hz": fps_tolerance, "passed": True},
        "signal_header": {"shape": signal_shape, "dtype": signal_dtype, "literal_label_count": len(labels), "labels_unique": True},
        "all_literal_channel_labels_in_row_order": labels,
        "nominal_schedule": {
            "stimulus_header_shape": stimulus_shape,
            "stimulus_header_dtype": stimulus_dtype,
            "trial_interval_count": len(trials),
            "trial_intervals_half_open": trials,
            "analysis_phase_clock": {
                "fps_exact_rate_hz": fps,
                "first_frame_manifest_rounded": float(source["first_frame"]),
                "half_period_frames_manifest_rounded": float(source["half_period_frames"]),
                "recipe": "preserve the original record-6 Schedule recipe; nominal phase features use the displayed manifest frame fields and the stored u_nom array",
            },
            "trial_metadata_clock": {
                "first_frame_full_precision": full_precision_first,
                "half_period_frames_full_precision": full_precision_half_period,
                "recipe": "exact rate_hz multiplied by nominal first-switch and half-period seconds; used for stored trial interval validation and metadata eligibility only",
                "stored_trial_count": len(trials),
                "rounded_manifest_mismatch_indices_zero_based": rounding_mismatch_indices,
                "rounding_difference_note": "the two clocks produce identical complete-cycle edges but differ by one frame at trial interval indices 20 and 21",
            },
            "full_cycle_boundaries_frames": edge_list,
            "complete_full_cycle_count": int(edges.size - 1),
            "buffer_length_frames": buffer_length,
            "frame_clock_semantics": source["frame_clock"],
            "stimulus_semantics": source["stimulus_semantics"],
        },
        "outer_support": fold_support,
        "full_file_sha256_and_bytes": input_hashes,
        "preflight_read_boundary": "selected neural signal .npy header and full-file hashing only; candidate neural files were header-mapped only for metadata eligibility; labels, manifest, nominal stimulus header, and trial metadata inspected; no neural numeric payload or amplitude summary was decoded",
        "raw_yfp_cfp_movies_or_channels_read": False,
        "cross_animal_parameter_or_channel_transfer": False,
    }
    _write_exclusive(output_path, result)
    return result


def _run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise PreflightError("run-id must contain 1-48 ASCII letters, digits, underscores, or hyphens")
    return _owned_path(EXPERIMENT_DIR / "runs" / run_id)


def run_card_a_once(run_id: str, preflight_path: Path, gate_protocol_sha: str, gate_source_sha: str, gate_preflight_sha: str) -> dict[str, Any]:
    run_dir: Path | None = None
    stage = "gate"
    target_payload_decoded = False
    try:
        protocol, protocol_sha = _read_protocol()
        if protocol.get("status") != "frozen_pre_target_card_a_only":
            raise PreflightError("actual Card A execution requires the independently reviewed frozen protocol")
        source_identity = _source_identity()
        if protocol_sha != gate_protocol_sha:
            raise PreflightError("gate protocol SHA does not match the frozen protocol")
        if source_identity["source_bundle_sha256"] != gate_source_sha:
            raise PreflightError("gate source SHA does not match this runner and sealed analysis source")
        preflight_path = _owned_path(preflight_path)
        if not preflight_path.is_file() or sha256_file(preflight_path) != gate_preflight_sha:
            raise PreflightError("gate preflight SHA does not match the frozen metadata receipt")
        preflight_receipt = json.loads(preflight_path.read_text(encoding="utf-8"))
        if preflight_receipt.get("protocol_sha256") != protocol_sha or preflight_receipt.get("source_identity") != source_identity:
            raise PreflightError("preflight receipt was made for different protocol or source hashes")
        paths = _input_paths(protocol)
        current_hashes = _hash_inputs(paths)
        if current_hashes != preflight_receipt.get("full_file_sha256_and_bytes") or current_hashes != protocol["source"]["input_hashes"]:
            raise PreflightError("a frozen input file changed since metadata preflight")
        run_dir = _run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=False)
        record = preflight_receipt["record"]
        _write_exclusive(run_dir / "run_started.json", {
            "schema": "toyoshima_independent_replication_attempt_v1",
            "status": "gate_passed_target_load_not_yet_started",
            "run_id": run_id,
            "protocol_sha256": protocol_sha,
            "source_identity": source_identity,
            "preflight_sha256": gate_preflight_sha,
            "input_full_file_sha256_and_bytes": current_hashes,
            "record": record,
            "target_payload_load_at_receipt": "not_yet_started",
        })
        stage = "signal_load"
        source = protocol["source"]
        signal = np.load(paths["signal"], allow_pickle=False)
        target_payload_decoded = True
        if list(signal.shape) != source["expected_signal_shape"] or str(signal.dtype) != source["expected_signal_dtype"]:
            raise PreflightError("signal header changed after hash verification")
        y = np.asarray(signal.T, dtype=np.float64)
        del signal
        if y.shape != (int(source["expected_manifest"]["frames"]), len(source["expected_label_order"])):
            raise PreflightError("loaded signal dimensions differ from the frozen all-channel contract")
        if not np.all(np.isfinite(y)):
            raise PreflightError("processed signal contains nonfinite values; no rows or channels are dropped")
        stage = "schedule_load"
        stimulus = np.load(paths["stimulus"], allow_pickle=False)
        if list(stimulus.shape) != source["expected_stimulus_shape"] or str(stimulus.dtype) != source["expected_stimulus_dtype"]:
            raise PreflightError("nominal stimulus array changed after hash verification")
        if not np.all(np.isfinite(stimulus)):
            raise PreflightError("stored nominal stimulus contains nonfinite values")
        schedule = Schedule(
            fps=float(source["fps"]),
            first_frame=float(source["first_frame"]),
            half_period_frames=float(source["half_period_frames"]),
            stimulus=stimulus[0].astype(np.float64),
            full_cycle_frames=2.0 * float(source["half_period_frames"]),
        )
        del stimulus
        stage = "card_a_fit_and_score"
        started = time.time()
        result, models = run_card_a(y, schedule, protocol)
        elapsed = round(time.time() - started, 3)
        stage = "model_bundle_save"
        _sealed_serializer._save_model_bundle(run_dir, models)
        stage = "result_save"
        receipt = {
            "schema": "toyoshima_independent_replication_card_a_receipt_v1",
            "card": "A",
            "status": result["status"],
            "target_evaluation": True,
            "run_id": run_id,
            "protocol_sha256": protocol_sha,
            "source_identity": source_identity,
            "preflight_sha256": gate_preflight_sha,
            "runtime": {
                "python_version": sys.version.split()[0],
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "thread_limits": THREAD_LIMITS,
                "process_workers": 1,
                "random_seed": BASE_SEED,
                "elapsed_seconds_fit_and_score": elapsed,
            },
            "record": record,
            "cycle_boundaries_frames": preflight_receipt["nominal_schedule"]["full_cycle_boundaries_frames"],
            "literal_channel_count": int(y.shape[1]),
            "one_step_new_vector_dimension": int(y.shape[1]),
            "direct_two_frame_new_vector_dimension": int(2 * y.shape[1]),
            "all_literal_channels_retained": True,
            "cross_animal_parameter_or_channel_transfer": False,
            "input_full_file_sha256_and_bytes": current_hashes,
            "result": result,
        }
        _write_exclusive(run_dir / "card_A.json", receipt)
        return {
            "status": result["status"],
            "run_id": run_id,
            "result_path": (run_dir / "card_A.json").relative_to(ROOT).as_posix(),
            "protocol_sha256": protocol_sha,
            "source_bundle_sha256": source_identity["source_bundle_sha256"],
            "target_evaluation": True,
        }
    except Exception as error:
        if run_dir is not None:
            failure_path = run_dir / "failure.json"
            if not failure_path.exists():
                try:
                    _write_exclusive(failure_path, {
                        "schema": "toyoshima_independent_replication_failure_v1",
                        "status": "failed_attempt_preserved_no_automatic_retry",
                        "run_id": run_id,
                        "stage": stage,
                        "target_payload_decoded": target_payload_decoded,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })
                except Exception:
                    pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight_parser = subparsers.add_parser("preflight", help="inspect metadata, headers, schedule, and hashes without decoding neural values")
    preflight_parser.add_argument("--output", type=Path, default=PREFLIGHT_DEFAULT)
    run_parser = subparsers.add_parser("run-card-a", help="run Card A once after exact protocol, source, and preflight gates")
    run_parser.add_argument("--run-id", required=True)
    run_parser.add_argument("--preflight", type=Path, default=PREFLIGHT_DEFAULT)
    run_parser.add_argument("--gate-protocol-sha", required=True)
    run_parser.add_argument("--gate-source-sha", required=True)
    run_parser.add_argument("--gate-preflight-sha", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            result = preflight(args.output)
            print(json.dumps({
                "status": result["status"],
                "output": args.output.resolve().relative_to(EXPERIMENT_DIR.resolve()).as_posix(),
                "protocol_sha256": result["protocol_sha256"],
                "source_bundle_sha256": result["source_identity"]["source_bundle_sha256"],
                "selected_signal_sha256": result["full_file_sha256_and_bytes"]["signal"]["sha256"],
                "selected_record": result["record"]["sample_id"],
                "selected_channel_count": result["signal_header"]["literal_label_count"],
                "complete_cycles": result["nominal_schedule"]["complete_full_cycle_count"],
                "neural_numeric_payload_decoded": False,
            }, ensure_ascii=False))
        else:
            result = run_card_a_once(args.run_id, args.preflight, args.gate_protocol_sha, args.gate_source_sha, args.gate_preflight_sha)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

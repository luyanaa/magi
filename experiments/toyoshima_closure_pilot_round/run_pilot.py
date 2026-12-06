"""Preflight, synthetic proof, and gate-protected A→B→C execution CLI."""
from __future__ import annotations

import os

# This must run before NumPy/SciPy import in pilot_core.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy

from pilot_core import (
    BASE_SEED,
    GaussianRidge,
    Schedule,
    cycle_edges,
    lag_frames,
    run_card_a,
    run_card_b,
    run_card_c,
)

ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = Path(__file__).resolve().parent
PROTOCOL_PATH = PILOT_DIR / "protocol.json"
PREFLIGHT_PATH = PILOT_DIR / "preflight_record6.json"
DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
THREAD_LIMITS = {
    name: "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
}


class PreflightError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _pilot_output_path(path: Path) -> Path:
    root = PILOT_DIR.resolve()
    resolved = path.expanduser().resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise PreflightError("output path must stay inside the owned pilot root") from error
    if not relative.parts or "review" in relative.parts:
        raise PreflightError("output path must stay outside review/ and inside the owned pilot root")
    return resolved
def write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
        handle.write("\n")


def read_protocol() -> tuple[dict[str, Any], str]:
    raw = PROTOCOL_PATH.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _manifest_record(manifest: Path, sample_id: str) -> dict[str, str]:
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if str(row.get("sample_id")) == sample_id]
    if len(rows) != 1:
        raise PreflightError(f"manifest must contain exactly one sample_id={sample_id} row")
    return rows[0]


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


def _input_paths() -> dict[str, Path]:
    return {
        "signal": DATA_ROOT / "calcium" / "6.npy",
        "labels": DATA_ROOT / "calcium_ids" / "6.txt",
        "stimulus": DATA_ROOT / "stimulus" / "6.npy",
        "trials": DATA_ROOT / "stimulus_trials" / "6.json",
        "manifest": DATA_ROOT / "manifest.csv",
    }


def _hash_inputs(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    output = {}
    for name, path in paths.items():
        if not path.is_file():
            raise PreflightError(f"required local input is missing: {name}")
        output[name] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
    return output


def preflight(output_path: Path) -> dict[str, Any]:
    output_path = _pilot_output_path(output_path)
    protocol, protocol_sha = read_protocol()
    paths = _input_paths()
    record = _manifest_record(paths["manifest"], str(protocol["source"]["sample_id"]))
    source = protocol["source"]
    expected = {
        "sample_id": str(source["sample_id"]),
        "animal": str(source["animal"]),
        "frames": int(source["expected_signal_shape"][1]),
        "fps": float(source["fps"]),
        "stimulus_first_frame": float(source["stimulus_first_frame"]),
        "stimulus_period_frames": float(source["stimulus_period_frames_half_cycle"]),
    }
    observed = {
        "sample_id": str(record["sample_id"]),
        "animal": str(record["animal"]),
        "frames": int(record["frames"]),
        "fps": float(record["fps"]),
        "stimulus_first_frame": float(record["stimulus_first_frame"]),
        "stimulus_period_frames": float(record["stimulus_period_frames"]),
        "stimulus_period_seconds": float(record["stimulus_period_s"]),
    }
    for key in ("sample_id", "animal", "frames"):
        if observed[key] != expected[key]:
            raise PreflightError(f"manifest structural mismatch for {key}: expected {expected[key]!r}, got {observed[key]!r}")
    fps_token = str(record["fps"]).strip()
    fps_decimal_places = len(fps_token.partition(".")[2]) if "." in fps_token else 0
    fps_manifest_tolerance = 0.5 * (10.0 ** (-fps_decimal_places)) + 1e-12
    if abs(observed["fps"] - expected["fps"]) > fps_manifest_tolerance:
        raise PreflightError(
            f"manifest timing mismatch for fps beyond its {fps_decimal_places}-decimal precision: "
            f"expected {expected['fps']!r}, got {observed['fps']!r}"
        )
    for key in ("stimulus_first_frame", "stimulus_period_frames"):
        if not math.isclose(observed[key], expected[key], rel_tol=0.0, abs_tol=1e-12):
            raise PreflightError(f"manifest timing mismatch for {key}: expected {expected[key]!r}, got {observed[key]!r}")
    if not math.isclose(observed["stimulus_period_seconds"], float(source["stimulus_period_seconds_half_cycle"]), rel_tol=0.0, abs_tol=1e-12):
        raise PreflightError("manifest half-switch duration differs from the frozen protocol")

    # Map only the .npy header here: do not read/calibrate/evaluate calcium payload values.
    signal_header = np.load(paths["signal"], mmap_mode="r", allow_pickle=False)
    signal_shape = list(signal_header.shape)
    signal_dtype = str(signal_header.dtype)
    del signal_header
    if signal_shape != source["expected_signal_shape"] or signal_dtype != source["expected_signal_dtype"]:
        raise PreflightError(f"signal header mismatch: shape={signal_shape}, dtype={signal_dtype}")
    labels = paths["labels"].read_text(encoding="utf-8").splitlines()
    if len(labels) != int(source["expected_label_count"]) or any(not label.strip() for label in labels):
        raise PreflightError("literal label count/emptiness mismatch")
    if len(set(labels)) != len(labels):
        raise PreflightError("literal channel labels are not unique")

    # The small nominal schedule is an allowed input; record its complete file hash and support.
    stimulus = np.load(paths["stimulus"], allow_pickle=False)
    if list(stimulus.shape) != source["expected_stimulus_shape"] or str(stimulus.dtype) != source["expected_stimulus_dtype"]:
        raise PreflightError("nominal stimulus array shape/dtype mismatch")
    if not np.all(np.isfinite(stimulus)):
        raise PreflightError("stored nominal stimulus contains nonfinite values")
    trials = json.loads(paths["trials"].read_text(encoding="utf-8"))
    if trials != _expected_trial_windows(observed["frames"], observed["stimulus_first_frame"], observed["stimulus_period_frames"]):
        raise PreflightError("stored frame-index trials disagree with the record-specific nominal schedule")
    actual_edges = cycle_edges(observed["frames"], observed["stimulus_first_frame"], observed["stimulus_period_frames"])
    if actual_edges.size - 1 != int(protocol["chronology"]["cycle_count"]):
        raise PreflightError("complete nominal cycle count differs from the frozen protocol")
    frozen_edges = protocol["chronology"].get("cycle_boundaries_frames")
    if frozen_edges is not None and list(map(int, frozen_edges)) != actual_edges.astype(int).tolist():
        raise PreflightError("actual nominal cycle boundaries differ from frozen protocol")

    hashes = _hash_inputs(paths)
    fold_support = []
    for fold in protocol["chronology"]["outer_folds"]:
        train_stop = int(fold["train_cycle_prefix"][1])
        start_cycle, stop_cycle = map(int, fold["heldout_cycles"])
        fold_support.append({
            "id": fold["id"],
            "train_prefix_cycles": [0, train_stop],
            "train_prefix_frames": [int(actual_edges[0]), int(actual_edges[train_stop])],
            "heldout_cycles": [start_cycle, stop_cycle],
            "heldout_frames": [int(actual_edges[start_cycle]), int(actual_edges[stop_cycle])],
            "one_step_heldout_target_frames": [int(actual_edges[start_cycle]), int(actual_edges[stop_cycle])],
            "direct2_heldout_y1_start_frame": int(actual_edges[start_cycle]),
            "direct2_heldout_y1_last_frame_inclusive": int(actual_edges[stop_cycle] - 2),
        })
    result = {
        "schema": "toyoshima_closure_pilot_preflight_v1",
        "status": "structural_preflight_and_full_hash_complete_no_calcium_payload_read",
        "real_target_payload_evaluated": False,
        "protocol_sha256": protocol_sha,
        "data_root_relative_to_repo": "../data_ladder/c_elegans_salt",
        "record": observed,
        "nominal_schedule_parameters_used": {
            "fps": expected["fps"],
            "manifest_fps_value": observed["fps"],
            "manifest_fps_decimal_places": fps_decimal_places,
            "first_frame": expected["stimulus_first_frame"],
            "half_cycle_frames": expected["stimulus_period_frames"],
            "half_cycle_seconds": float(source["stimulus_period_seconds_half_cycle"]),
        },
        "signal_header": {"shape": signal_shape, "dtype": signal_dtype, "literal_label_count": len(labels), "labels_unique": True},
        "all_literal_channel_labels_in_row_order": labels,
        "nominal_schedule": {
            "stimulus_shape": list(stimulus.shape),
            "stimulus_dtype": str(stimulus.dtype),
            "stimulus_frames": int(stimulus.shape[1]),
            "stimulus_min": float(np.min(stimulus)),
            "stimulus_max": float(np.max(stimulus)),
            "trial_intervals_half_open": trials,
            "trial_interval_count": len(trials),
            "full_cycle_boundaries_frames": actual_edges.astype(int).tolist(),
            "complete_full_cycle_count": int(actual_edges.size - 1),
            "buffer_length_frames": int(math.ceil(observed["fps"] * 60.0)) + 1,
            "frame_clock_semantics": source["frame_clock"],
            "stimulus_semantics": source["stimulus_semantics"],
        },
        "outer_support": fold_support,
        "full_file_sha256_and_bytes": hashes,
        "preflight_read_boundary": "signal .npy header only plus full-file byte hashing; labels/manifest/stored nominal schedule and trial metadata; no calcium numeric payload was loaded or scored",
        "raw_yfp_cfp_movies_or_channels_read": False,
        "record3_substitution": False,
    }
    write_json_exclusive(output_path, result)
    return result


def _verified_inputs(preflight_path: Path, expected_protocol_sha: str) -> tuple[np.ndarray, Schedule, dict[str, Any], dict[str, Any]]:
    protocol, protocol_sha = read_protocol()
    if protocol_sha != expected_protocol_sha:
        raise PreflightError("gate1-protocol SHA does not match the frozen protocol file")
    if not preflight_path.is_file():
        raise PreflightError("record-6 preflight receipt is required before target evaluation")
    preflight_receipt = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight_receipt.get("protocol_sha256") != protocol_sha:
        raise PreflightError("preflight receipt was made for a different protocol SHA")
    paths = _input_paths()
    current_hashes = _hash_inputs(paths)
    if current_hashes != preflight_receipt.get("full_file_sha256_and_bytes"):
        raise PreflightError("one or more full-file input SHA-256 values/byte sizes changed since preflight")
    record = _manifest_record(paths["manifest"], str(protocol["source"]["sample_id"]))
    signal = np.load(paths["signal"], allow_pickle=False)
    if list(signal.shape) != protocol["source"]["expected_signal_shape"] or str(signal.dtype) != protocol["source"]["expected_signal_dtype"]:
        raise PreflightError("signal header changed after preflight")
    y = np.asarray(signal.T, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise PreflightError("record-6 processed signal contains nonfinite values; no rows/channels are dropped")
    labels = paths["labels"].read_text(encoding="utf-8").splitlines()
    if labels != preflight_receipt["all_literal_channel_labels_in_row_order"]:
        raise PreflightError("literal channel order changed after preflight")
    stimulus = np.load(paths["stimulus"], allow_pickle=False)
    if stimulus.shape != (1, y.shape[0]) or stimulus.dtype != np.float32:
        raise PreflightError("stored nominal stimulus shape/dtype changed after preflight")
    source = protocol["source"]
    schedule = Schedule(
        fps=float(source["fps"]),
        first_frame=float(source["stimulus_first_frame"]),
        half_period_frames=float(source["stimulus_period_frames_half_cycle"]),
        stimulus=stimulus[0].astype(np.float64),
        full_cycle_frames=2.0 * float(source["stimulus_period_frames_half_cycle"]),
    )
    runtime = {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "thread_limits": THREAD_LIMITS,
        "process_workers": 1,
        "random_seed": BASE_SEED,
        "protocol_sha256": protocol_sha,
        "preflight_receipt_sha256": sha256_file(preflight_path),
        "verified_input_full_file_sha256_and_bytes": current_hashes,
        "schedule_parameters_used": {
            "fps": float(source["fps"]),
            "manifest_fps_value": float(record["fps"]),
            "first_frame": float(source["stimulus_first_frame"]),
            "half_cycle_frames": float(source["stimulus_period_frames_half_cycle"]),
            "half_cycle_seconds": float(source["stimulus_period_seconds_half_cycle"]),
        },
    }
    return y, schedule, protocol, {
        "runtime": runtime,
        "preflight": preflight_receipt,
        "analysis_array_orientation": "Y[frame,channel]; canonical stored channel-first array transposed once; all literal channels retained in original order",
    }


def _save_model_bundle(run_dir: Path, folds: Mapping[int, Mapping[str, GaussianRidge]]) -> None:
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"schema": "toyoshima_closure_pilot_frozen_models_v1", "folds": {}}
    for fold_index, models in folds.items():
        metadata["folds"][str(fold_index)] = {}
        for name, model in models.items():
            prefix = f"f{fold_index}_{name}"
            keys = {}
            for field in ("x_mean", "x_scale", "beta", "covariance", "cholesky", "lags"):
                key = f"{prefix}_{field}"
                arrays[key] = np.asarray(getattr(model, field))
                keys[field] = key
            metadata["folds"][str(fold_index)][name] = {
                "kind": model.kind,
                "width": model.width,
                "alpha": model.alpha,
                "fit_rows": model.fit_rows,
                "calibration_rows": model.calibration_rows,
                "buffer_length": model.buffer_length,
                "array_keys": keys,
                "covariance_shrinkage": model.covariance_shrinkage,
                "covariance_jitter_relative": model.covariance_jitter_relative,
            }
    bundle_path = run_dir / "frozen_models.npz"
    if bundle_path.exists():
        raise FileExistsError(bundle_path)
    np.savez_compressed(bundle_path, **arrays)
    write_json_exclusive(run_dir / "frozen_models.json", metadata)


def _load_model_bundle(run_dir: Path) -> dict[int, dict[str, GaussianRidge]]:
    metadata = json.loads((run_dir / "frozen_models.json").read_text(encoding="utf-8"))
    loaded: dict[int, dict[str, GaussianRidge]] = {}
    with np.load(run_dir / "frozen_models.npz", allow_pickle=False) as arrays:
        for fold_text, models in metadata["folds"].items():
            fold_index = int(fold_text)
            loaded[fold_index] = {}
            for name, spec in models.items():
                values = {field: arrays[key].copy() for field, key in spec["array_keys"].items()}
                loaded[fold_index][name] = GaussianRidge(
                    kind=spec["kind"],
                    width=int(spec["width"]),
                    alpha=float(spec["alpha"]),
                    x_mean=values["x_mean"],
                    x_scale=values["x_scale"],
                    beta=values["beta"],
                    covariance=values["covariance"],
                    cholesky=values["cholesky"],
                    buffer_length=int(spec["buffer_length"]),
                    lags=values["lags"].astype(np.int64),
                    fit_rows=int(spec["fit_rows"]),
                    calibration_rows=int(spec["calibration_rows"]),
                    covariance_shrinkage=float(spec["covariance_shrinkage"]),
                    covariance_jitter_relative=float(spec["covariance_jitter_relative"]),
                )
    return loaded


def _validate_run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("run-id must contain 1-48 ASCII letters, digits, underscores, or hyphens")
    run_root = PILOT_DIR / "runs"
    run_root.mkdir(parents=True, exist_ok=True)
    resolved_root = run_root.resolve()
    path = (run_root / run_id).resolve()
    if path.parent != resolved_root:
        raise ValueError("run-id escaped the pilot runs directory")
    return path


def run_actual(card: str, run_id: str, gate1_protocol_sha: str, preflight_path: Path) -> dict[str, Any]:
    run_dir = _validate_run_dir(run_id)
    if card == "A":
        if run_dir.exists():
            raise FileExistsError(f"run directory already exists; preserve it and choose a new run-id: {run_dir.name}")
        run_dir.mkdir(parents=False)
    else:
        if not run_dir.is_dir():
            raise FileNotFoundError("Card A run directory is required before Card B/C")
        required = "card_A.json" if card == "B" else "card_B.json"
        if not (run_dir / required).is_file() or not (run_dir / "frozen_models.npz").is_file():
            raise FileNotFoundError(f"sequential execution requires prior {required} and frozen Card-A model bundle")
    result_path = run_dir / f"card_{card}.json"
    if result_path.exists():
        raise FileExistsError(f"{result_path.name} already exists; no stage is overwritten or rerun")
    y, schedule, protocol, context = _verified_inputs(preflight_path, gate1_protocol_sha)
    runtime = context["runtime"]
    if card == "A":
        result, models = run_card_a(y, schedule, protocol)
        _save_model_bundle(run_dir, models)
    elif card == "B":
        models = _load_model_bundle(run_dir)
        result = run_card_b(y, schedule, protocol, models)
    elif card == "C":
        models = _load_model_bundle(run_dir)
        result = run_card_c(y, schedule, protocol, models)
    else:
        raise ValueError(f"unsupported card: {card}")
    receipt = {
        "schema": "toyoshima_closure_pilot_execution_receipt_v1",
        "card": card,
        "status": result["status"],
        "target_evaluation": True,
        "run_id": run_id,
        "runtime": runtime,
        "record": context["preflight"]["record"],
        "cycle_boundaries_frames": context["preflight"]["nominal_schedule"]["full_cycle_boundaries_frames"],
        "literal_channel_count": context["preflight"]["signal_header"]["literal_label_count"],
        "result": result,
    }
    write_json_exclusive(result_path, receipt)
    return {"run_id": run_id, "card": card, "status": result["status"], "result_path": result_path.relative_to(ROOT).as_posix(), "target_evaluation": True, "protocol_sha256": runtime["protocol_sha256"]}


def _synthetic_dataset() -> tuple[np.ndarray, Schedule]:
    frames = 425
    dimension = 4
    fps = 1.0
    half_period = 12.5
    frame = np.arange(frames, dtype=np.float64)
    angle = np.pi * (frame + 1.0) / half_period
    stimulus = (np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** 0.25).astype(np.float32)
    rng = np.random.default_rng(BASE_SEED)
    y = np.zeros((frames, dimension), dtype=np.float64)
    coupling = np.eye(dimension) * 0.55
    for row in range(dimension - 1):
        coupling[row, row + 1] = 0.07
    coupling[-1, 0] = 0.05
    phase = 2.0 * np.pi * frame / (2.0 * half_period)
    drive = np.column_stack([stimulus, np.sin(phase), np.cos(phase), np.sin(2.0 * phase)])
    emission = np.asarray([[0.15, 0.05, 0.10, -0.02], [-0.08, 0.10, 0.03, 0.04], [0.04, -0.05, 0.11, 0.02], [0.02, 0.04, -0.03, 0.13]])
    for t in range(1, frames):
        y[t] = coupling @ y[t - 1] + emission @ drive[t] + rng.normal(0.0, 0.12, dimension)
    return y, Schedule(fps=fps, first_frame=0.0, half_period_frames=half_period, stimulus=stimulus.astype(np.float64), full_cycle_frames=2.0 * half_period)


def synthetic_smoke(receipt_path: Path) -> dict[str, Any]:
    receipt_path = _pilot_output_path(receipt_path)
    protocol, protocol_sha = read_protocol()
    y, schedule = _synthetic_dataset()
    synthetic_protocol = copy.deepcopy(protocol)
    edges = cycle_edges(y.shape[0], schedule.first_frame, schedule.half_period_frames)
    synthetic_protocol["chronology"]["cycle_count"] = int(edges.size - 1)
    synthetic_protocol["chronology"]["cycle_boundaries_frames"] = edges.astype(int).tolist()
    synthetic_protocol["source"]["expected_signal_shape"] = [int(y.shape[1]), int(y.shape[0])]
    synthetic_protocol["source"]["expected_label_count"] = int(y.shape[1])
    # Test the small signal with the same frozen cycle partitions and complete A/B/C path.
    card_a, models = run_card_a(y, schedule, synthetic_protocol)
    card_b = run_card_b(y, schedule, synthetic_protocol, models)
    card_c = run_card_c(y, schedule, synthetic_protocol, models)
    result = {
        "schema": "toyoshima_closure_pilot_phase1_smoke_v1",
        "status": "complete_synthetic_only",
        "mode": "deterministic in-memory generated signal; no project Y values loaded or scored",
        "real_target_payload_evaluated": False,
        "cards_exercised_in_order": ["A", "B", "C"],
        "card_statuses": [card_a["status"], card_b["status"], card_c["status"]],
        "synthetic_dimensions": {"channels": int(y.shape[1]), "frames": int(y.shape[0]), "complete_cycles": int(edges.size - 1), "buffer_length": schedule.buffer_length},
        "direct2_cross_covariance_check_max_chain_log_density_difference": max(
            fold["direct_vs_composed_two_frame"].get("composed_one_step_chain_score", {}).get("max_chain_vs_full_log_density_abs_difference", 0.0)
            for fold in card_a["folds"]
        ),
        "card_c_episode_count": sum(len(fold["episodes"]) for fold in card_c["folds"]),
        "card_c_score_order": card_c["score_order_verified_in_execution"],
        "real_record_payload_or_scores": False,
        "protocol_sha256": protocol_sha,
        "runtime": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "thread_limits": THREAD_LIMITS,
            "process_workers": 1,
            "random_seed": BASE_SEED,
        },
    }
    write_json_exclusive(receipt_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight_parser = subparsers.add_parser("preflight", help="hash inputs and inspect structure without loading calcium payload")
    preflight_parser.add_argument("--output", type=Path, default=PREFLIGHT_PATH)
    smoke_parser = subparsers.add_parser("synthetic-smoke", help="run A/B/C once on a generated in-memory signal only")
    smoke_parser.add_argument("--receipt", type=Path, default=PILOT_DIR / "phase1_smoke.json")
    run_parser = subparsers.add_parser("run", help="gate-protected single-card actual record-6 execution")
    run_parser.add_argument("--card", choices=("A", "B", "C"), required=True)
    run_parser.add_argument("--run-id", required=True)
    run_parser.add_argument("--gate1-protocol-sha", required=True)
    run_parser.add_argument("--preflight", type=Path, default=PREFLIGHT_PATH)
    args = parser.parse_args(argv)
    started = time.time()
    try:
        if args.command == "preflight":
            result = preflight(args.output)
            print(json.dumps({"status": result["status"], "output": args.output.relative_to(ROOT).as_posix(), "protocol_sha256": result["protocol_sha256"], "signal_sha256": result["full_file_sha256_and_bytes"]["signal"]["sha256"], "real_target_payload_evaluated": False}, ensure_ascii=False))
        elif args.command == "synthetic-smoke":
            result = synthetic_smoke(args.receipt)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        else:
            result = run_actual(args.card, args.run_id, args.gate1_protocol_sha, args.preflight)
            result["elapsed_seconds"] = round(time.time() - started, 3)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

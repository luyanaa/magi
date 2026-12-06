#!/usr/bin/env python3
"""Audit C5 interval accounting and long, train-only G3 generation stability.

Part A deliberately reads only metadata from held-out test NPZ files.  In
particular, the test ``z`` and ``stimulus`` members are never opened.  Part B
loads projected ``z``/``stimulus`` from train files and frozen M2 checkpoints;
no fitting, test arrays, or checkpoint writes are performed.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))



SAMPLE_IDS = ("toyoshima_salt__14", "toyoshima_salt__15")
HORIZONS = (2.0, 5.0, 10.0)
BENCHMARK_MODELS = {
    "finite_h": ("M0_affine_gaussian", "M1_ou_kda", "M2_nonlinear_kda", "M3_history_kda", "OU_nondiagonal_A"),
    "shared_generator": ("M1_ou_kda", "M2_nonlinear_kda", "OU_nondiagonal_A"),
}
SEEDS = (42, 542, 1042)
M2_MODEL = "M2_nonlinear_kda"
REQUESTED_ROLLOUT_STEPS = 10
HISTORY_COUNT = 3
CONTROL_KNOTS = 5
LONG_STEPS = 300
PATH_COUNT = 4
REFERENCE_NOISE_STEPS = 32


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return _finite(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _scalar_metadata(path: Path, names: Iterable[str]) -> dict[str, Any]:
    """Read selected NPZ members without touching z/stimulus members."""
    wanted = tuple(names)
    result: dict[str, Any] = {}
    with zipfile.ZipFile(path) as archive:
        for name in wanted:
            member = f"{name}.npy"
            if member not in archive.namelist():
                raise ValueError(f"{path} lacks required metadata member {member}")
            result[name] = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
    return result


def _npy_shape(path: Path, member: str) -> tuple[int, ...]:
    """Read an NPY header from an NPZ member; array payload is not read."""
    with zipfile.ZipFile(path) as archive:
        with archive.open(f"{member}.npy") as stream:
            major, minor = np.lib.format.read_magic(stream)
            if (major, minor) == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(stream)
            elif (major, minor) == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"unsupported NPY header version {(major, minor)}")
    return tuple(int(x) for x in shape)


def _interval_metadata(path: Path, *, test: bool) -> dict[str, Any]:
    names = ("trial_intervals", "dt_s", "embed_width_frames", "raw_start_frame", "raw_end_frame")
    values = _scalar_metadata(path, names)
    intervals = np.asarray(values["trial_intervals"], dtype=np.int64).reshape(-1, 2)
    return {
        "trial_intervals": intervals,
        "dt_s": float(np.asarray(values["dt_s"]).item()),
        "embed_width_frames": int(np.asarray(values["embed_width_frames"]).item()),
        "raw_start_frame": int(np.asarray(values["raw_start_frame"]).item()),
        "raw_end_frame": int(np.asarray(values["raw_end_frame"]).item()),
        "projected_row_count": int(_npy_shape(path, "z")[0]),
        "metadata_members_only": bool(test),
    }


def _native_lag(horizon_s: float, dt_s: float) -> int:
    return max(1, int(np.floor(float(horizon_s) / float(dt_s) + 0.5)))

def _labels(row_count: int, intervals: np.ndarray, width: int) -> np.ndarray:
    labels = np.full(row_count, -1, dtype=np.int64)
    for trial, (lo, hi) in enumerate(intervals):
        occurrence_lo = max(int(lo) - width + 1, 0)
        occurrence_hi = min(int(hi) - width + 1, row_count)
        if occurrence_hi > occurrence_lo:
            labels[occurrence_lo:occurrence_hi] = trial
    return labels


def _available_steps(index: int, label: np.ndarray, lag: int, requested: int | None = None) -> int:
    available = 0
    while requested is None or available < requested:
        target = index + (available + 1) * lag
        if target >= len(label) or label[target] != label[index]:
            break
        available += 1
    return available


def _interval_ledger(sample_id: str, meta: Mapping[str, Any], horizon_s: float, benchmark: str) -> dict[str, Any]:
    intervals = np.asarray(meta["trial_intervals"], dtype=np.int64)
    width = int(meta["embed_width_frames"])
    row_count = int(meta["projected_row_count"])
    dt_s = float(meta["dt_s"])
    lag = _native_lag(horizon_s, dt_s)
    labels = _labels(row_count, intervals, width)
    candidates_by_trial: dict[int, list[tuple[int, int, int]]] = {}
    for trial in range(len(intervals)):
        occurrence = np.flatnonzero(labels == trial)
        occurrence = occurrence[occurrence >= HISTORY_COUNT * lag]
        candidates = []
        for index in occurrence:
            uncapped = _available_steps(int(index), labels, lag, None)
            capped = min(uncapped, REQUESTED_ROLLOUT_STEPS)
            if capped >= 2:
                candidates.append((int(index), int(uncapped), int(capped)))
        if candidates:
            candidates_by_trial[trial] = candidates
    common = min(
        REQUESTED_ROLLOUT_STEPS,
        max((item[2] for items in candidates_by_trial.values() for item in items), default=0),
    )
    if horizon_s == 10.0 and common != 2:
        raise AssertionError(f"expected the frozen 10s C5 common rollout to be 2 steps, got {common}")
    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    selected: dict[int, int] = {}
    for trial, (raw_lo, raw_hi) in enumerate(intervals):
        occ_lo = max(int(raw_lo) - width + 1, 0)
        occ_hi = min(int(raw_hi) - width + 1, row_count)
        candidates = candidates_by_trial.get(trial, [])
        eligible = [item for item in candidates if item[2] >= common and common >= 2]
        start = eligible[len(eligible) // 2][0] if eligible else None
        if start is not None:
            selected[trial] = start
            chosen = next(item for item in candidates if item[0] == start)
            uncapped, capped = chosen[1], chosen[2]
            reason = "eligible"
            status = "eligible"
        else:
            uncapped = max((item[1] for item in candidates), default=0)
            capped = min(uncapped, REQUESTED_ROLLOUT_STEPS)
            if not np.any(labels == trial):
                reason = "no_projected_occurrences"
            elif not candidates:
                reason = "insufficient_within_trial_test_sequence"
            else:
                reason = "insufficient_for_common_rollout_length"
            status = "excluded"
            excluded.append({"source_interval_position": trial, "c5_trial_id": trial, "reason": reason, "max_available_rollout_steps": capped})
        raw_offset = int(meta["raw_start_frame"])
        records.append({
            "source_interval_position": trial,
            "c5_trial_id": trial,
            "trial_id_semantics": "zero-based source-list position; not a native trial identifier",
            "raw_frame_bounds_split_local": [int(raw_lo), int(raw_hi)],
            "raw_frame_bounds_source_recording": [
                raw_offset + int(raw_lo), raw_offset + int(raw_hi)],
            "occurrence_index_bounds": [int(occ_lo), int(occ_hi)],
            "occurrence_count": int(max(occ_hi - occ_lo, 0)),
            "history_required_frames": int(HISTORY_COUNT * lag),
            "status": status,
            "eligible": status == "eligible",
            "reason": reason,
            "selected_occurrence_start_index": int(start) if start is not None else None,
            "selected_occurrence_start_raw_frame_split_local": (
                int(start + width - 1) if start is not None else None),
            "selected_occurrence_start_raw_frame": (
                int(raw_offset + start + width - 1) if start is not None else None),
            "uncapped_available_macro_steps": int(uncapped),
            "capped_available_macro_steps": int(capped),
            "uncapped_available_duration_s": float(uncapped * lag * dt_s),
            "capped_available_duration_s": float(capped * lag * dt_s),
            "requested_rollout_steps": REQUESTED_ROLLOUT_STEPS,
            "common_rollout_steps": int(common),
            "common_rollout_duration_s": float(common * lag * dt_s),
            "horizon_s": float(horizon_s),
            "lag_frames": int(lag),
            "lag_s": float(lag * dt_s),
            "actual_horizon_s": float(lag * dt_s),
            "relative_horizon_error": float(abs(lag * dt_s - horizon_s) / horizon_s),
        })
    return {
        "sample_id": sample_id,
        "benchmark": benchmark,
        "horizon_s": float(horizon_s),
        "dt_s": dt_s,
        "interval_coordinate_semantics": (
            "trial_intervals are half-open split-local raw-frame indices; source frame = "
            "raw_start_frame + split-local frame"
        ),
        "embed_width_frames": width,
        "projected_row_count_from_header": row_count,
        "intervals": records,
        "excluded_intervals": excluded,
        "selected_starts_by_interval": {str(k): int(v) for k, v in selected.items()},
        "common_rollout_steps": int(common),
        "acf_max_lag": int(common),
        "ten_second_note": (
            "At requested 10 s, the common rollout and ACF lag limit are two transitions, "
            "so only ACF lags 0–2 are available; this interval-accounting limit supports "
            "no stationarity or oscillation claim."
            if horizon_s == 10.0 else None
        ),
    }


def _parse_number(value_text: str) -> int | float | None:
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,?\s*", value_text)
    if not match:
        return None
    value = float(match.group(1))
    return int(value) if value.is_integer() else value


def _parse_string(value_text: str) -> str | None:
    match = re.fullmatch(r'\s*("(?:[^"\\]|\\.)*")\s*,?\s*', value_text)
    if not match:
        return None
    value = json.loads(match.group(1))
    return value if isinstance(value, str) else None


def _stream_c5_metadata(path: Path) -> dict[tuple[str, str, int, str, str], dict[str, Any]]:
    """Read only C5 identity, interval, horizon, and rollout metadata scalars."""
    current: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    stack: list[dict[str, Any]] = []
    sample: str | None = None
    benchmark: str | None = None
    seed: int | None = None
    horizon: str | None = None
    model: str | None = None
    target_arrays = {"trial_block_values", "excluded_trial_blocks"}
    rollout_fields = {
        "lag_frames", "requested_rollout_steps", "rollout_steps", "acf_max_lag",
    }

    def identity() -> tuple[str, str, int, str, str] | None:
        if sample is None or benchmark is None or seed is None or horizon is None or model is None:
            return None
        return sample, benchmark, seed, horizon, model

    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            indent = len(line) - len(line.lstrip())
            if stripped in {"}", "},", "]", "],"}:
                while stack and stack[-1]["indent"] >= indent:
                    stack.pop()
                continue
            while stack and stack[-1]["indent"] >= indent:
                stack.pop()

            if stripped in {"{", "{,"}:
                target = next(
                    (entry for entry in reversed(stack)
                     if entry["kind"] == "array" and entry["key"] in target_arrays),
                    None,
                )
                item: dict[str, Any] | None = None
                if target is not None:
                    ident = identity()
                    if ident is not None:
                        record = current[ident]
                        item = {}
                        record["trial_blocks" if target["key"] == "trial_block_values" else "exclusions"].append(item)
                stack.append({
                    "indent": indent, "key": "$item" if item is not None else None,
                    "kind": "object", "item": item,
                })
                continue

            key_match = re.match(r'"([^"\\]+)"\s*:\s*(.*)$', stripped)
            if not key_match:
                continue
            key, raw_value = key_match.groups()

            if indent == 4:
                sample = key if key in SAMPLE_IDS else None
                benchmark = None
                seed = None
                horizon = None
                model = None
            elif indent == 6:
                if sample is not None and key in {"results", "shared_generator_results"}:
                    benchmark = "finite_h" if key == "results" else "shared_generator"
                else:
                    benchmark = None
                seed = None
                horizon = None
                model = None
            elif indent == 8:
                seed = int(key) if benchmark is not None and key.isdigit() else None
                horizon = None
                model = None
            elif indent == 10:
                horizon = key if seed is not None and key in {"2.0", "5.0", "10.0"} else None
                model = None
            elif indent == 12:
                allowed = BENCHMARK_MODELS.get(benchmark, ())
                model = key if horizon is not None and key in allowed else None
                if model is not None:
                    ident = identity()
                    if ident in current:
                        raise ValueError(f"duplicate C5 metadata entry: {ident}")
                    current[ident] = {"trial_blocks": [], "exclusions": [], "free_run": {}}

            ident = identity()
            if ident is not None and ident in current:
                record = current[ident]
                stack_keys = [entry["key"] for entry in stack]
                if "free_run" in stack_keys and stack and stack[-1]["key"] == "free_run":
                    if key in rollout_fields:
                        value = _parse_number(raw_value)
                        if value is not None:
                            record["free_run"][key] = value

                item_entry = next(
                    (entry for entry in reversed(stack) if entry.get("item") is not None),
                    None,
                )
                target = next(
                    (entry for entry in reversed(stack)
                     if entry["kind"] == "array" and entry["key"] in target_arrays),
                    None,
                )
                if item_entry is not None and target is not None:
                    item = item_entry["item"]
                    if target["key"] == "trial_block_values" and key in {
                        "trial_id", "test_occurrence_start_index",
                    }:
                        value = _parse_number(raw_value)
                        if value is not None:
                            item["trial_id" if key == "trial_id" else "start"] = int(value)
                    elif target["key"] == "excluded_trial_blocks":
                        if key in {"trial_id", "max_available_rollout_steps"}:
                            value = _parse_number(raw_value)
                            if value is not None:
                                item[key] = int(value)
                        elif key == "status":
                            value = _parse_string(raw_value)
                            if value is not None:
                                item[key] = value

            if raw_value.rstrip().endswith("{"):
                stack.append({"indent": indent, "key": key, "kind": "object", "item": None})
            elif raw_value.rstrip().endswith("["):
                stack.append({"indent": indent, "key": key, "kind": "array", "item": None})
    return current


def _compare_metadata(ledgers: list[dict[str, Any]], report_path: Path) -> dict[str, Any]:
    observed = _stream_c5_metadata(report_path) if report_path.is_file() else {}
    ledger_by_key = {
        (ledger["sample_id"], ledger["benchmark"], str(ledger["horizon_s"])): ledger
        for ledger in ledgers
    }
    expected_ids = {
        (sample, benchmark, seed, horizon, model)
        for (sample, benchmark, horizon), _ledger in ledger_by_key.items()
        for seed in SEEDS for model in BENCHMARK_MODELS[benchmark]
    }
    comparisons = []
    for ident in sorted(expected_ids):
        sample, benchmark, seed, horizon, model = ident
        ledger = ledger_by_key[(sample, benchmark, horizon)]
        record = observed.get(ident, {"trial_blocks": [], "exclusions": [], "free_run": {}})
        observed_pairs = sorted(
            (int(item["trial_id"]), int(item["start"]))
            for item in record["trial_blocks"]
            if item.get("trial_id") is not None and item.get("start") is not None
        )
        expected_pairs = sorted(
            (int(item["source_interval_position"]), int(item["selected_occurrence_start_index"]))
            for item in ledger["intervals"]
            if item["eligible"] and item["selected_occurrence_start_index"] is not None
        )
        observed_excluded = sorted(
            (
                int(item["trial_id"]),
                int(item["max_available_rollout_steps"]),
                str(item["status"]),
            )
            for item in record["exclusions"]
            if item.get("trial_id") is not None
            and item.get("max_available_rollout_steps") is not None
            and item.get("status") is not None
        )
        expected_excluded = sorted(
            (
                int(item["source_interval_position"]),
                int(item["max_available_rollout_steps"]),
                str(item["reason"]),
            )
            for item in ledger["excluded_intervals"]
        )
        expected_fields = {
            "lag_frames": int(ledger["intervals"][0]["lag_frames"]) if ledger["intervals"] else None,
            "requested_rollout_steps": REQUESTED_ROLLOUT_STEPS,
            "rollout_steps": int(ledger["common_rollout_steps"]),
            "acf_max_lag": int(ledger["acf_max_lag"]),
        }
        observed_fields = record["free_run"]
        fields_match = all(observed_fields.get(key) == value for key, value in expected_fields.items())
        comparisons.append({
            "sample_id": sample, "benchmark": benchmark, "seed": seed,
            "horizon_s": float(horizon), "model": model,
            "trial_id_start_pairs_match": observed_pairs == expected_pairs,
            "observed_trial_id_start_pairs": observed_pairs,
            "expected_trial_id_start_pairs": expected_pairs,
            "excluded_interval_status_and_available_length_match": observed_excluded == expected_excluded,
            "observed_excluded_interval_id_steps_status": observed_excluded,
            "expected_excluded_interval_id_steps_status": expected_excluded,
            "rollout_metadata_match": fields_match,
            "observed_rollout_metadata": observed_fields,
            "expected_rollout_metadata": expected_fields,
            "entry_present": ident in observed,
            "numeric_outcomes_parsed": False,
        })
    missing = sorted(expected_ids - set(observed))
    unexpected = sorted(set(observed) - expected_ids)
    all_match = (
        report_path.is_file()
        and len(observed) == len(expected_ids)
        and not missing
        and not unexpected
        and all(
            row["trial_id_start_pairs_match"]
            and row["excluded_interval_status_and_available_length_match"]
            and row["rollout_metadata_match"]
            and row["entry_present"]
            for row in comparisons
        )
    )
    return {
        "report_path": str(report_path),
        "report_present": report_path.is_file(),
        "expected_entry_count": len(expected_ids),
        "observed_entry_count": len(observed),
        "checked_entry_count": len(comparisons),
        "missing_entries": missing,
        "unexpected_entries": unexpected,
        "all_metadata_fields_match": all_match,
        "comparisons": comparisons,
        "fields_checked": [
            "benchmark", "seed", "horizon", "model", "trial_id",
            "test_occurrence_start_index", "requested_rollout_steps",
            "rollout_steps", "acf_max_lag", "lag_frames",
            "excluded_trial_blocks.status",
            "excluded_trial_blocks.max_available_rollout_steps",
        ],
        "numeric_outcomes_parsed": False,
    }


def _support_from_p1(p1: Mapping[str, Any], sample_id: str, seed: int) -> tuple[dict[str, Any], np.ndarray, Mapping[str, Any]]:
    entries = p1["subjects"][sample_id]["fit_modes"]["finite_h"]
    entry = next(x for x in entries if int(x["seed"]) == seed and float(x["requested_horizon_s"]) == 2.0)
    serial = entry["train_support"]
    covariance = np.asarray(serial["regularized_covariance"], dtype=np.float64)
    support = {
        "center": np.asarray(serial["center"], dtype=np.float64),
        "inverse_covariance": np.linalg.inv(covariance),
        "threshold": float(serial["threshold"]),
    }
    fixed = np.asarray(entry["fixed_train_diffusion_rate"], dtype=np.float64)
    return support, fixed, entry


def _control_paths(stimulus: np.ndarray, *, start: int, width: int, lag: int, steps: int) -> tuple[np.ndarray, list[int]]:
    positions = np.arange(len(stimulus), dtype=np.float64)
    paths = []
    raw_edges = []
    for step in range(steps):
        edge = start + width - 1 + step * lag
        raw_edges.append(int(edge))
        knots = edge + np.linspace(0.0, lag, CONTROL_KNOTS)
        paths.append(np.interp(knots, positions, stimulus))
    return np.asarray(paths, dtype=np.float64)[:, None, :], raw_edges


def _long_generation(sample_id: str, train_path: Path, model_root: Path, manifest: Mapping[str, Any], p1: Mapping[str, Any]) -> dict[str, Any]:
    from brain_moe_pinn.diagnostics.toyoshima_g3_generator import simulate_refinement_level
    from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import load_npz
    from brain_moe_pinn.tools.eval_toyoshima_spectral_kda import _load_frozen_model
    segment = load_npz(train_path)
    z = np.asarray(segment["z"], dtype=np.float64)
    stimulus = np.asarray(segment["stimulus"], dtype=np.float64)
    dt_s = float(np.asarray(segment["dt_s"]).item())
    width = int(np.asarray(segment["embed_width_frames"]).item())
    lag = _native_lag(2.0, dt_s)
    actual_horizon_s = float(lag * dt_s)
    max_steps = min(LONG_STEPS, max(0, (len(z) - 1) // lag))
    controls, raw_edges = _control_paths(stimulus, start=0, width=width, lag=lag, steps=max_steps)
    intervals = np.asarray(segment["trial_intervals"], dtype=np.int64).reshape(-1, 2)
    boundaries = sorted({int(v) for pair in intervals for v in pair})
    raw_offset = int(np.asarray(segment["raw_start_frame"]).item())
    crossing_events = [
        {
            "macro_step": i + 1,
            "from_split_local_raw_right_edge": edge,
            "to_split_local_raw_right_edge": edge + lag,
            "from_source_raw_right_edge": raw_offset + edge,
            "to_source_raw_right_edge": raw_offset + edge + lag,
            "boundary_frames_crossed_split_local": [
                b for b in boundaries if edge < b <= edge + lag],
            "boundary_frames_crossed_source": [
                raw_offset + b for b in boundaries if edge < b <= edge + lag],
        }
        for i, edge in enumerate(raw_edges)
        if any(edge < b <= edge + lag for b in boundaries)
    ]
    if max_steps != LONG_STEPS:
        raise AssertionError(f"train split supports {max_steps}/{LONG_STEPS} requested long-run steps")
    if not crossing_events:
        raise AssertionError("long-run path did not cross an annotated train interval boundary")
    results: dict[str, Any] = {}
    for seed in SEEDS:
        entries = [x for x in manifest["models"] if x.get("benchmark") == "finite_h" and x.get("fit_mode") == "finite_h" and x.get("sample_id") == sample_id and int(x.get("seed")) == seed and float(x.get("requested_horizon_s")) == 2.0 and x.get("model") == M2_MODEL]
        if len(entries) != 1:
            raise ValueError(f"expected one frozen finite_h M2 checkpoint for {sample_id} seed {seed}, found {len(entries)}")
        model, _ = _load_frozen_model(model_root, entries[0], str(manifest["protocol_sha256"]), benchmark="finite_h", fit_mode="finite_h")
        support, fixed, p1_entry = _support_from_p1(p1, sample_id, seed)
        rng = np.random.default_rng(91000 + seed)
        noise = rng.standard_normal(
            (max_steps, 1, PATH_COUNT, REFERENCE_NOISE_STEPS, model.dimension))
        start_records = [{"trial_id": -1, "start_occurrence_index": 0}]
        modes = {}
        for mode in ("state_dependent_diffusion", "state_dependent_diffusion_uncalibrated", "deterministic", "fixed_train_diffusion"):
            report, _ = simulate_refinement_level(
                model, z[:1], controls, actual_horizon_s, PATH_COUNT, support, fixed, noise,
                1, mode, start_records)
            if int(report["rollout_steps"]) != max_steps:
                raise AssertionError(
                    f"{mode} stopped after {report['rollout_steps']} of {max_steps} requested steps")
            modes[mode] = {
                "status": report["status"], "integration_level": report["integration_level"],
                "rollout_steps": report["rollout_steps"], "first_support_exit": report["first_support_exit"],
                "terminal_state_norm": report["terminal_state_norm"],
                "terminal_train_support_mahalanobis": report["terminal_train_support_mahalanobis"],
                "terminal_support_exit_fraction": report["terminal_support_exit_fraction"],
                "per_step": report["per_step"],
            }
        results[str(seed)] = {
            "checkpoint": str(entries[0]["checkpoint"]), "checkpoint_sha256": entries[0]["checkpoint_sha256"],
            "model": M2_MODEL, "benchmark": "finite_h", "requested_horizon_s": 2.0,
            "actual_horizon_s": actual_horizon_s,
            "calibration_scale_from_checkpoint": p1_entry["frozen_model_calibration_scale"],
            "fixed_diffusion_source": "serialized uncalibrated train-transition D from P1 audit",
            "common_noise_across_modes": True, "common_controls_across_modes": True,
            "supported_macro_steps": max_steps,
            "supported_duration_s": float(max_steps * actual_horizon_s),
            "raw_start_frame_sequence": [
                raw_offset + edge for edge in raw_edges],
            "boundary_crossings": crossing_events,
            "modes": modes,
        }
    return {
        "sample_id": sample_id, "train_path": str(train_path), "train_projected_row_count": int(len(z)),
        "train_stimulus_frame_count": int(len(stimulus)), "dt_s": dt_s, "embed_width_frames": width,
        "requested_horizon_s": 2.0, "actual_horizon_s": actual_horizon_s,
        "native_lag_frames": lag, "requested_macro_steps": LONG_STEPS,
        "supported_macro_steps": max_steps,
        "supported_duration_s": float(max_steps * actual_horizon_s),
        "boundary_crossing_count": len(crossing_events), "boundary_crossings": crossing_events,
        "seeds": results,
        "scope": {"loaded_splits": ["train"], "test_arrays_loaded": False, "fitting": False, "checkpoint_writes": False},
    }


def run_audit(output: Path, *, project_root: Path = ROOT) -> dict[str, Any]:
    run_dir = project_root / "results" / "blocker_b" / "g3"
    data_root = run_dir / "data"
    manifest_path = run_dir / "models" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_meta = {s: _interval_metadata(data_root / "test" / f"{s}.npz", test=True) for s in SAMPLE_IDS}
    ledgers = [_interval_ledger(s, test_meta[s], h, b) for s in SAMPLE_IDS for h in HORIZONS for b in BENCHMARK_MODELS]
    alignment = _compare_metadata(ledgers, run_dir / "per_subject_metrics.json")
    biological_groups: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for ledger in ledgers:
        key = (ledger["sample_id"], ledger["horizon_s"])
        intervals = [
            {
                "source_interval_position": item["source_interval_position"],
                "c5_trial_id": item["source_interval_position"],
                "status": item["status"],
                "selected_occurrence_start_index": item["selected_occurrence_start_index"],
                "capped_available_macro_steps": item["capped_available_macro_steps"],
            }
            for item in ledger["intervals"]
        ]
        if key in biological_groups and biological_groups[key] != intervals:
            raise AssertionError(f"biological interval accounting diverges by benchmark for {key}")
        biological_groups[key] = intervals
    animal_interval_ids: dict[str, list[int]] = {}
    for (sample, _horizon), intervals in biological_groups.items():
        ids = [int(item["c5_trial_id"]) for item in intervals]
        if sample in animal_interval_ids and animal_interval_ids[sample] != ids:
            raise AssertionError(f"source interval IDs diverge across horizons for {sample}")
        animal_interval_ids[sample] = ids
    interval_eligibility_by_animal_horizon = [
        {
            "sample_id": sample, "horizon_s": horizon, "intervals": intervals,
            "eligible_interval_count": sum(item["status"] == "eligible" for item in intervals),
            "excluded_interval_count": sum(item["status"] == "excluded" for item in intervals),
        }
        for (sample, horizon), intervals in sorted(biological_groups.items())
    ]
    alignment_summary = {
        "model_sets_checked": {k: list(v) for k, v in BENCHMARK_MODELS.items()},
        "seeds_checked": list(SEEDS),
        "independent_animal_count": len(SAMPLE_IDS),
        "biological_replicate_unit": "animal",
        "within_animal_repeat_unit": (
            "source trial interval; horizon, benchmark, model, and seed are repeated assessments"
        ),
        "within_animal_interval_counts": {
            sample: len(ids) for sample, ids in sorted(animal_interval_ids.items())
        },
        "within_animal_interval_total": sum(len(ids) for ids in animal_interval_ids.values()),
        "animal_horizon_accounting_group_count": len(biological_groups),
        "interval_horizon_accounting_row_count": sum(len(x) for x in biological_groups.values()),
        "eligible_interval_horizon_rows": sum(
            x["eligible_interval_count"] for x in interval_eligibility_by_animal_horizon),
        "excluded_interval_horizon_rows": sum(
            x["excluded_interval_count"] for x in interval_eligibility_by_animal_horizon),
        "model_seed_assessment_rows": alignment["checked_entry_count"],
        "model_seed_assessments_are_not_biological_replicates": True,
        "repeated_model_seed_entries_share_starts": alignment["all_metadata_fields_match"],
    }
    p1 = json.loads((project_root / "results" / "blocker_b" / "g3_d" / "generator_pathology_audit.json").read_text(encoding="utf-8"))
    long = [_long_generation(s, data_root / "train" / f"{s}.npz", run_dir, manifest, p1) for s in SAMPLE_IDS]
    return {
        "schema": "toyoshima_g3_c5_interval_stability_audit_v1",
        "protocol_sha256": manifest.get("protocol_sha256"),
        "scope": {
            "test_interval_metadata_only": True, "test_projected_values_loaded": False,
            "test_scores_or_statistics_loaded": False, "long_generation_train_only": True,
            "continuous_stimulus_across_annotated_boundaries": True, "fitting": False,
            "checkpoint_writes": False, "g4_full_192d_training": False,
        },
        "part_a": {
            "test_metadata": {s: {k: v for k, v in test_meta[s].items() if k != "trial_intervals"} | {"trial_interval_count": len(test_meta[s]["trial_intervals"]), "trial_intervals": test_meta[s]["trial_intervals"].tolist()} for s in SAMPLE_IDS},
            "interval_eligibility_by_animal_horizon": interval_eligibility_by_animal_horizon,
            "ledgers": ledgers,
            "model_seed_alignment": alignment_summary,
            "existing_c5_metadata_verification": alignment,
        },
        "part_b": {
            "requested_horizon_s": 2.0,
            "actual_horizon_semantics": "native_lag_frames × dt_s, reported per sample and used in simulation",
            "path_count": PATH_COUNT, "reference_noise_steps": REFERENCE_NOISE_STEPS,
            "generations": long,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/blocker_b/g3_d/c5_interval_audit.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists; pass --overwrite: {output}")
    report = run_audit(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_finite(report), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if not report["part_a"]["existing_c5_metadata_verification"]["all_metadata_fields_match"]:
        raise RuntimeError(
            "existing C5 metadata alignment failed; inspect the emitted audit JSON for missing/mismatched entries")
    print(json.dumps({"output": str(output), "schema": report["schema"]}, indent=2))


if __name__ == "__main__":
    main()

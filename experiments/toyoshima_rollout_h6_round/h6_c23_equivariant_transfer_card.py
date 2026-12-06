"""C23 retrospective, record-wise O(3)-equivariant transfer feasibility audit."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np
from scipy.stats import chi2

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_c22_target_validation_audit as h6_c22

RESULTS_DIR = ROUND_DIR / "c23_transfer_results"
PROTOCOL_PATH = RESULTS_DIR / "c23_record_transfer_protocol.json"
PREFLIGHT_PATH = RESULTS_DIR / "c23_eligibility_preflight.json"
RESULT_PATH = RESULTS_DIR / "c23_record_transfer_results.json"
C22_PATH = ROUND_DIR / "c22_audit_results" / "c22_target_validation_audit_results.json"
RIDGE_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
AR_RIDGE = 1e-3
ADAPT_RIDGE = 1.0
N_DRAWS = 128
COV_JITTER = 1e-4
W24_STEPS = (2, 3, 4)
W46_STEPS = (4, 5, 6)
NORMAL_MARGIN = {"50": 0.6744897501960817, "80": 1.2815515655446004, "90": 1.6448536269514722}


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(array.tobytes()).hexdigest()

def _assert_finite_output(value: Any, path: str = "result") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_output(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite_output(item, f"{path}[{index}]")
    elif isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            index = tuple(int(part) for part in np.argwhere(~np.isfinite(value))[0])
            raise ValueError(f"nonfinite result value at {path}{index}")
    elif isinstance(value, np.generic):
        _assert_finite_output(value.item(), path)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"nonfinite result value at {path}: {value!r}")


def _load_protocol() -> tuple[dict[str, Any], str]:
    payload = h6_core.strict_json_load(PROTOCOL_PATH)
    lock = payload["protocol_lock"]
    spec = lock["spec"]
    digest = h6_core.canonical_sha256(spec)
    if digest != lock.get("protocol_sha256"):
        raise ValueError("frozen C23 protocol hash mismatch")
    if payload.get("status") != "locked_pre_score":
        raise ValueError("C23 protocol is not locked before scoring")
    return dict(spec), digest


def _preflight_rows(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    rows: Any = payload.get("records")
    if rows is None and isinstance(payload.get("eligibility"), Mapping):
        rows = payload["eligibility"].get("records")
    result: dict[str, dict[str, Any]] = {}
    if isinstance(rows, Mapping):
        for key, value in rows.items():
            if isinstance(value, Mapping):
                row = dict(value)
                record_id = str(row.get("record_id", row.get("source_recording_id", key)))
                result[record_id] = row
    elif isinstance(rows, list):
        for value in rows:
            if isinstance(value, Mapping):
                row = dict(value)
                record_id = row.get("record_id", row.get("source_recording_id", row.get("id")))
                if record_id is not None:
                    result[str(record_id)] = row
    return result


def _preflight_status(row: Mapping[str, Any]) -> tuple[bool, str]:
    eligible = row.get("eligible_metadata")
    if eligible is True:
        return True, "eligible_metadata"
    if eligible is False:
        return False, "preflight_ineligible_metadata"
    return False, "missing_eligible_metadata"



def _load_membership() -> list[str]:
    payload = h6_core.strict_json_load(C22_PATH)
    ids = [str(value) for value in payload["membership"]["record_ids"]]
    expected = [str(value) for value in json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))["protocol_lock"]["spec"]["roster"]["ids"]]
    if ids != expected:
        raise ValueError("C22 membership roster differs from the frozen C23 protocol")
    return ids


def _load_manifest_rows() -> dict[str, dict[str, str]]:
    path = h6_c15.RANDI_LADDER_ROOT / "manifest.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {str(row["source_recording_id"]): row for row in csv.DictReader(handle)}


def _field(row: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def _preflight_metadata_matches(
    preflight: Mapping[str, Any], raw: np.ndarray, rate_hz: float, H: int,
    quiet_end: int, first_onset: int | None,
) -> str | None:
    frames = _field(preflight, ("nominal_n_frames",))
    if frames is None or int(frames) != int(raw.shape[0]):
        return "preflight_frame_count_mismatch"
    rate = _field(preflight, ("rate_hz", "sampling_rate_hz", "frame_rate_hz"))
    if rate is not None and not math.isclose(float(rate), float(rate_hz), rel_tol=0.0, abs_tol=1e-9):
        return "preflight_rate_mismatch"
    preflight_H = _field(preflight, ("H_step",))
    if preflight_H is None or int(preflight_H) != int(H):
        return "preflight_H_mismatch"
    recorded_quiet_end = _field(preflight, ("quiet_prefix_end",))
    if recorded_quiet_end is None or int(recorded_quiet_end) != int(quiet_end):
        return "preflight_quiet_prefix_end_mismatch"
    if "first_possible_logged_onset" not in preflight:
        return "preflight_first_onset_missing"
    recorded_first = preflight["first_possible_logged_onset"]
    if recorded_first is not None and int(recorded_first) != int(first_onset if first_onset is not None else -1):
        return "preflight_first_onset_mismatch"
    if recorded_first is None and first_onset is not None:
        return "preflight_first_onset_mismatch"
    return None


def _quiet_prefix_window(union_events: Sequence[Mapping[str, Any]], H: int) -> tuple[int, int | None]:
    onsets = [int(event["start"]) for event in union_events]
    first_onset = min(onsets) if onsets else None
    quiet_end = min(first_onset if first_onset is not None else 12 * int(H), 12 * int(H))
    return int(quiet_end), first_onset


def _load_record(record_id: str, manifest: Mapping[str, str], preflight: Mapping[str, Any]) -> dict[str, Any]:
    raw_path, target_path, start_path = h6_c22._source_files(record_id, manifest)
    if not raw_path.is_file():
        raise ValueError("missing_raw_fluorescence")
    raw = np.loadtxt(raw_path, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError("raw_fluorescence_not_matrix")
    manifest_frames = manifest.get("frame_count")
    if manifest_frames is not None and int(manifest_frames) != int(raw.shape[0]):
        raise ValueError("manifest_frame_count_mismatch")
    rate_hz = float(manifest["rate_hz"])
    try:
        H, block_frames, edges = h6_c15.build_uniform_block_edges(raw.shape[0], rate_hz)
    except h6_core.H6Failure as error:
        raise ValueError("uniform_block_support_failure") from error
    targets = np.atleast_1d(np.loadtxt(target_path, dtype=np.int64)) if target_path.is_file() else np.empty(0, dtype=np.int64)
    starts = np.atleast_1d(np.loadtxt(start_path, dtype=np.int64)) if start_path.is_file() else np.empty(0, dtype=np.int64)
    if targets.shape != starts.shape:
        raise ValueError("stim_text_length_mismatch")
    log_path = h6_c22._event_log_path(record_id)
    log_events, log_available = h6_c22._load_log_events(log_path, raw.shape[0])
    if not log_available:
        raise ValueError("missing_event_log_no_quiet_prefix_inference")
    text_unmapped, _ = h6_c22._read_text_events(targets, starts, raw.shape[1], raw.shape[0], {})
    union_unmapped = h6_c22._merge_log_and_text_events(log_events, text_unmapped)
    quiet_end, first_onset = _quiet_prefix_window(union_unmapped, int(H))
    mismatch = _preflight_metadata_matches(preflight, raw, rate_hz, H, quiet_end, first_onset)
    if mismatch is not None:
        raise ValueError(mismatch)
    if quiet_end < 4 * int(H):
        raise ValueError("quiet_prefix_shorter_than_4H")
    prefix = np.asarray(raw[:quiet_end], dtype=np.float64)
    valid = np.isfinite(prefix) & (prefix >= 0.0) & (prefix <= 200.0)
    kept_mask = valid.all(axis=0) & (np.std(np.where(valid, prefix, 0.0), axis=0) > 1e-6)
    if int(np.count_nonzero(kept_mask)) < 3:
        raise ValueError("fewer_than_3_quiet_prefix_channels")
    raw_to_kept = {int(channel): index for index, channel in enumerate(np.flatnonzero(kept_mask).tolist())}
    cleaned = np.asarray(raw[:, kept_mask], dtype=np.float64).copy()
    for channel in range(cleaned.shape[1]):
        previous = float(cleaned[quiet_end - 1, channel])
        for frame in range(quiet_end, cleaned.shape[0]):
            value = float(cleaned[frame, channel])
            if math.isfinite(value):
                previous = value
            else:
                cleaned[frame, channel] = previous
    np.clip(cleaned, 0.0, 200.0, out=cleaned)
    try:
        chart = h6_core.b1_core.PCAChart.fit(cleaned[:quiet_end])
        x = chart.transform(cleaned)
    except (h6_core.b1_core.NumericalFailure, ValueError, np.linalg.LinAlgError) as error:
        raise ValueError("quiet_prefix_pca3_rank_failure") from error
    p, d = h6_c22._pca_maps(chart)
    text_events, text_counts = h6_c22._read_text_events(targets, starts, raw.shape[1], raw.shape[0], raw_to_kept)
    union_events = h6_c22._merge_log_and_text_events(log_events, text_events)
    matched_events: list[dict[str, Any]] = []
    for position, event in enumerate(text_events):
        if not bool(event["valid_raw"]):
            continue
        matches = [item for item in union_events if item.get("source") == "opto_events_json" and item.get("text_index") == position]
        if len(matches) == 1 and bool(matches[0].get("valid")) and bool(matches[0].get("text_match")):
            matched_events.append(event)
    starts_all = np.asarray(sorted({int(event["start"]) for event in matched_events}), dtype=np.int64)
    true_dirs = {int(target): p[:, int(kept)] for target, kept in raw_to_kept.items()}
    phi_true = h6_c22._build_phi_from_directions(
        n_frames=x.shape[0], H_step=H, text_events=matched_events, directions=true_dirs,
    )
    standardized = (cleaned - chart.mean) / chart.scale
    return {
        "record_id": str(record_id), "rate_hz": rate_hz, "H": int(H), "block_frames": int(block_frames),
        "edges": np.asarray(edges, dtype=np.int64), "quiet_end": int(quiet_end),
        "y": cleaned, "standardized": standardized, "x": x, "chart": chart, "p": p, "d": d,
        "kept_mask": kept_mask, "raw_to_kept": raw_to_kept, "text_events": text_events,
        "log_events": log_events, "union_events": union_events, "matched_events": matched_events,
        "event_starts": starts_all, "event_log_available": bool(log_available),
        "text_counts": text_counts, "phi_true": phi_true,
    }


def _stage_anchors(record: Mapping[str, Any], start_block: int, end_block: int) -> np.ndarray:
    edges = np.asarray(record["edges"], dtype=np.int64)
    lo, hi = int(edges[start_block]), int(edges[end_block])
    H = int(record["H"])
    quiet_end = int(record["quiet_end"])
    anchors = sorted({int(start) - 1 for start in record["event_starts"]})
    return np.asarray([
        u for u in anchors
        if u >= max(lo, quiet_end, H) and u + 6 * H < hi and u + H < int(record["x"].shape[0])
    ], dtype=np.int64)


def _gram_condition_diagnostic(gram: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(gram, dtype=np.float64)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank < int(matrix.shape[0]):
        return {"rank": rank, "condition": None, "condition_status": "rank_deficient"}
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition):
        raise np.linalg.LinAlgError("nonfinite condition for a full-rank Gram matrix")
    return {"rank": rank, "condition": condition, "condition_status": "defined"}


def _ar_fit(records: Mapping[str, Mapping[str, Any]], record_ids: Sequence[str]) -> dict[str, Any]:
    grams: list[np.ndarray] = []
    rhs_values: list[np.ndarray] = []
    used: list[dict[str, Any]] = []
    for record_id in record_ids:
        record = records[record_id]
        H, quiet_end = int(record["H"]), int(record["quiet_end"])
        origins = np.arange(H, max(H, quiet_end - H), dtype=np.int64)
        if origins.size == 0:
            continue
        x = np.asarray(record["x"], dtype=np.float64)
        design = np.stack((x[origins], x[origins - H]), axis=-1)
        target = x[origins + H]
        denom = float(origins.size * 3)
        grams.append(np.einsum("nci,ncj->ij", design, design) / denom)
        rhs_values.append(np.einsum("nci,nc->i", design, target) / denom)
        used.append({"record_id": str(record_id), "n_background_origins": int(origins.size)})
    if not grams:
        raise ValueError("no_source_quiet_background_rows")
    gram = np.mean(np.stack(grams), axis=0)
    rhs = np.mean(np.stack(rhs_values), axis=0)
    scale = float(np.trace(gram) / 2.0)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("degenerate_source_AR_gram")
    coeff = np.linalg.solve(gram + AR_RIDGE * scale * np.eye(2), rhs)
    diagnostic = _gram_condition_diagnostic(gram)
    companion = np.asarray([[coeff[0], coeff[1]], [1.0, 0.0]], dtype=np.float64)
    return {
        "a": float(coeff[0]), "b": float(coeff[1]), "gram": gram,
        "rank": diagnostic["rank"], "condition": diagnostic["condition"],
        "condition_status": diagnostic["condition_status"],
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(companion)))),
        "records": used,
    }


def _baseline(record: Mapping[str, Any], origin: int, ar: Mapping[str, Any]) -> np.ndarray:
    H = int(record["H"])
    x = np.asarray(record["x"], dtype=np.float64)
    previous = x[int(origin) - H].copy()
    current = x[int(origin)].copy()
    values = np.empty((6, 3), dtype=np.float64)
    for step in range(6):
        next_value = float(ar["a"]) * current + float(ar["b"]) * previous
        values[step] = next_value
        previous, current = current, next_value
    return values


def _activity(record: Mapping[str, Any], query_frame: int) -> np.ndarray:
    H = int(record["H"])
    delta = int(query_frame) - np.asarray(record["event_starts"], dtype=np.int64)
    active_bins = delta[(delta >= 0) & (delta < 6 * H)] // H
    return np.bincount(active_bins, minlength=6).astype(np.float64, copy=False)


def _scalar_feature(record: Mapping[str, Any], origin: int) -> np.ndarray:
    x = np.asarray(record["x"], dtype=np.float64)
    z = x[int(origin)]
    delta = z - x[int(origin) - int(record["H"])]
    z_unit = z / (1.0 + float(np.linalg.norm(z)))
    delta_unit = delta / (1.0 + float(np.linalg.norm(delta)))
    origin_activity = _activity(record, int(origin))
    result = np.empty((6, 3, 24), dtype=np.float64)
    for step in range(1, 7):
        step_activity = _activity(record, int(origin) + step * int(record["H"]))
        result[step - 1] = np.concatenate((
            z_unit[:, None] * step_activity[None, :],
            z_unit[:, None] * origin_activity[None, :],
            delta_unit[:, None] * step_activity[None, :],
            delta_unit[:, None] * origin_activity[None, :],
        ), axis=1)
    return result


def _iso_feature(record: Mapping[str, Any], origin: int, phi: np.ndarray | None = None) -> np.ndarray:
    feature_stream = np.asarray(record["phi_true"] if phi is None else phi, dtype=np.float64)
    H = int(record["H"])
    origin_phi = feature_stream[int(origin)].T
    result = np.empty((6, 3, 12), dtype=np.float64)
    for step in range(1, 7):
        result[step - 1] = np.concatenate((feature_stream[int(origin) + step * H].T, origin_phi), axis=1)
    return result


def _event_arrays(
    record: Mapping[str, Any], anchors: Sequence[int], ar: Mapping[str, Any], *, phi: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    scalar_features: list[np.ndarray] = []
    iso_features: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    baselines: list[np.ndarray] = []
    for origin_raw in anchors:
        origin = int(origin_raw)
        baseline = _baseline(record, origin, ar)
        actual = np.asarray(record["x"], dtype=np.float64)[origin + np.arange(1, 7, dtype=np.int64) * int(record["H"])]
        scalar_features.append(_scalar_feature(record, origin))
        iso_features.append(_iso_feature(record, origin, phi))
        residuals.append(actual - baseline)
        targets.append(actual)
        baselines.append(baseline)
    if not scalar_features:
        return {
            "scalar": np.empty((0, 6, 3, 24)), "iso": np.empty((0, 6, 3, 12)),
            "residual": np.empty((0, 6, 3)), "target": np.empty((0, 6, 3)),
            "baseline": np.empty((0, 6, 3)),
        }
    return {
        "scalar": np.stack(scalar_features), "iso": np.stack(iso_features),
        "residual": np.stack(residuals), "target": np.stack(targets),
        "baseline": np.stack(baselines),
    }


def _aggregate_gram(data: Mapping[str, Mapping[str, np.ndarray]], feature_key: str, target_key: str) -> tuple[np.ndarray, np.ndarray, int]:
    grams: list[np.ndarray] = []
    rhs_values: list[np.ndarray] = []
    total_events = 0
    for arrays in data.values():
        features = np.asarray(arrays[feature_key], dtype=np.float64)
        targets = np.asarray(arrays[target_key], dtype=np.float64)
        if features.shape[0] == 0:
            continue
        denom = float(features.shape[0] * features.shape[1] * features.shape[2])
        grams.append(np.einsum("nsdp,nsdq->pq", features, features) / denom)
        rhs_values.append(np.einsum("nsdp,nsd->p", features, targets) / denom)
        total_events += int(features.shape[0])
    if not grams:
        raise ValueError("no_labeled_source_event_rows")
    return np.mean(np.stack(grams), axis=0), np.mean(np.stack(rhs_values), axis=0), total_events


def _fit_ridge(gram: np.ndarray, rhs: np.ndarray, lam: float) -> tuple[np.ndarray, dict[str, Any]]:
    p = int(gram.shape[0])
    trace_scale = float(np.trace(gram) / p)
    if not math.isfinite(trace_scale) or trace_scale <= 0.0:
        raise ValueError("degenerate_event_design_gram")
    beta = np.linalg.solve(gram + float(lam) * trace_scale * np.eye(p), rhs)
    diagnostic = _gram_condition_diagnostic(gram)
    return beta, {
        **diagnostic, "trace_scale": trace_scale, "gram_sha256": _array_sha256(gram),
    }


def _predict(features: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.einsum("nsdp,p->nsd", np.asarray(features, dtype=np.float64), np.asarray(beta, dtype=np.float64))


def _w24_mse(target: np.ndarray, prediction: np.ndarray) -> float:
    idx = np.asarray(W24_STEPS, dtype=np.int64) - 1
    error = np.asarray(target, dtype=np.float64)[:, idx] - np.asarray(prediction, dtype=np.float64)[:, idx]
    return float(np.mean(np.sum(error * error, axis=(1, 2)) / 9.0))


def _w46_mse(target: np.ndarray, prediction: np.ndarray) -> float:
    idx = np.asarray(W46_STEPS, dtype=np.int64) - 1
    error = np.asarray(target, dtype=np.float64)[:, idx] - np.asarray(prediction, dtype=np.float64)[:, idx]
    return float(np.mean(np.sum(error * error, axis=(1, 2)) / 9.0))


def _select_lambda(scores: Mapping[float, Sequence[float]]) -> tuple[float | None, dict[str, Any]]:
    summary = {str(lam): (float(np.mean(values)) if values else None) for lam, values in scores.items()}
    valid = [(float(np.mean(values)), float(lam)) for lam, values in scores.items() if values]
    if not valid:
        return None, {"mean_validation_mse_by_lambda": summary, "selected_lambda": None, "n_validation_records": 0}
    best_score = min(score for score, _ in valid)
    tied = [lam for score, lam in valid if math.isclose(score, best_score, rel_tol=1e-12, abs_tol=1e-12)]
    chosen = max(tied)
    return chosen, {
        "mean_validation_mse_by_lambda": summary, "selected_lambda": chosen,
        "n_validation_records": len(scores[chosen]), "larger_lambda_wins_ties": True,
    }


def _select_scalar_lambda(records: Mapping[str, Mapping[str, Any]], source_ids: Sequence[str]) -> tuple[float | None, dict[str, Any]]:
    scores: dict[float, list[float]] = {lam: [] for lam in RIDGE_GRID}
    record_notes: list[dict[str, Any]] = []
    for val_id in source_ids:
        train_ids = [record_id for record_id in source_ids if record_id != val_id]
        try:
            ar = _ar_fit(records, train_ids)
            train_data: dict[str, dict[str, np.ndarray]] = {}
            for train_id in train_ids:
                anchors = _stage_anchors(records[train_id], 0, 8)
                if anchors.size:
                    train_data[train_id] = _event_arrays(records[train_id], anchors, ar)
            gram, rhs, _ = _aggregate_gram(train_data, "scalar", "residual")
            val_anchors = _stage_anchors(records[val_id], 8, 10)
            if not val_anchors.size:
                record_notes.append({"record_id": val_id, "status": "no_inner_validation_events"})
                continue
            val = _event_arrays(records[val_id], val_anchors, ar)
            outcomes: list[float] = []
            for lam in RIDGE_GRID:
                beta, _ = _fit_ridge(gram, rhs, lam)
                outcomes.append(_w24_mse(val["target"], val["baseline"] + _predict(val["scalar"], beta)))
                scores[lam].append(outcomes[-1])
            record_notes.append({"record_id": val_id, "status": "scored", "n_validation_events": int(val_anchors.size), "mse_by_lambda": outcomes})
        except (ValueError, np.linalg.LinAlgError) as error:
            record_notes.append({"record_id": val_id, "status": "unsupported", "reason": str(error)[:100]})
    selected, report = _select_lambda(scores)
    report["records"] = record_notes
    report["source_ids"] = list(source_ids)
    return selected, report


def _select_iso_lambda(
    records: Mapping[str, Mapping[str, Any]], source_ids: Sequence[str], scalar_lambda: float,
) -> tuple[float | None, dict[str, Any]]:
    scores: dict[float, list[float]] = {lam: [] for lam in RIDGE_GRID}
    record_notes: list[dict[str, Any]] = []
    for val_id in source_ids:
        train_ids = [record_id for record_id in source_ids if record_id != val_id]
        try:
            ar = _ar_fit(records, train_ids)
            scalar_train: dict[str, dict[str, np.ndarray]] = {}
            for train_id in train_ids:
                anchors = _stage_anchors(records[train_id], 0, 8)
                if anchors.size:
                    scalar_train[train_id] = _event_arrays(records[train_id], anchors, ar)
            scalar_gram, scalar_rhs, _ = _aggregate_gram(scalar_train, "scalar", "residual")
            scalar_beta, _ = _fit_ridge(scalar_gram, scalar_rhs, scalar_lambda)
            iso_train: dict[str, dict[str, np.ndarray]] = {}
            for train_id, arrays in scalar_train.items():
                residual = arrays["residual"] - _predict(arrays["scalar"], scalar_beta)
                iso_train[train_id] = {"iso": arrays["iso"], "residual": residual}
            iso_gram, iso_rhs, _ = _aggregate_gram(iso_train, "iso", "residual")
            val_anchors = _stage_anchors(records[val_id], 8, 10)
            if not val_anchors.size:
                record_notes.append({"record_id": val_id, "status": "no_inner_validation_events"})
                continue
            val = _event_arrays(records[val_id], val_anchors, ar)
            scalar_pred = val["baseline"] + _predict(val["scalar"], scalar_beta)
            scalar_resid = val["target"] - scalar_pred
            for lam in RIDGE_GRID:
                iso_beta, _ = _fit_ridge(iso_gram, iso_rhs, lam)
                total = scalar_pred + _predict(val["iso"], iso_beta)
                score = _w24_mse(val["target"], total)
                scores[lam].append(score)
            record_notes.append({"record_id": val_id, "status": "scored", "n_validation_events": int(val_anchors.size), "scalar_validation_mse": _w24_mse(val["target"], scalar_pred), "iso_increment_target_rms": float(np.sqrt(np.mean(scalar_resid * scalar_resid)))})
        except (ValueError, np.linalg.LinAlgError) as error:
            record_notes.append({"record_id": val_id, "status": "unsupported", "reason": str(error)[:100]})
    selected, report = _select_lambda(scores)
    report["records"] = record_notes
    report["source_ids"] = list(source_ids)
    report["scalar_lambda_frozen"] = float(scalar_lambda)
    return selected, report


def _fit_final_source(
    records: Mapping[str, Mapping[str, Any]], source_ids: Sequence[str], scalar_lambda: float, iso_lambda: float,
) -> dict[str, Any]:
    ar = _ar_fit(records, source_ids)
    scalar_data: dict[str, dict[str, np.ndarray]] = {}
    for record_id in source_ids:
        anchors = _stage_anchors(records[record_id], 0, 10)
        if anchors.size:
            scalar_data[record_id] = _event_arrays(records[record_id], anchors, ar)
    scalar_gram, scalar_rhs, scalar_events = _aggregate_gram(scalar_data, "scalar", "residual")
    scalar_beta, scalar_diag = _fit_ridge(scalar_gram, scalar_rhs, scalar_lambda)
    iso_data: dict[str, dict[str, np.ndarray]] = {}
    for record_id, arrays in scalar_data.items():
        residual = arrays["residual"] - _predict(arrays["scalar"], scalar_beta)
        iso_data[record_id] = {"iso": arrays["iso"], "residual": residual}
    iso_gram, iso_rhs, iso_events = _aggregate_gram(iso_data, "iso", "residual")
    iso_beta, iso_diag = _fit_ridge(iso_gram, iso_rhs, iso_lambda)
    return {
        "ar": ar, "scalar_beta": scalar_beta, "iso_beta": iso_beta,
        "scalar_gram": scalar_gram, "iso_gram": iso_gram,
        "scalar_diag": scalar_diag, "iso_diag": iso_diag,
        "scalar_train_events": scalar_events, "iso_train_events": iso_events,
        "scalar_train_records": sorted(scalar_data), "iso_train_records": sorted(iso_data),
    }


def _source_calibration_covariance(
    records: Mapping[str, Mapping[str, Any]], source_ids: Sequence[str], model: Mapping[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    per_record: list[np.ndarray] = []
    notes: list[dict[str, Any]] = []
    for record_id in source_ids:
        record = records[record_id]
        anchors = _stage_anchors(record, 10, 12)
        if not anchors.size:
            notes.append({"record_id": record_id, "n_calibration_events": 0, "status": "no_calibration_events"})
            continue
        arrays = _event_arrays(record, anchors, model["ar"])
        mean = arrays["baseline"] + _predict(arrays["scalar"], model["scalar_beta"])
        errors = arrays["target"] - mean
        cov = np.einsum("nic,njc->ij", errors, errors) / (float(anchors.size) * 3.0)
        per_record.append(cov)
        notes.append({"record_id": record_id, "n_calibration_events": int(anchors.size), "status": "used"})
    if not per_record:
        raise ValueError("no_source_calibration_events")
    steps = np.mean(np.stack(per_record), axis=0)
    steps = (steps + steps.T) * 0.5 + COV_JITTER * np.eye(6)
    np.linalg.cholesky(steps)
    return steps, notes


def _candidate_origins(record: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(sorted({int(event["start"]) - 1 for event in record["text_events"]}), dtype=np.int64)


def _focal_rows(record: Mapping[str, Any], window_end_step: int, *, strict: bool = False) -> tuple[list[dict[str, Any]], dict[str, int]]:
    origins = _candidate_origins(record)
    _, rows, reasons = h6_c22._focal_support(
        origins=origins, H_step=int(record["H"]), union_events=record["union_events"],
        model_events=record["text_events"], event_log_available=bool(record["event_log_available"]),
        window_end_step=int(window_end_step), history_blocks=3, strict=bool(strict),
    )
    return rows, reasons


def _supported_rows(record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], start_block: int, end_block: int) -> list[dict[str, Any]]:
    edges, H = np.asarray(record["edges"], dtype=np.int64), int(record["H"])
    lo, hi = int(edges[start_block]), int(edges[end_block])
    return [dict(row) for row in rows if (
        int(row["test_origin"]) >= max(lo, int(record["quiet_end"]), H)
        and int(row["test_origin"]) + 6 * H < hi
    )]


def _matched_common_rows(
    record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], directions: Mapping[int, np.ndarray], window_end: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    H = int(record["H"])
    kept_rows: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    for row in rows:
        origin = int(row["test_origin"])
        target = int(row["target_raw"])
        if target not in directions:
            reasons["focal_target_unmatched"] = reasons.get("focal_target_unmatched", 0) + 1
            continue
        low = origin - 6 * H + 1
        high = origin + int(window_end) * H
        bad = False
        for event in record["union_events"]:
            start = int(event["start"])
            if not low <= start <= high:
                continue
            event_target = event.get("target")
            text_index = event.get("text_index")
            text_match = None
            if text_index is not None and 0 <= int(text_index) < len(record["text_events"]):
                text_match = record["text_events"][int(text_index)]
            if (
                event_target is None or text_match is None or not bool(text_match["valid_raw"])
                or not bool(text_match["kept"]) or int(event_target) not in directions
                or (event.get("source") == "opto_events_json" and not bool(event.get("valid")))
            ):
                bad = True
                break
        if bad:
            reasons["unknown_or_unmatched_onset_in_phi_support"] = reasons.get("unknown_or_unmatched_onset_in_phi_support", 0) + 1
            continue
        kept_rows.append(dict(row))
    reasons["supported"] = len(kept_rows)
    return kept_rows, reasons


def _row_anchors(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([int(row["test_origin"]) for row in rows], dtype=np.int64)


def _target_feature_matching(record: Mapping[str, Any]) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    features, prefix_counts, total_counts = h6_c22._target_features(
        rec={"y": record["y"]}, chart=record["chart"], text_events=record["text_events"],
        prefix_end=int(record["quiet_end"]), raw_to_kept=record["raw_to_kept"], p=record["p"],
    )
    match = h6_c22._match_target_identity(
        features=features, prefix_counts=prefix_counts, total_counts=total_counts,
        record_id=str(record["record_id"]),
    )
    directions = h6_c22._matched_directions(p=record["p"], raw_to_kept=record["raw_to_kept"], mapping=match["mapping"])
    return directions, {
        "n_targets": int(match["n_targets"]), "n_matched": int(match["n_matched"]),
        "n_unmatched": int(match["n_unmatched"]), "groups": match["groups"],
        "assignments": match["assignments"],
    }


def _covariance_subset(steps_cov: np.ndarray, steps: Sequence[int]) -> np.ndarray:
    indices = np.asarray(steps, dtype=np.int64) - 1
    step_cov = np.asarray(steps_cov, dtype=np.float64)[np.ix_(indices, indices)]
    return np.kron(step_cov, np.eye(3, dtype=np.float64))


def _energy_score(draws_a: np.ndarray, draws_b: np.ndarray, target: np.ndarray) -> float:
    first_draws = np.asarray(draws_a, dtype=np.float64)
    second_draws = np.asarray(draws_b, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64).reshape(-1)
    first = float(np.mean(np.linalg.norm(first_draws - truth[None, :], axis=1)))
    cross = np.linalg.norm(first_draws[:, None, :] - second_draws[None, :, :], axis=2)
    return first - 0.5 * float(np.mean(cross))


def _score_distribution(
    mean: np.ndarray, target: np.ndarray, covariance: np.ndarray, standard_normals: np.ndarray,
) -> dict[str, Any]:
    flat_mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    flat_target = np.asarray(target, dtype=np.float64).reshape(-1)
    cov = np.asarray(covariance, dtype=np.float64)
    chol = np.linalg.cholesky(cov)
    noise = np.asarray(standard_normals, dtype=np.float64) @ chol.T
    draws = flat_mean[None, None, :] + noise
    residual = flat_target - flat_mean
    whitened = np.linalg.solve(chol, residual)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    n_dim = int(flat_target.size)
    nll = 0.5 * (n_dim * math.log(2.0 * math.pi) + logdet + float(whitened @ whitened))
    marginal_sd = np.sqrt(np.diag(cov))
    margins = {}
    for level, z_value in NORMAL_MARGIN.items():
        margins[level] = float(np.mean(np.abs(residual) <= float(z_value) * marginal_sd))
    mahal_sq = float(whitened @ whitened)
    joint = {level: bool(mahal_sq <= float(chi2.ppf(float(level) / 100.0, n_dim))) for level in ("50", "80", "90")}
    return {
        "energy_score": _energy_score(draws[0], draws[1], flat_target), "nll": float(nll),
        "sse_9d": float(residual @ residual), "mse_coordinate": float(np.mean(residual * residual)),
        "marginal_coverage": margins, "joint_coverage": joint,
        "mahalanobis_sq": mahal_sq,
    }


def _stable_normals(protocol_hash: str, record_id: str, origin: int) -> np.ndarray:
    raw = hashlib.sha256(f"{protocol_hash}|{record_id}|{int(origin)}|C23_COMMON_DRAWS".encode()).digest()
    seed = int.from_bytes(raw[:8], "big", signed=False)
    return np.random.default_rng(seed).standard_normal((2, N_DRAWS, 18))


def _event_metrics(
    record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], model: Mapping[str, Any],
    cov_steps: np.ndarray, protocol_hash: str, *, arm: str, phi: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    anchors = _row_anchors(rows)
    arrays = _event_arrays(record, anchors, model["ar"], phi=phi)
    scalar = arrays["baseline"] + _predict(arrays["scalar"], model["scalar_beta"])
    if arm in {"SourceSharedIso", "SourceShared+8", "TargetTrained", "TargetDirectionMatchedShuffle"}:
        scalar = scalar + _predict(arrays["iso"], model["iso_beta"])
    forecasts: dict[int, np.ndarray] = {}
    window_metrics: dict[str, list[dict[str, Any]]] = {"W24": [], "W46": []}
    covs = {"W24": _covariance_subset(cov_steps, W24_STEPS), "W46": _covariance_subset(cov_steps, W46_STEPS)}
    for position, row in enumerate(rows):
        origin = int(row["test_origin"])
        mean6 = scalar[position]
        forecasts[origin] = mean6
        actual = arrays["target"][position]
        normals18 = _stable_normals(protocol_hash, str(record["record_id"]), origin)
        for name, steps in (("W24", W24_STEPS), ("W46", W46_STEPS)):
            indices = np.asarray(steps, dtype=np.int64) - 1
            standard = normals18.reshape(2, N_DRAWS, 6, 3)[:, :, indices, :].reshape(2, N_DRAWS, -1)
            score = _score_distribution(mean6[indices], actual[indices], covs[name], standard)
            window_metrics[name].append(score)
    def summarize(items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        if not items:
            return None
        out: dict[str, Any] = {}
        for key in ("energy_score", "nll", "sse_9d", "mse_coordinate", "mahalanobis_sq"):
            out[key] = float(np.mean([float(item[key]) for item in items]))
        out["marginal_coverage"] = {level: float(np.mean([float(item["marginal_coverage"][level]) for item in items])) for level in ("50", "80", "90")}
        out["joint_coverage"] = {level: float(np.mean([bool(item["joint_coverage"][level]) for item in items])) for level in ("50", "80", "90")}
        out["n_events"] = len(items)
        return out
    return {"W24": summarize(window_metrics["W24"]), "W46": summarize(window_metrics["W46"]), "n_events_scored": len(rows)}, forecasts

def _score_arm(
    record: Mapping[str, Any], w24_rows: Sequence[Mapping[str, Any]], w46_rows: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any], cov_steps: np.ndarray, protocol_hash: str, *, family: str,
    phi: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    w24: dict[str, Any] | None = None
    w46: dict[str, Any] | None = None
    forecasts: dict[int, np.ndarray] = {}
    if w24_rows:
        metrics, forecasts = _event_metrics(record, w24_rows, model, cov_steps, protocol_hash, arm=family, phi=phi)
        w24 = metrics["W24"]
    if w46_rows:
        metrics, _ = _event_metrics(record, w46_rows, model, cov_steps, protocol_hash, arm=family, phi=phi)
        w46 = metrics["W46"]
    return {
        "W24": w24, "W46": w46, "n_W24_events": len(w24_rows), "n_W46_events": len(w46_rows),
    }, forecasts


def _fit_increment(
    record: Mapping[str, Any], anchors: Sequence[int], ar: Mapping[str, Any], residual_after_source: np.ndarray,
    feature_kind: str, *, phi: np.ndarray | None = None, lam: float = ADAPT_RIDGE,
) -> tuple[np.ndarray, dict[str, Any]]:
    events = _event_arrays(record, anchors, ar, phi=phi)
    features = events[feature_kind]
    targets = np.asarray(residual_after_source, dtype=np.float64)
    if targets.shape != (len(anchors), 6, 3):
        raise ValueError("adaptation residual shape mismatch")
    data = {"target": {feature_kind: features, "residual": targets}}
    gram, rhs, _ = _aggregate_gram(data, feature_kind, "residual")
    return _fit_ridge(gram, rhs, lam)


def _adapt_target(
    record: Mapping[str, Any], base_model: Mapping[str, Any], anchors: Sequence[int],
    *, selected_scalar_lambda: float, selected_iso_lambda: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arrays = _event_arrays(record, anchors, base_model["ar"])
    scalar_source = arrays["baseline"] + _predict(arrays["scalar"], base_model["scalar_beta"])
    residual_scalar = arrays["target"] - scalar_source
    scalar_delta, scalar_diag = _fit_increment(record, anchors, base_model["ar"], residual_scalar, "scalar", lam=ADAPT_RIDGE)
    scalar_plus = base_model["scalar_beta"] + scalar_delta
    scalar_plus_pred = arrays["baseline"] + _predict(arrays["scalar"], scalar_plus)
    iso_residual = arrays["target"] - scalar_plus_pred - _predict(arrays["iso"], base_model["iso_beta"])
    iso_delta, iso_diag = _fit_increment(record, anchors, base_model["ar"], iso_residual, "iso", lam=ADAPT_RIDGE)
    scalar_arm = {**base_model, "scalar_beta": scalar_plus, "iso_beta": np.zeros(12, dtype=np.float64)}
    shared_arm = {**base_model, "scalar_beta": scalar_plus, "iso_beta": base_model["iso_beta"] + iso_delta}
    return (scalar_arm, shared_arm), {
        "budget": 8, "n_events": int(len(anchors)), "adaptation_ridge": ADAPT_RIDGE,
        "selected_source_scalar_lambda": float(selected_scalar_lambda),
        "selected_source_iso_lambda": float(selected_iso_lambda),
        "scalar_increment": scalar_diag, "iso_increment": iso_diag,
    }


def _target_trained_model(
    record: Mapping[str, Any], base_model: Mapping[str, Any], anchors: Sequence[int],
    scalar_lambda: float, iso_lambda: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arrays = _event_arrays(record, anchors, base_model["ar"])
    scalar_gram, scalar_rhs, n_events = _aggregate_gram({"target": arrays}, "scalar", "residual")
    scalar_beta, scalar_diag = _fit_ridge(scalar_gram, scalar_rhs, scalar_lambda)
    residual = arrays["residual"] - _predict(arrays["scalar"], scalar_beta)
    iso_gram, iso_rhs, _ = _aggregate_gram({"target": {"iso": arrays["iso"], "residual": residual}}, "iso", "residual")
    iso_beta, iso_diag = _fit_ridge(iso_gram, iso_rhs, iso_lambda)
    model = {**base_model, "scalar_beta": scalar_beta, "iso_beta": iso_beta}
    return model, {"n_events": n_events, "scalar_diagnostics": scalar_diag, "iso_diagnostics": iso_diag}


def _noself_metrics(
    record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], forecasts: Mapping[int, np.ndarray],
) -> dict[str, Any] | None:
    if not rows:
        return None
    per_event: list[dict[str, float]] = []
    for row in rows:
        origin = int(row["test_origin"])
        kept = int(row["kept_channel"])
        frames = [origin + step * int(record["H"]) for step in W24_STEPS]
        true = h6_c22._noself_true_delta(
            standardized_y=record["standardized"], p=record["p"], origin=origin,
            target_frames=frames, kept_channel=kept,
        )
        predicted = h6_c22._noself_forecast_delta(
            forecast_18d=np.asarray(forecasts[origin], dtype=np.float64).reshape(-1),
            anchor_x=record["x"], origin=origin, target_steps=W24_STEPS,
            kept_channel=kept, p=record["p"], d=record["d"],
        )
        raw_error = np.asarray(record["x"], dtype=np.float64)[frames] - np.asarray(forecasts[origin], dtype=np.float64)[np.asarray(W24_STEPS) - 1]
        per_event.append({
            "noself_mse": float(np.mean((true - predicted) ** 2)),
            "ordinary_chart_mse": float(np.mean(raw_error ** 2)),
        })
    return {
        "n_events": len(per_event),
        "noself_mse": float(np.mean([row["noself_mse"] for row in per_event])),
        "ordinary_chart_mse_same_events": float(np.mean([row["ordinary_chart_mse"] for row in per_event])),
        "interpretation": "Fixed decoder deletion operator; does not identify full-network propagation.",
    }


def _paired_summary(tasks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    differences: list[float] = []
    for record_id in sorted(tasks):
        row = tasks[record_id]
        scalar = row.get("arms", {}).get("ScalarPulse", {}).get("W24")
        shared = row.get("arms", {}).get("SourceSharedIso", {}).get("W24")
        if scalar is not None and shared is not None:
            differences.append(float(shared["energy_score"]) - float(scalar["energy_score"]))
    if not differences:
        return {"n_paired_records": 0, "mean_delta_es": None, "median_delta_es": None, "wins_source_shared_iso": 0, "delta_es_by_record": {}}
    per_record = {}
    for record_id, row in sorted(tasks.items()):
        scalar = row.get("arms", {}).get("ScalarPulse", {}).get("W24")
        shared = row.get("arms", {}).get("SourceSharedIso", {}).get("W24")
        if scalar is not None and shared is not None:
            per_record[record_id] = float(shared["energy_score"]) - float(scalar["energy_score"])
    values = list(per_record.values())
    return {
        "n_paired_records": len(values), "mean_delta_es": float(np.mean(values)),
        "median_delta_es": float(np.median(values)), "wins_source_shared_iso": int(sum(value < 0.0 for value in values)),
        "delta_es_by_record": per_record,
        "interpretation": "Descriptive recording-level summaries only; recordings are not verified animals.",
    }


def _outer_source_ids(eligible_ids: Sequence[str], target_id: str) -> list[str]:
    source_ids = [str(record_id) for record_id in eligible_ids if str(record_id) != str(target_id)]
    if str(target_id) in source_ids:
        raise AssertionError("outer target leaked into its source set")
    return source_ids


def _analyse_target(
    target_id: str, records: Mapping[str, Mapping[str, Any]], eligible_ids: Sequence[str],
    c22_gate_supported: bool, protocol_hash: str,
) -> dict[str, Any]:
    source_ids = _outer_source_ids(eligible_ids, target_id)
    target = records[target_id]
    task: dict[str, Any] = {
        "record_id": target_id, "status": "unsupported", "source_ids": source_ids,
        "excludes_target_from_all_source_fits": target_id not in source_ids,
        "target_chart_quiet_prefix_frames": [0, int(target["quiet_end"])],
    }
    if len(source_ids) < 2:
        task["reason"] = "fewer_than_two_outer_source_records"
        return task
    scalar_lambda, scalar_selection = _select_scalar_lambda(records, source_ids)
    if scalar_lambda is None:
        task["reason"] = "no_source_groupwise_scalar_validation_support"
        task["scalar_lambda_selection"] = scalar_selection
        return task
    iso_lambda, iso_selection = _select_iso_lambda(records, source_ids, scalar_lambda)
    if iso_lambda is None:
        task["reason"] = "no_source_groupwise_iso_validation_support"
        task["scalar_lambda_selection"] = scalar_selection
        task["iso_lambda_selection"] = iso_selection
        return task
    base = _fit_final_source(records, source_ids, scalar_lambda, iso_lambda)
    cov_steps, calibration_notes = _source_calibration_covariance(records, source_ids, base)
    task.update({
        "status": "fitted", "source_ids": source_ids,
        "scalar_lambda_selection": scalar_selection, "iso_lambda_selection": iso_selection,
        "selected_scalar_lambda": float(scalar_lambda), "selected_iso_lambda": float(iso_lambda),
        "source_background": {
            "a": base["ar"]["a"], "b": base["ar"]["b"],
            "spectral_radius": base["ar"]["spectral_radius"], "rank": base["ar"]["rank"],
            "condition": base["ar"]["condition"], "ridge": AR_RIDGE,
            "records": base["ar"]["records"],
        },
        "source_fit": {
            "scalar_train_records": base["scalar_train_records"], "scalar_train_events": base["scalar_train_events"],
            "iso_train_records": base["iso_train_records"], "iso_train_events": base["iso_train_events"],
            "scalar_beta": base["scalar_beta"].tolist(), "iso_beta": base["iso_beta"].tolist(),
            "scalar_design": base["scalar_diag"], "iso_increment_design": base["iso_diag"],
            "scalar_feature_sha256": base["scalar_diag"]["gram_sha256"],
            "iso_feature_sha256": base["iso_diag"]["gram_sha256"],
        },
        "source_calibration": {"records": calibration_notes, "n_records_used": sum(row["status"] == "used" for row in calibration_notes),
                                "n_events": sum(int(row["n_calibration_events"]) for row in calibration_notes),
                                "C_steps": cov_steps.tolist(), "C_steps_sha256": _array_sha256(cov_steps),
                                "jitter": COV_JITTER},
    })
    if len(eligible_ids) < 3:
        task["status"] = "unsupported"
        task["reason"] = "fewer_than_three_metadata_eligible_records"
        return task
    main_rows, main_reasons = _focal_rows(target, 4)
    main_rows = _supported_rows(target, main_rows, 12, len(target["edges"]) - 1)
    w46_rows, w46_reasons = _focal_rows(target, 6)
    w46_rows = _supported_rows(target, w46_rows, 12, len(target["edges"]) - 1)
    task["support"] = {
        "W24_focal_support_reasons": main_reasons, "W24_test_events": len(main_rows),
        "W46_focal_support_reasons": w46_reasons, "W46_test_events": len(w46_rows),
        "W24_events_with_later_onset_through_plus6H": sum(
            any(int(event["start"]) > int(row["test_origin"]) + 4 * int(target["H"])
                and int(event["start"]) <= int(row["test_origin"]) + 6 * int(target["H"])
                for event in target["union_events"])
            for row in main_rows
        ),
    }
    if not main_rows:
        task["status"] = "no_test_support"
        task["reason"] = "no_C22_valid_isolated_W24_test_events"
        return task
    arms: dict[str, dict[str, Any]] = {}
    forecasts_by_arm: dict[str, dict[int, np.ndarray]] = {}
    for arm in ("ScalarPulse", "SourceSharedIso"):
        metric, forecast = _score_arm(
            target, main_rows, w46_rows, base, cov_steps, protocol_hash, family=arm,
        )
        arms[arm] = metric
        forecasts_by_arm[arm] = forecast
    pretest_all = _stage_anchors(target, 0, 12)
    budget_rows, budget_reasons = _focal_rows(target, 4)
    budget_rows = _supported_rows(target, budget_rows, 0, 12)
    budget_rows = [row for row in budget_rows if int(row["test_origin"]) + 6 * int(target["H"]) < int(target["edges"][12])]
    budget_rows.sort(key=lambda row: (int(row["test_origin"]), int(row["event_index"])))
    if pretest_all.size:
        try:
            target_model, target_trained_note = _target_trained_model(target, base, pretest_all, scalar_lambda, iso_lambda)
            arms["TargetTrained"], _ = _score_arm(
                target, main_rows, w46_rows, target_model, cov_steps, protocol_hash, family="TargetTrained",
            )
            arms["TargetTrained"]["training"] = target_trained_note
        except (ValueError, np.linalg.LinAlgError) as error:
            arms["TargetTrained"] = {
                "status": "unsupported", "reason": str(error)[:100],
                "n_pretest_events": int(pretest_all.size), "W24": None, "W46": None,
            }
    else:
        arms["TargetTrained"] = {
            "status": "unsupported", "reason": "no_eligible_pretest_labeled_events",
            "n_pretest_events": 0, "W24": None, "W46": None,
        }
    if len(budget_rows) >= 8:
        selected_budget = budget_rows[:8]
        budget_anchors = _row_anchors(selected_budget)
        try:
            budget_models, budget_note = _adapt_target(
                target, base, budget_anchors,
                selected_scalar_lambda=scalar_lambda, selected_iso_lambda=iso_lambda,
            )
            scalar8, shared8 = budget_models
            arms["ScalarPulse+8"], _ = _score_arm(
                target, main_rows, w46_rows, scalar8, cov_steps, protocol_hash, family="ScalarPulse",
            )
            arms["SourceShared+8"], _ = _score_arm(
                target, main_rows, w46_rows, shared8, cov_steps, protocol_hash, family="SourceSharedIso",
            )
            arms["ScalarPulse+8"]["budget_training"] = budget_note
            arms["SourceShared+8"]["budget_training"] = budget_note
            arms["budget_support"] = {
                "status": "supported_exactly_8", "selected_event_origins": budget_anchors.tolist(),
                "candidate_count": len(budget_rows), "eligibility_reasons": budget_reasons,
            }
        except (ValueError, np.linalg.LinAlgError) as error:
            arms["ScalarPulse+8"] = {"status": "unsupported", "reason": str(error)[:100], "W24": None, "W46": None}
            arms["SourceShared+8"] = {"status": "unsupported", "reason": str(error)[:100], "W24": None, "W46": None}
    else:
        unsupported_budget = {
            "status": "unsupported", "reason": "fewer_than_8_eligible_pretest_events",
            "n_eligible": len(budget_rows), "budget": 8, "W24": None, "W46": None,
        }
        arms["ScalarPulse+8"] = dict(unsupported_budget)
        arms["SourceShared+8"] = dict(unsupported_budget)
        arms["budget_support"] = {
            "status": "unsupported_exact_8_not_met", "candidate_count": len(budget_rows),
            "budget": 8, "eligibility_reasons": budget_reasons,
        }
    shuffled_directions, match_report = _target_feature_matching(target)
    phi_shuffle = h6_c22._build_phi_from_directions(
        n_frames=target["x"].shape[0], H_step=target["H"], text_events=target["matched_events"],
        directions=shuffled_directions,
    )
    common_rows, common_reasons = _matched_common_rows(target, main_rows, shuffled_directions, 4)
    common_w46_rows, common_w46_reasons = _matched_common_rows(target, w46_rows, shuffled_directions, 6)
    common_metrics: dict[str, Any] = {"W24_events": len(common_rows), "W46_events": len(common_w46_rows)}
    if common_rows:
        for family in ("ScalarPulse", "SourceSharedIso"):
            common_metrics[family], _ = _score_arm(
                target, common_rows, common_w46_rows, base, cov_steps, protocol_hash, family=family,
            )
        common_metrics["TargetDirectionMatchedShuffle"], _ = _score_arm(
            target, common_rows, common_w46_rows, base, cov_steps, protocol_hash,
            family="SourceSharedIso", phi=phi_shuffle,
        )
        arms["TargetDirectionMatchedShuffle"] = common_metrics["TargetDirectionMatchedShuffle"]
    else:
        arms["TargetDirectionMatchedShuffle"] = {
            "status": "unsupported_no_matched_common_support", "n_events": 0, "W24": None, "W46": None,
        }
    task["matched_common_support"] = {
        **common_metrics, "W24_reasons": common_reasons, "W46_reasons": common_w46_reasons,
        "comparison_note": "All reported arms here use the same direction-matched common support.",
    }
    task["matched_shuffle"] = {
        **match_report, "common_support_events": len(common_rows),
        "common_support_reasons": common_reasons, "W46_common_support_events": len(common_w46_rows),
        "W46_common_support_reasons": common_w46_reasons,
        "interpretation": "Retrospective matched-direction falsifier only; no outcome-based pairing.",
    }
    if c22_gate_supported:
        for arm in ("ScalarPulse", "SourceSharedIso"):
            task.setdefault("noself", {})[arm] = _noself_metrics(target, main_rows, forecasts_by_arm[arm])
        task["noself"]["c22_description_gate_passed"] = True
    else:
        task["noself"] = {"status": "not_run_existing_C22_description_gate_not_supported"}
    task["arms"] = arms
    task["status"] = "scored_descriptive"
    return task


def run_analysis() -> dict[str, Any]:
    spec, protocol_hash = _load_protocol()
    if not PREFLIGHT_PATH.is_file():
        raise FileNotFoundError("C23 eligibility preflight has not been produced; no fitting or scoring was run")
    preflight_payload = h6_core.strict_json_load(PREFLIGHT_PATH)
    if preflight_payload.get("status") != "complete":
        raise ValueError("C23 preflight is not complete; no fitting or scoring was run")
    preflight_rows = _preflight_rows(preflight_payload)
    record_ids = _load_membership()
    scope = preflight_payload.get("scope", {})
    if (
        scope.get("fixed_to_C22_formal_roster") is not True
        or int(scope.get("record_count", -1)) != len(record_ids)
        or [str(record_id) for record_id in scope.get("record_ids", [])] != record_ids
    ):
        raise ValueError("C23 preflight scope is not the exact complete C22 Top26 roster")
    missing = [record_id for record_id in record_ids if record_id not in preflight_rows]
    if missing or len(preflight_rows) != len(record_ids):
        raise ValueError("C23 preflight records do not exactly cover the C22 Top26 roster")
    decision = preflight_payload.get("decision", {})
    if decision.get("confirmed_animal_transfer") != "blocked":
        result = {
            "schema": "omp.toyoshima.rollout_h6_c23_equivariant_transfer.results.v1",
            "status": "parent_review_required_confirmed_animal_transfer_not_blocked",
            "protocol_sha256": protocol_hash, "preflight_schema": preflight_payload.get("schema"),
            "preflight_status": preflight_payload.get("status"),
            "record_ledger": {
                record_id: {"preflight": preflight_rows[record_id], "status": "not_scored_parent_review"}
                for record_id in record_ids
            },
            "claim": "No fit or score was run; preflight does not authorize the retrospective branch.",
        }
        RESULT_PATH.write_text(json.dumps(h6_core.json_safe(result), indent=2, ensure_ascii=False, allow_nan=False) + "\\n", encoding="utf-8")
        return result
    if decision.get("retrospective_cross_record_feasibility") != "metadata_only_exploratory_branch_available":
        raise ValueError("C23 preflight did not explicitly authorize the locked exploratory branch")
    membership_payload = h6_core.strict_json_load(C22_PATH)
    preflight_sha = h6_core.sha256_file(PREFLIGHT_PATH)
    manifest = _load_manifest_rows()
    ledger: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for record_id in record_ids:
        row = preflight_rows[record_id]
        eligible, status = _preflight_status(row)
        ledger[record_id] = {"preflight_status": status, "preflight_metadata": row, "status": "excluded"}
        if not eligible:
            ledger[record_id]["reason"] = status
            continue
        if record_id not in manifest:
            ledger[record_id]["reason"] = "record_missing_from_manifest"
            continue
        try:
            record = _load_record(record_id, manifest[record_id], row)
            records[record_id] = record
            ledger[record_id].update({
                "status": "eligible", "H": int(record["H"]), "quiet_end": int(record["quiet_end"]),
                "n_quiet_kept_channels": int(np.count_nonzero(record["kept_mask"])),
                "n_text_events": len(record["text_events"]), "n_valid_matched_timestamps": len(record["matched_events"]),
                "n_blocks": int(len(record["edges"]) - 1),
                "chart_prefix_frames": [0, int(record["quiet_end"])],
            })
        except (ValueError, OSError, h6_core.H6Failure, np.linalg.LinAlgError) as error:
            ledger[record_id]["reason"] = str(error)[:120]
    eligible_ids = [record_id for record_id in record_ids if record_id in records]
    gate = membership_payload.get("summary", {}).get("interpretation_gates", {}).get("joint_non_target_gain_interpretation", {})
    c22_gate_supported = bool(gate.get("descriptive_support_for_non_target_gain", False))
    result: dict[str, Any] = {
        "schema": "omp.toyoshima.rollout_h6_c23_equivariant_transfer.results.v1",
        "status": "running_record_level_exploration", "cohort": "randi_top26",
        "protocol_sha256": protocol_hash, "preflight_schema": preflight_payload.get("schema"),
        "preflight_status": preflight_payload.get("status"), "preflight_sha256": preflight_sha,
        "membership_source": "existing C22 membership.record_ids", "record_ids": record_ids,
        "record_ledger": ledger, "n_metadata_eligible_records": len(eligible_ids),
        "identity_claim": "Recording ID is not animal identity; retrospective cross-recording feasibility only.",
        "schedule_caveat": "Optical event files are retrospectively conditioned; no signed issue clock or delivered-light claim.",
        "interpretation_limits": ["No animal bootstrap or p-values.", "No independent confirmation or equivalence claim.", "C0 and C24 remain HOLD."],
        "source_policy": "Each outer target record is excluded from source AR, pulse-head fitting, all nested validation fits, and source calibration covariance.",
    }
    if len(eligible_ids) < 3:
        result["status"] = "unsupported_fewer_than_three_eligible_records"
        result["tasks"] = {record_id: {"record_id": record_id, "status": "unsupported", "reason": ledger[record_id].get("reason", "fewer_than_three_metadata_eligible_records")} for record_id in record_ids}
        result["summary"] = {"n_eligible_records": len(eligible_ids), "n_scored_records": 0, "claim": "Insufficient eligible metadata support; no roster or window substitution."}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        RESULT_PATH.write_text(json.dumps(h6_core.json_safe(result), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        return result
    tasks: dict[str, dict[str, Any]] = {}
    for target_id in eligible_ids:
        tasks[target_id] = _analyse_target(target_id, records, eligible_ids, c22_gate_supported, protocol_hash)
    result["tasks"] = tasks
    result["summary"] = {
        "n_eligible_records": len(eligible_ids),
        "n_scored_records": sum(task.get("status") == "scored_descriptive" for task in tasks.values()),
        "n_targets_with_W24_events": sum(int(task.get("support", {}).get("W24_test_events", 0)) > 0 for task in tasks.values()),
        "paired_W24_source_shared_iso_minus_scalar": _paired_summary(tasks),
        "c22_noself_description_gate_supported": c22_gate_supported,
        "claim": "Exploratory leave-one-record-out feasibility only; record-level summaries are not animal-level inference.",
    }
    result["status"] = "complete_retrospective_cross_recording_feasibility"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _assert_finite_output(result)
    RESULT_PATH.write_text(json.dumps(h6_core.json_safe(result), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    result = run_analysis()
    print(json.dumps({"status": result.get("status"), "protocol_sha256": result.get("protocol_sha256"), "summary": result.get("summary", {})}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

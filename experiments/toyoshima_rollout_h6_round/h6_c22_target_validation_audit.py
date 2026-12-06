"""C22 frozen-target validation and schedule-information audit for RawRandi Top26."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict, deque
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c18_anchor_observer_card as h6_c18
import h6_c21_target_aware_opto_card as h6_c21
import h6_c21b_opto_probabilistic_card as h6_c21b

OUTPUT_DIR = ROUND_DIR / "c22_audit_results"
OUTPUT_PATH = OUTPUT_DIR / "c22_target_validation_audit_results.json"
C21_PATH = ROUND_DIR / "c21_fold2_results" / "c21_randi_top26.json"
C21B_PATH = ROUND_DIR / "c21_fold2_results" / "c21b_prob_randi_top26.json"
C21_CLEAN14_PATH = ROUND_DIR / "c21_fold2_results" / "c21_randi_clean14.json"
WINDOWS_9D: dict[str, tuple[int, int]] = {"W_24": (3, 12), "W_46": (9, 18)}
HORIZONS: dict[str, tuple[int, ...]] = {"W_24": (2, 3, 4), "W_46": (4, 5, 6)}
MATCH_CALIPER_Z = 1.5
MATCH_DUMMY_COST = 1000.0
MATCH_INVALID_COST = 1.0e8
MATCH_SEED = "C22_MATCHED_DIRECTION_TIE_V1"

# This descriptor is frozen before any C22 replay scores are computed.  Event JSON is
# explicitly retrospective: no plan-issuance time is present, so it cannot establish
# that a forecast-time deployment could have known the schedule.
PROTOCOL_SPEC: dict[str, Any] = {
    "schema": "omp.toyoshima.rollout_h6_c22_target_validation_audit.v1",
    "cohort": "randi_top26",
    "fold": 2,
    "purpose": "Replay frozen C17/C21/C21b predictions once and audit target identity, self-channel masking, and schedule-information sets on existing RawRandi fluorescence and event logs; no new wet experiment or image download.",
    "inputs": {
        "c21_archive": "c21_fold2_results/c21_randi_top26.json",
        "c21b_archive": "c21_fold2_results/c21b_prob_randi_top26.json",
        "clean14_role": "existing record-ID membership only; embedded sensitivity subgroup, no clean14 replay or new validation",
        "c17_scalar_arm": "saved randi_top26_valid_pulse task",
        "c17_no_driver": "exact C21b _fit_c17_no_task source-prefix reconstruction once when no saved task exists; no new mean-parameter search",
        "raw_to_kept": "C15 build_causal_raw_randi_record kept_channel_mask; raw target indices map only through that mask",
        "schedule_sources": ["stim_neurons.txt", "stim_volume_i.txt", "opto_events/<record_id>.json"],
        "schedule_caveat": "All files are post-hoc timestamp logs; no plan-issuance time is available. In-range JSON starts are conservatively treated as competing events even if invalid or targetless; this pre-score-locked rule is not evidence of delivered light or of no light.",
    },
    "test_support": {
        "origins": "exact C21b enumerate_common_8h_origins_step on final.test; sorted int64 origin digest and count are recorded",
        "c21b_onset_kept": "unchanged C21b definition: any kept stim_neurons/stim_volume_i onset in [u,u+H_step); used only as a replayed reference stratum",
        "main_focal_event": "exactly one C15-valid retained event with u < start < u+H_step; onset at u is not focal",
        "isolation_w24": "all other C15 or in-range logged JSON onsets, including invalid/unknown-target entries, excluded from inclusive [u-3H_step+1,u+4H_step]",
        "strict_isolation_w24": "same rule with inclusive [u-6H_step+1,u+4H_step]",
        "isolation_w46": "W46 diagnostic only; same focal-event rule, with no other onset through u+6H_step",
        "strict_isolation_w46": "W46 sensitivity with inclusive [u-6H_step+1,u+6H_step]",
        "quiet": "strict no logged onset (including invalid/unknown-target JSON events) on inclusive [u-6H_step+1,u+6H_step]; missing event log is never classified quiet",
        "exclusions": "Support is determined only by schedule validity, mapping, and fixed time windows, never prediction scores.",
    },
    "mechanism_a_noself": {
        "fit_only_chart": "whitened PCA P=Lambda^-1/2 V^T and minimum-norm decoder D=V Lambda^1/2; PD=I",
        "true_target": "Z_-k=(s[u+jH]-s[u]) @ (P M_k)^T, with s=(Y-mean)/scale and M_k deleting the focal measured channel",
        "forecast_target": "Zhat_-k=(I-v_k d_k^T) @ (xhat-x[u]); v_k=P[:,k], d_k=D[k,:]; frozen predictions never use future labels",
        "estimand": "W24 paired event-level MSE is primary; W46 is diagnostic and NA without its separately frozen +6H support. Compare each masked target only to predictions transformed with the same real-k operator.",
        "limitations": "This is a fixed minimum-norm increment decoder, not direct identification of full-network propagation; do not algebraically annihilate a single-event model by changing both sides to the same direction, and do not score masked truth against raw unmasked prediction.",
        "interpretation_gate": "W24 primary IsoKnown-ScalarPulse uses the main true-NoSelf isolated support; IsoKnown-IsoMatchedDirection uses its fixed matched common subset. Each per-record event-equal contrast needs >=5 paired records and both mean and median <0 for descriptive support; otherwise inconclusive, not a negative proof. Also report ordinary raw-coordinate MSE on the same events.",
    },
    "mechanism_b_matched_identity": {
        "candidates": "distinct raw kept stimulated targets in each record",
        "strata": "prefix observed target-event count 0/1/>=2 by full schedule-frequency bin 1/2/3-4/>=5",
        "features": "fit-only whitened loading norm; median brightness and MAD(first difference)/MAD(signal) from cleaned fluorescence through final.fit end",
        "distance": "within-stratum median/MAD robust-standardized Euclidean distance; fixed coordinate caliper abs(z_delta)<=1.5",
        "assignment": "minimum-cost one-to-one partial derangement, no self assignment; maximize eligible assignments before minimizing distance; fixed per-record seeded tie jitter",
        "direction": "same C21 theta, substitute partner loading direction scaled to the true target loading norm; schedule/timestamps/pulse widths unchanged; unmatched directions are zero and excluded from matched common support",
        "common_support": "For W24 require the focal target and all scheduled target directions entering observed-origin/forecast features to have nonzero matched directions, and no unknown/other log onsets; inspect the inclusive [u-6H_step+1,u+4H_step] because phi(u) includes bin b=5.",
        "interpretation": "Exploratory falsifier only, no p-values, no outcome-driven partner choice, and no claim that retrospective schedule metadata was available at deployment.",
    },
    "mechanism_c_schedule_information": {
        "IsoKnown": "frozen C21 iso_meta theta with full event-log stimulus stream",
        "IsoPastOnly": "frozen C21 iso_past_meta theta; at forecast step j zero phi target bins b<j, so only logged st<=u can affect that step",
        "IsoKnownMaskOnly": "diagnostic using the same iso_meta theta with only the future-bin mask; no extra fit",
        "comparison": "Each arm vs common NoDriver separately on all, unchanged C21b onset_kept, and strict quiet; never compare past-only target to full-future ScalarPulse as a fair win/loss.",
    },
    "probabilistic_interpretation": {
        "cells": "all/onset/quiet and other prelisted supported cells; a cell is descriptive only with >=5 records and >=10 origins per record",
        "coverage": "report marginal and joint 90% coverage and nominal error; +/-0.05 is a descriptive tolerance band, not automatic acceptance",
        "proper_scores": "Online-vs-static NLL/ES for the same mean cannot replace conditional coverage or risk discrimination",
        "risk_gate": "W24 support requires median Spearman(s,error)>0 and median high-error AUROC>0.5 and better than a matured-near-term residual / co-supported nominal schedule comparison; exposure-record associations are not confirmation.",
    },
    "windows_9d": {k: list(v) for k, v in WINDOWS_9D.items()},
    "matching_constants": {"coordinate_caliper_z": MATCH_CALIPER_Z, "seed_key": MATCH_SEED, "tie_jitter_max": 1e-10},
    "no_legacy_reruns": "Do not rerun C17-C21b scripts or old tests; rebuild only the frozen prediction streams required for this audit. No C23 decision is made.",
}
PROTOCOL_LOCK = {"spec": PROTOCOL_SPEC, "protocol_sha256": h6_core.canonical_sha256(PROTOCOL_SPEC)}


def _safe_float(value: Any) -> float | None:
    x = float(value)
    return x if math.isfinite(x) else None


def _sha256_array(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype="<i8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _mean_or_none(values: Sequence[float]) -> float | None:
    return _safe_float(np.mean(values)) if values else None


def _median_or_none(values: Sequence[float]) -> float | None:
    return _safe_float(np.median(values)) if values else None


def _freq_bin(value: int) -> str:
    if value <= 0:
        return "0"
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    if value <= 4:
        return "3-4"
    return ">=5"


def _prefix_count_bin(value: int) -> str:
    if value <= 0:
        return "0"
    if value == 1:
        return "1"
    return ">=2"


def _robust_scale(values: np.ndarray) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * 1.4826
    if not math.isfinite(mad) or mad < 1e-12:
        mad = float(np.std(values))
    return med, max(mad if math.isfinite(mad) else 0.0, 1e-8)


def _event_log_path(record_id: str) -> Path:
    return h6_c15.RANDI_LADDER_ROOT / "opto_events" / f"{record_id}.json"


def _load_log_events(path: Path, n_frames: int) -> tuple[list[dict[str, Any]], bool]:
    if not path.is_file():
        return [], False
    payload = h6_core.strict_json_load(path)
    rows = payload.get("events", [])
    if not isinstance(rows, list):
        raise ValueError(f"invalid opto_events schema in {path.name}: events is not a list")
    out: list[dict[str, Any]] = []
    for pos, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        try:
            start = int(row["start_frame"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= start < n_frames:
            continue
        target_value = row.get("target_index")
        try:
            target = int(target_value) if target_value is not None else None
        except (TypeError, ValueError):
            target = None
        end_value = row.get("end_frame")
        try:
            end = int(end_value) if end_value is not None else None
        except (TypeError, ValueError):
            end = None
        out.append({
            "source": "opto_events_json",
            "event_index": int(row.get("event_index", pos)),
            "target": target,
            "start": start,
            "valid": bool(row.get("valid", False)),
            "end": end,
            "duration": int(row["duration_frames"]) if row.get("duration_frames") is not None else None,
            "reason": row.get("reason"),
            "logged": True,
        })
    return out, True


def _merge_log_and_text_events(
    log_events: list[dict[str, Any]], text_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Union schedule onsets without double-counting a matching target/start pair."""
    by_key: dict[tuple[int | None, int], deque[int]] = defaultdict(deque)
    for i, event in enumerate(text_events):
        by_key[(event["target"], event["start"])].append(i)
    matched_text: set[int] = set()
    union: list[dict[str, Any]] = []
    for log_event in log_events:
        key = (log_event["target"], log_event["start"])
        index = None
        if by_key[key]:
            index = by_key[key].popleft()
            matched_text.add(index)
        union.append({
            **log_event,
            "text_match": index is not None,
            "text_index": index,
            "kept": bool(text_events[index]["kept"]) if index is not None else False,
            "text_valid_raw": bool(text_events[index]["valid_raw"]) if index is not None else False,
        })
    for index, event in enumerate(text_events):
        if index not in matched_text:
            union.append({
                **event,
                "source": "text_only",
                "logged": False,
                "text_match": False,
                "text_index": index,
                "valid": bool(event["valid_raw"]),
                "end": None,
                "duration": None,
                "reason": "no_matching_opto_events_json_entry",
            })
    union.sort(key=lambda e: (int(e["start"]), int(e["event_index"] if e.get("event_index") is not None else e.get("text_index", 0))))
    return union


def _pca_maps(chart: Any) -> tuple[np.ndarray, np.ndarray]:
    components = np.asarray(chart.components, dtype=np.float64)
    eigenvalues = np.asarray(chart.eigenvalues, dtype=np.float64)
    p = (components / np.sqrt(eigenvalues)[None, :]).T
    d = components * np.sqrt(eigenvalues)[None, :]
    if not np.allclose(p @ d, np.eye(3), rtol=1e-10, atol=1e-10):
        raise ValueError("fit-only whitened PCA basis does not satisfy P D = I")
    return p, d


def _noself_operator(chart: Any, kept_channel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, d = _pca_maps(chart)
    v_k = p[:, int(kept_channel)]
    d_k = d[int(kept_channel), :]
    a_k = np.eye(3, dtype=np.float64) - np.outer(v_k, d_k)
    return a_k, v_k, d_k


def _noself_true_delta(
    *, standardized_y: np.ndarray, p: np.ndarray, origin: int, target_frames: Sequence[int], kept_channel: int,
) -> np.ndarray:
    delta = np.asarray(standardized_y, dtype=np.float64)[np.asarray(target_frames, dtype=np.int64)] - np.asarray(standardized_y, dtype=np.float64)[int(origin)]
    p_masked = np.asarray(p, dtype=np.float64).copy()
    p_masked[:, int(kept_channel)] = 0.0
    return delta @ p_masked.T


def _noself_forecast_delta(
    *, forecast_18d: np.ndarray, anchor_x: np.ndarray, origin: int, target_steps: Sequence[int],
    kept_channel: int, p: np.ndarray, d: np.ndarray,
) -> np.ndarray:
    v_k = np.asarray(p, dtype=np.float64)[:, int(kept_channel)]
    d_k = np.asarray(d, dtype=np.float64)[int(kept_channel), :]
    a_k = np.eye(3, dtype=np.float64) - np.outer(v_k, d_k)
    forecast = np.asarray(forecast_18d, dtype=np.float64).reshape(6, 3)
    target = forecast[np.asarray(target_steps, dtype=np.int64) - 1]
    delta = target - np.asarray(anchor_x, dtype=np.float64)[int(origin)][None, :]
    return delta @ a_k.T


def _build_phi_from_directions(
    *, n_frames: int, H_step: int, text_events: Sequence[Mapping[str, Any]], directions: Mapping[int, np.ndarray],
    n_bins: int = 6,
) -> np.ndarray:
    phi = np.zeros((int(n_frames), int(n_bins), 3), dtype=np.float64)
    for event in text_events:
        if not bool(event["valid_raw"]):
            continue
        target = int(event["target"])
        if not bool(event["kept"]):
            continue
        vector = directions.get(target)
        if vector is None:
            continue
        start = int(event["start"])
        for bin_index in range(int(n_bins)):
            begin = start + bin_index * int(H_step)
            end = min(int(n_frames), start + (bin_index + 1) * int(H_step))
            if begin < int(n_frames) and end > begin:
                phi[begin:end, bin_index, :] += np.asarray(vector, dtype=np.float64)[None, :]
    return phi


def _target_features(
    *, rec: Mapping[str, Any], chart: Any, text_events: Sequence[Mapping[str, Any]], prefix_end: int,
    raw_to_kept: Mapping[int, int], p: np.ndarray,
) -> tuple[dict[int, np.ndarray], dict[int, int], dict[int, int]]:
    valid = [e for e in text_events if bool(e["valid_raw"])]
    total = Counter(int(e["target"]) for e in valid)
    prefix = Counter(int(e["target"]) for e in valid if int(e["start"]) < int(prefix_end))
    y = np.asarray(rec["y"], dtype=np.float64)
    features: dict[int, np.ndarray] = {}
    for target in sorted({int(e["target"]) for e in valid if bool(e["kept"])}):
        channel = int(raw_to_kept[target])
        signal = y[: int(prefix_end), channel]
        if signal.size < 3 or not np.isfinite(signal).all():
            continue
        med = float(np.median(signal))
        mad = float(np.median(np.abs(signal - med)))
        diff = np.diff(signal)
        dmed = float(np.median(diff))
        dmad = float(np.median(np.abs(diff - dmed)))
        quality = dmad / max(mad, 1e-8)
        loading_norm = float(np.linalg.norm(p[:, channel]))
        features[target] = np.asarray([loading_norm, med, quality, mad], dtype=np.float64)
    return features, dict(prefix), dict(total)


def _match_target_identity(
    *, features: Mapping[int, np.ndarray], prefix_counts: Mapping[int, int], total_counts: Mapping[int, int],
    record_id: str,
) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for target in sorted(features):
        groups[(_prefix_count_bin(int(prefix_counts.get(target, 0))), _freq_bin(int(total_counts.get(target, 0))))].append(int(target))
    rng = np.random.default_rng(h6_core.derive_seed(MATCH_SEED, str(record_id), 2, 0, "identity", "tie"))
    mapping: dict[int, int] = {}
    assignments: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    before_distances: list[float] = []
    after_distances: list[float] = []
    for (prefix_bin, total_bin), ids in sorted(groups.items()):
        n = len(ids)
        if n < 2:
            group_rows.append({"prefix_count_bin": prefix_bin, "schedule_frequency_bin": total_bin, "n_targets": n, "n_eligible_pairs": 0, "n_matched": 0, "n_unmatched": n})
            continue
        raw = np.vstack([np.asarray(features[k], dtype=np.float64) for k in ids])
        centers = np.empty(raw.shape[1], dtype=np.float64)
        scales = np.empty(raw.shape[1], dtype=np.float64)
        for j in range(raw.shape[1]):
            centers[j], scales[j] = _robust_scale(raw[:, j])
        z = (raw - centers) / scales
        delta = z[:, None, :] - z[None, :, :]
        distances = np.sqrt(np.sum(delta * delta, axis=2))
        within = np.max(np.abs(delta), axis=2) <= MATCH_CALIPER_Z
        eligible = within.copy()
        np.fill_diagonal(eligible, False)
        for i in range(n):
            if np.any(eligible[i]):
                before_distances.append(float(np.min(distances[i, eligible[i]])))
        cost = np.full((n, 2 * n), MATCH_DUMMY_COST, dtype=np.float64)
        cost[:, :n] = MATCH_INVALID_COST
        jitter = rng.uniform(0.0, 1e-10, size=(n, n))
        for i in range(n):
            for j in range(n):
                if eligible[i, j]:
                    cost[i, j] = distances[i, j] + jitter[i, j]
        row_ind, col_ind = linear_sum_assignment(cost)
        n_matched = 0
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            if j >= n or not eligible[i, j]:
                continue
            source, partner = int(ids[i]), int(ids[j])
            mapping[source] = partner
            n_matched += 1
            distance = float(distances[i, j])
            after_distances.append(distance)
            assignments.append({
                "target_raw": source,
                "partner_raw": partner,
                "prefix_count_bin": prefix_bin,
                "schedule_frequency_bin": total_bin,
                "distance_before_nearest_eligible": float(np.min(distances[i, eligible[i]])),
                "distance_after": distance,
                "max_abs_robust_z_delta": float(np.max(np.abs(delta[i, j]))),
                "true_loading_norm": float(features[source][0]),
                "partner_loading_norm": float(features[partner][0]),
            })
        group_rows.append({
            "prefix_count_bin": prefix_bin,
            "schedule_frequency_bin": total_bin,
            "n_targets": n,
            "n_eligible_directed_pairs": int(np.count_nonzero(eligible)),
            "n_matched": n_matched,
            "n_unmatched": n - n_matched,
        })
    assignments.sort(key=lambda row: int(row["target_raw"]))
    return {
        "mapping": mapping,
        "assignments": assignments,
        "groups": group_rows,
        "n_targets": len(features),
        "n_matched": len(mapping),
        "n_unmatched": len(features) - len(mapping),
        "before_distance": {"mean": _mean_or_none(before_distances), "median": _median_or_none(before_distances), "n": len(before_distances)},
        "after_distance": {"mean": _mean_or_none(after_distances), "median": _median_or_none(after_distances), "n": len(after_distances)},
    }


def _matched_directions(
    *, p: np.ndarray, raw_to_kept: Mapping[int, int], mapping: Mapping[int, int],
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for raw_target, partner in mapping.items():
        true_v = np.asarray(p[:, int(raw_to_kept[int(raw_target)])], dtype=np.float64)
        alt_v = np.asarray(p[:, int(raw_to_kept[int(partner)])], dtype=np.float64)
        true_norm = float(np.linalg.norm(true_v))
        alt_norm = float(np.linalg.norm(alt_v))
        if true_norm > 1e-12 and alt_norm > 1e-12:
            out[int(raw_target)] = alt_v * (true_norm / alt_norm)
    return out


def _schedule_active_fraction(
    *, origins: np.ndarray, H_step: int, window: str, log_events: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start_step = 1 if window == "W_24" else 3
    end_step = 4 if window == "W_24" else 6
    active_fraction = np.zeros(origins.size, dtype=np.float64)
    active = np.zeros(origins.size, dtype=bool)
    unknown = np.zeros(origins.size, dtype=bool)
    intervals: list[tuple[int, int]] = []
    for event in log_events:
        start, end = event.get("start"), event.get("end")
        target = event.get("target")
        is_timed_known = bool(event.get("valid")) and target is not None and int(target) >= 0 and end is not None and int(end) > int(start)
        if is_timed_known:
            intervals.append((int(start), int(end)))
    for i, origin in enumerate(np.asarray(origins, dtype=np.int64).tolist()):
        w0 = int(origin) + start_step * int(H_step)
        w1 = int(origin) + end_step * int(H_step)
        unknown_onset = False
        for event in log_events:
            st = int(event["start"])
            end = event.get("end")
            target = event.get("target")
            known = bool(event.get("valid")) and target is not None and int(target) >= 0 and end is not None and int(end) > st
            if not known and w0 <= st < w1:
                unknown_onset = True
        clipped = sorted((max(w0, a), min(w1, b)) for a, b in intervals if max(w0, a) < min(w1, b))
        union_frames = 0
        if clipped:
            lo, hi = clipped[0]
            for a, b in clipped[1:]:
                if a <= hi:
                    hi = max(hi, b)
                else:
                    union_frames += hi - lo
                    lo, hi = a, b
            union_frames += hi - lo
        active[i] = union_frames > 0
        active_fraction[i] = float(union_frames) / float(max(w1 - w0, 1))
        unknown[i] = unknown_onset
    return active_fraction, active, unknown


def _build_masks(
    *, origins: np.ndarray, cids: np.ndarray, H_step: int,
    log_events: Sequence[Mapping[str, Any]], union_events: Sequence[Mapping[str, Any]], model_events: Sequence[Mapping[str, Any]],
    raw_to_kept: Mapping[int, int], prefix_seen_targets: set[int], event_log_available: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n = int(origins.size)
    masks: dict[str, np.ndarray] = {"all": np.ones(n, dtype=bool)}
    onset_kept = np.zeros(n, dtype=bool)
    onset_seen = np.zeros(n, dtype=bool)
    onset_unseen = np.zeros(n, dtype=bool)
    onset_unknown = np.zeros(n, dtype=bool)
    quiet = np.zeros(n, dtype=bool)
    active_full = np.zeros(n, dtype=bool)
    unknown_full = np.zeros(n, dtype=bool)
    # C21b's kept-onset mask is deliberately recomputed from the same C15 text inputs only.
    for i, origin in enumerate(np.asarray(origins, dtype=np.int64).tolist()):
        low, high = int(origin), int(origin) + int(H_step)
        model_bin = [e for e in model_events if low <= int(e["start"]) < high and bool(e["kept"])]
        onset_kept[i] = bool(model_bin)
        union_bin = [e for e in union_events if low <= int(e["start"]) < high]
        if union_bin:
            states: list[str] = []
            for event in union_bin:
                target = event.get("target")
                event_known = target is not None and int(target) in raw_to_kept and (
                    (event.get("source") == "text_only" and bool(event.get("valid_raw")))
                    or (event.get("source") == "opto_events_json" and bool(event.get("valid"))
                        and event.get("end") is not None and int(event["end"]) > int(event["start"]))
                )
                if not event_known:
                    states.append("unknown")
                elif int(target) in prefix_seen_targets:
                    states.append("seen")
                else:
                    states.append("unseen")
            if "unknown" in states or ("seen" in states and "unseen" in states):
                onset_unknown[i] = True
            elif states and states[0] == "seen":
                onset_seen[i] = True
            elif states and states[0] == "unseen":
                onset_unseen[i] = True
        if event_log_available:
            quiet[i] = not any(int(e["start"]) >= int(origin) - 6 * int(H_step) + 1 and int(e["start"]) <= int(origin) + 6 * int(H_step) for e in union_events)
        # Logged active intervals/unknown onsets are separated from kept-target onset masks.
        for event in log_events:
            start = int(event["start"])
            end = event.get("end")
            target = event.get("target")
            known_active = bool(event.get("valid")) and target is not None and int(target) >= 0 and end is not None and int(end) > start
            if known_active and start < int(origin) + 6 * int(H_step) and int(end) > int(origin):
                active_full[i] = True
            if not known_active and int(origin) <= start < int(origin) + 6 * int(H_step):
                unknown_full[i] = True
    masks.update({
        "onset_kept": onset_kept,
        "onset_seen": onset_seen,
        "onset_unseen": onset_unseen,
        "onset_mixed_or_unknown": onset_unknown,
        "quiet": quiet,
        "stim_active": active_full,
        "stim_unknown_or_other": unknown_full,
    })
    early_cycles = sorted({int(c) for c in cids.tolist()})
    split = (len(early_cycles) + 1) // 2
    early_set, late_set = set(early_cycles[:split]), set(early_cycles[split:])
    masks["early"] = np.asarray([int(c) in early_set for c in cids], dtype=bool)
    masks["late"] = np.asarray([int(c) in late_set for c in cids], dtype=bool)
    risk: dict[str, np.ndarray] = {}
    for window in WINDOWS_9D:
        frac, active, unknown = _schedule_active_fraction(origins=origins, H_step=H_step, window=window, log_events=log_events)
        masks[f"active_{window}"] = active
        masks[f"unknown_{window}"] = unknown
        masks[f"quiet_{window}"] = event_log_available & ~active & ~unknown
        risk[window] = frac
    return masks, risk


def _cycle_equal_mse(
    *, target: np.ndarray, prediction: np.ndarray, cids: np.ndarray, cycle_range: Sequence[int],
) -> float | None:
    del cycle_range  # This layer is already restricted to its observed test-cycle IDs.
    if target.shape[0] == 0:
        return None
    err_sq = np.sum((np.asarray(target, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)) ** 2, axis=1)
    block_means = [float(np.mean(err_sq[np.asarray(cids, dtype=np.int64) == cid])) for cid in np.unique(cids)]
    return _safe_float(np.mean(block_means)) if block_means else None


def _subset_metrics(
    *, target: np.ndarray, predictions: Mapping[str, np.ndarray], cids: np.ndarray, cycle_range: Sequence[int],
    mask: np.ndarray,
) -> dict[str, Any]:
    n = int(np.count_nonzero(mask))
    if n == 0:
        return {"n_origins": 0, "mse_cycle_equal": {key: None for key in predictions}}
    sub_cids = np.asarray(cids, dtype=np.int64)[mask]
    return {
        "n_origins": n,
        "n_cycles_with_origins": int(np.unique(sub_cids).size),
        "mse_cycle_equal": {
            key: _cycle_equal_mse(target=np.asarray(target)[mask], prediction=np.asarray(pred)[mask], cids=sub_cids, cycle_range=cycle_range)
            for key, pred in predictions.items()
        },
    }


def _focal_support(
    *, origins: np.ndarray, H_step: int, union_events: Sequence[Mapping[str, Any]], model_events: Sequence[Mapping[str, Any]],
    event_log_available: bool, window_end_step: int, history_blocks: int, strict: bool,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, int]]:
    support = np.zeros(origins.size, dtype=bool)
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for i, origin_raw in enumerate(np.asarray(origins, dtype=np.int64).tolist()):
        origin = int(origin_raw)
        focal = [e for e in model_events if bool(e["valid_raw"]) and bool(e["kept"]) and origin < int(e["start"]) < origin + int(H_step)]
        if not event_log_available:
            reasons["event_log_missing"] += 1
            continue
        if not focal:
            reasons["no_valid_retained_focal_event"] += 1
            continue
        if len(focal) != 1:
            reasons["multiple_valid_retained_focal_events"] += 1
            continue
        event = focal[0]
        text_position = model_events.index(event)
        matching_logs = [
            e for e in union_events
            if e.get("source") == "opto_events_json" and e.get("text_index") == text_position
        ]
        if len(matching_logs) != 1 or not bool(matching_logs[0].get("valid")) or not bool(matching_logs[0].get("text_match")):
            reasons["focal_log_invalid_or_missing_or_conflicting"] += 1
            continue
        history = 6 if strict else int(history_blocks)
        lo = origin - history * int(H_step) + 1
        hi = origin + int(window_end_step) * int(H_step)
        focal_log = matching_logs[0]
        others = [e for e in union_events if lo <= int(e["start"]) <= hi and e is not focal_log]
        if others:
            reasons["other_logged_or_model_onset_in_isolation_window"] += 1
            continue
        support[i] = True
        rows.append({
            "test_origin": origin,
            "event_index": int(event["event_index"]),
            "target_raw": int(event["target"]),
            "kept_channel": int(event["kept_index"]),
        })
    reasons["supported"] = int(np.count_nonzero(support))
    return support, rows, dict(reasons)


def _support_record_metrics(
    *, support_rows: Sequence[Mapping[str, Any]], origins: np.ndarray, H_step: int, standardized_y: np.ndarray,
    x: np.ndarray, chart: Any, prediction_arrays: Mapping[str, np.ndarray], window_steps: Sequence[int],
) -> dict[str, Any]:
    origin_pos = {int(v): i for i, v in enumerate(np.asarray(origins, dtype=np.int64).tolist())}
    p, d = _pca_maps(chart)
    per_event: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    event_ids: dict[int, int] = {}
    for row in support_rows:
        origin = int(row["test_origin"])
        index = origin_pos[origin]
        event_id = int(row["event_index"])
        kept_channel = int(row["kept_channel"])
        target_frames = [origin + int(j) * int(H_step) for j in window_steps]
        true_no = _noself_true_delta(
            standardized_y=standardized_y, p=p, origin=origin, target_frames=target_frames, kept_channel=kept_channel,
        )
        true_raw = np.asarray(x, dtype=np.float64)[target_frames] - np.asarray(x, dtype=np.float64)[origin][None, :]
        for arm, pred_all in prediction_arrays.items():
            forecast_18 = np.asarray(pred_all[index], dtype=np.float64)
            pred_no = _noself_forecast_delta(
                forecast_18d=forecast_18, anchor_x=x, origin=origin, target_steps=window_steps,
                kept_channel=kept_channel, p=p, d=d,
            )
            pred_raw = forecast_18.reshape(6, 3)[np.asarray(window_steps, dtype=np.int64) - 1] - np.asarray(x, dtype=np.float64)[origin][None, :]
            per_event[arm][event_id].append(float(np.mean((pred_no - true_no) ** 2)))
            per_event[f"raw__{arm}"][event_id].append(float(np.mean((pred_raw - true_raw) ** 2)))
        event_ids[event_id] = event_ids.get(event_id, 0) + 1
    event_means: dict[str, dict[str, float]] = {}
    record_means: dict[str, float | None] = {}
    for arm, by_event in per_event.items():
        means = {str(event_id): float(np.mean(values)) for event_id, values in sorted(by_event.items())}
        event_means[arm] = means
        record_means[arm] = _mean_or_none(list(means.values()))
    return {
        "n_origins": len(support_rows),
        "n_unique_focal_events": len(event_ids),
        "origins_per_focal_event": {str(key): value for key, value in sorted(event_ids.items())},
        "event_mean_mse": event_means,
        "record_event_equal_mse": record_means,
        "averaging": "origin losses averaged within focal event first; focal events then averaged within record",
    }


def _load_manifest_rows() -> dict[str, dict[str, str]]:
    path = h6_c15.RANDI_LADDER_ROOT / "manifest.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {str(row["source_recording_id"]): row for row in csv.DictReader(handle)}


def _source_files(record_id: str, row: Mapping[str, str]) -> tuple[Path, Path, Path]:
    raw_path = Path(row["source_path"])
    if not raw_path.is_file():
        raw_path = h6_c15.EXPORTED_RANDI_DIR / f"{record_id}_gcamp.txt"
    return raw_path, raw_path.with_name(f"{record_id}_stim_neurons.txt"), raw_path.with_name(f"{record_id}_stim_volume_i.txt")


def _read_text_events(
    targets: np.ndarray, starts: np.ndarray, raw_channels: int, n_frames: int, raw_to_kept: Mapping[int, int],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    targets = np.atleast_1d(np.asarray(targets, dtype=np.int64)) if np.asarray(targets).size else np.empty(0, dtype=np.int64)
    starts = np.atleast_1d(np.asarray(starts, dtype=np.int64)) if np.asarray(starts).size else np.empty(0, dtype=np.int64)
    if targets.shape != starts.shape:
        raise ValueError("stim_neurons and stim_volume_i length mismatch")
    events: list[dict[str, Any]] = []
    counts: Counter[str] = Counter(raw_text_rows=int(targets.size))
    for index, (target_raw, start_raw) in enumerate(zip(targets.tolist(), starts.tolist())):
        target, start = int(target_raw), int(start_raw)
        target_valid = 0 <= target < int(raw_channels)
        time_valid = 0 <= start < int(n_frames)
        valid_raw = target_valid and time_valid
        kept = bool(valid_raw and target in raw_to_kept)
        if valid_raw:
            counts["valid_raw_text_events"] += 1
        else:
            counts["invalid_target_or_time_text_events"] += 1
            if not target_valid:
                counts["invalid_target_text_events"] += 1
            if not time_valid:
                counts["invalid_time_text_events"] += 1
        if kept:
            counts["kept_text_events"] += 1
        elif valid_raw:
            counts["valid_but_unkept_text_events"] += 1
        if time_valid and not target_valid:
            counts["in_range_unknown_target_text_onsets"] += 1
        if time_valid:
            events.append({
                "source": "stim_text",
                "event_index": index,
                "target": target,
                "start": start,
                "valid_raw": bool(valid_raw),
                "kept": bool(kept),
                "kept_index": int(raw_to_kept[target]) if kept else None,
                "text_index": index,
                "logged": False,
                "valid": bool(valid_raw),
                "end": None,
            })
    return events, dict(counts)


def _overlap_counts(events: Sequence[Mapping[str, Any]], pulse_width: int) -> dict[str, int]:
    starts = sorted(int(e["start"]) for e in events)
    left = 0
    pairs = 0
    overlap_current = 0
    for i, start in enumerate(starts):
        while left < i and start - starts[left] >= int(pulse_width):
            left += 1
        n_prev = i - left
        pairs += n_prev
        if n_prev:
            overlap_current += 1
    duplicate = sum(count for count in Counter(starts).values() if count > 1)
    return {"overlapping_event_pairs_by_c15_pulse_width": pairs, "events_overlapping_prior_pulse": overlap_current, "duplicate_start_rows": duplicate}




def _record_audit(
    *, record_id: str, row: Mapping[str, str], c21_task: Mapping[str, Any], c21b_task: Mapping[str, Any],
    c17_vp_task: Mapping[str, Any], input_hashes: dict[str, str],
) -> dict[str, Any]:
    raw_path, target_path, start_path = _source_files(record_id, row)
    if not raw_path.is_file():
        raise FileNotFoundError(f"missing RawRandi fluorescence source for {record_id}")
    raw = np.loadtxt(raw_path, dtype=np.float64)
    targets = np.atleast_1d(np.loadtxt(target_path, dtype=np.int64)) if target_path.is_file() else np.empty(0, dtype=np.int64)
    starts = np.atleast_1d(np.loadtxt(start_path, dtype=np.int64)) if start_path.is_file() else np.empty(0, dtype=np.int64)
    rate_hz = float(row["rate_hz"])
    rec_vp = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=record_id, rate_hz=rate_hz, opto_mode="valid_pulse")
    rec_no = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=record_id, rate_hz=rate_hz, opto_mode="none")
    kept_mask = np.asarray(rec_no["kept_channel_mask"], dtype=bool)
    if not np.array_equal(kept_mask, np.asarray(rec_vp["kept_channel_mask"], dtype=bool)):
        raise ValueError(f"C15 raw-to-kept mask changed across opto modes for {record_id}")
    raw_to_kept = {int(channel): i for i, channel in enumerate(np.flatnonzero(kept_mask).tolist())}
    h_step, cycle_frames = int(rec_no["H_step"]), int(rec_no["cycle_frames"])
    edges = np.asarray(rec_no["edges"], dtype=np.int64)
    fold_spec = h6_c15.build_fold_spec(2, int(rec_no["n_cycles"]))
    fin_fit = list(fold_spec["final"]["fit_cycles"])
    fin_cal = list(fold_spec["final"]["calibration_cycles"])
    fin_test = list(fold_spec["final"]["test_cycles"])
    prefix_end = int(edges[int(fin_fit[1])])

    # C21b uses saved C17 scalar-pulse coefficients; the autonomous task is rebuilt only
    # through its exact source-prefix helper, once for this record.
    t17_no = h6_c21b._fit_c17_no_task(rec_no, fold_spec, h_step, cycle_frames)
    stream_no = h6_c21b._build_arm_streams(rec=rec_no, t17=t17_no, fin_fit=fin_fit, fin_cal=fin_cal, fin_tst=fin_test, Hs=h_step, cf=cycle_frames)
    stream_vp = h6_c21b._build_arm_streams(rec=rec_vp, t17=c17_vp_task, fin_fit=fin_fit, fin_cal=fin_cal, fin_tst=fin_test, Hs=h_step, cf=cycle_frames)
    if not (np.array_equal(stream_no["fit_o6"], stream_vp["fit_o6"]) and np.array_equal(stream_no["cal_o6"], stream_vp["cal_o6"]) and np.array_equal(stream_no["stream_6h"], stream_vp["stream_6h"]) and np.array_equal(stream_no["tst_o"], stream_vp["tst_o"])):
        raise ValueError(f"C21b frozen replay origins differ across arms for {record_id}")
    if not np.allclose(stream_no["x"], stream_vp["x"], rtol=0.0, atol=1e-12):
        raise ValueError(f"same fluorescence yielded different C17 chart coordinates across opto arms for {record_id}")
    origins = np.asarray(stream_no["tst_o"], dtype=np.int64)
    cids = np.asarray(stream_no["tst_cids"], dtype=np.int64)
    expected_origins, expected_cids, _ = h6_c21b.h6_c11b.enumerate_common_8h_origins_step(edges, fin_test, h_step)
    if not np.array_equal(origins, expected_origins) or not np.array_equal(cids, expected_cids):
        raise ValueError(f"test origin replay differs from exact C21b common 8H support for {record_id}")
    c17_cycle_counts = {str(int(k)): int(v) for k, v in sorted(Counter(cids.tolist()).items())}
    saved_c17_cycle_counts = {str(k): int(v) for k, v in c17_vp_task["test_origin_count_by_cycle"].items()}
    origin_sha = _sha256_array(origins)
    c17_origin_match = (
        int(c17_vp_task["n_test_origins"]) == int(origins.size)
        and str(c17_vp_task["test_origin_sha256"]) == origin_sha
        and saved_c17_cycle_counts == c17_cycle_counts
    )
    if not c17_origin_match:
        raise ValueError(f"replayed 8H origins/count/cids differ from saved C17 task for {record_id}")
    chart = stream_no["st"]["chart"]
    p, _ = _pca_maps(chart)
    x = np.asarray(stream_no["x"], dtype=np.float64)
    y = np.asarray(rec_no["y"], dtype=np.float64)
    raw_to_kept_by_mask = {int(channel): idx for idx, channel in enumerate(np.flatnonzero(kept_mask).tolist())}
    if raw_to_kept != raw_to_kept_by_mask:
        raise ValueError("raw-to-kept map is not the exact C15 kept_channel_mask index map")
    text_events, text_counts = _read_text_events(targets, starts, raw.shape[1], raw.shape[0], raw_to_kept)
    log_path = _event_log_path(record_id)
    log_events, log_available = _load_log_events(log_path, raw.shape[0])
    union_events = _merge_log_and_text_events(log_events, text_events)

    # Verify that the manually visible phi stream is the exact C21 frozen stream.
    true_dirs = {int(target): p[:, int(kept)] for target, kept in raw_to_kept.items()}
    phi_manual = _build_phi_from_directions(n_frames=x.shape[0], H_step=h_step, text_events=text_events, directions=true_dirs)
    _, phi_true = h6_c21.build_target_pca3_streams(
        n_frames=x.shape[0], stim_targets=targets, stim_starts=starts, raw_to_kept=raw_to_kept,
        chart=chart, H_step=h_step, shuffle_seed=None,
    )
    phi_exact = bool(np.array_equal(phi_manual, phi_true))
    if not phi_exact:
        max_phi_diff = float(np.max(np.abs(phi_manual - phi_true)))
        if max_phi_diff > 1e-12:
            raise ValueError(f"C22 reconstructed C21 event feature stream differs ({max_phi_diff}) for {record_id}")

    c21_meta = c21_task["iso_meta"]
    past_meta = c21_task["iso_past_meta"]
    iso_theta = np.asarray(c21_meta["theta"], dtype=np.float64)
    past_theta = np.asarray(past_meta["theta"], dtype=np.float64)
    iso_active = bool(c21_meta["active"])
    past_active = bool(past_meta["active"])
    feature_by_target, prefix_counts, total_counts = _target_features(
        rec=rec_no, chart=chart, text_events=text_events, prefix_end=prefix_end,
        raw_to_kept=raw_to_kept, p=p,
    )
    phi_match_plan = _match_target_identity(features=feature_by_target, prefix_counts=prefix_counts, total_counts=total_counts, record_id=record_id)
    match_directions = _matched_directions(p=p, raw_to_kept=raw_to_kept, mapping=phi_match_plan["mapping"])
    phi_matched = _build_phi_from_directions(n_frames=x.shape[0], H_step=h_step, text_events=text_events, directions=match_directions)

    def adjustment(phi: np.ndarray, theta: np.ndarray, active: bool, eval_origins: np.ndarray, past_only: bool = False) -> np.ndarray:
        if not active:
            return np.zeros((eval_origins.size, 18), dtype=np.float64)
        return h6_c21.predict_isotropic_pulse_kernel(phi_iso=phi, origins=eval_origins, theta=theta, H_step=h_step, past_only=past_only)

    origin_sets = {"fit": stream_no["fit_o6"], "cal": stream_no["cal_o6"], "stream": stream_no["stream_6h"], "test": origins}
    preds: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ("NoDriver", "ScalarPulse", "IsoKnown", "IsoPastOnly", "IsoKnownMaskOnly", "IsoMatchedDirection")}
    for part, eval_origins in origin_sets.items():
        base_no = np.asarray(stream_no[{"fit": "froz_fit", "cal": "pewma_cal", "stream": "pewma_s6", "test": "pewma_tst"}[part]], dtype=np.float64)
        base_vp = np.asarray(stream_vp[{"fit": "froz_fit", "cal": "pewma_cal", "stream": "pewma_s6", "test": "pewma_tst"}[part]], dtype=np.float64)
        adj_known = adjustment(phi_true, iso_theta, iso_active, eval_origins)
        adj_past = adjustment(phi_true, past_theta, past_active, eval_origins, past_only=True)
        adj_mask_only = adjustment(phi_true, iso_theta, iso_active, eval_origins, past_only=True)
        adj_matched = adjustment(phi_matched, iso_theta, iso_active, eval_origins)
        preds["NoDriver"][part] = base_no
        preds["ScalarPulse"][part] = base_vp
        preds["IsoKnown"][part] = base_no + adj_known
        preds["IsoPastOnly"][part] = base_no + adj_past
        preds["IsoKnownMaskOnly"][part] = base_no + adj_mask_only
        preds["IsoMatchedDirection"][part] = base_no + adj_matched

    # Exact C21b target tensors and residual inputs for the independent probability auditor.
    target_parts: dict[str, np.ndarray] = {
        "fit": np.concatenate([x[stream_no["fit_o6"] + j * h_step] for j in range(1, 7)], axis=1),
        "cal": np.concatenate([x[stream_no["cal_o6"] + j * h_step] for j in range(1, 7)], axis=1),
        "stream": np.concatenate([x[stream_no["stream_6h"] + j * h_step] for j in range(1, 7)], axis=1),
        "test": np.concatenate([x[origins + j * h_step] for j in range(1, 7)], axis=1),
    }
    prefix_seen_targets = {
        int(e["target"]) for e in text_events
        if bool(e["valid_raw"]) and bool(e["kept"]) and int(e["start"]) < prefix_end
    }
    masks, stim_risk = _build_masks(
        origins=origins, cids=cids, H_step=h_step,
        log_events=log_events, union_events=union_events, model_events=text_events,
        raw_to_kept=raw_to_kept, prefix_seen_targets=prefix_seen_targets, event_log_available=log_available,
    )
    mask_counts = {key: int(np.count_nonzero(value)) for key, value in masks.items()}

    # Build the locked isolation supports; invalid/unknown JSON starts compete even when they have no end.
    support_w24, rows_w24, reasons_w24 = _focal_support(
        origins=origins, H_step=h_step, union_events=union_events, model_events=text_events,
        event_log_available=log_available, window_end_step=4, history_blocks=3, strict=False,
    )
    support_w24_strict, rows_w24_strict, reasons_w24_strict = _focal_support(
        origins=origins, H_step=h_step, union_events=union_events, model_events=text_events,
        event_log_available=log_available, window_end_step=4, history_blocks=6, strict=True,
    )
    support_w46, rows_w46, reasons_w46 = _focal_support(
        origins=origins, H_step=h_step, union_events=union_events, model_events=text_events,
        event_log_available=log_available, window_end_step=6, history_blocks=3, strict=False,
    )
    support_w46_strict, rows_w46_strict, reasons_w46_strict = _focal_support(
        origins=origins, H_step=h_step, union_events=union_events, model_events=text_events,
        event_log_available=log_available, window_end_step=6, history_blocks=6, strict=True,
    )

    deterministic: dict[str, Any] = {}
    c21b_reference: dict[str, Any] = {}
    for window, (a0, a1) in WINDOWS_9D.items():
        full_target = target_parts["test"][:, a0:a1]
        full_predictions = {arm: values["test"][:, a0:a1] for arm, values in preds.items()}
        groups: dict[str, Any] = {}
        for group in ("all", "onset_kept", "onset_seen", "onset_unseen", "onset_mixed_or_unknown", "quiet", "stim_active", "stim_unknown_or_other", "early", "late", f"active_{window}", f"unknown_{window}", f"quiet_{window}"):
            groups[group] = _subset_metrics(target=full_target, predictions=full_predictions, cids=cids, cycle_range=fin_test, mask=masks[group])
        deterministic[window] = groups
        legacy_key = "W_24" if window == "W_24" else "W_46"
        c21b_win = c21b_task["windows"][legacy_key]
        c21_win_ref: dict[str, Any] = {}
        for arm, old_arm in (("ScalarPulse", "ScalarPulse_OnlineScale"), ("IsoKnown", "IsoKernel_OnlineScale")):
            replay = groups["all"]["mse_cycle_equal"][arm]
            old = c21b_win[old_arm]["cycle_equal"]["mse"]
            c21_win_ref[arm] = {
                "c21b_archived_cycle_equal_mse": float(old),
                "c22_frozen_replay_cycle_equal_mse": replay,
                "delta_replay_minus_archive": None if replay is None else float(replay - float(old)),
                "classification": "exact deterministic replay parity" if replay is not None and abs(float(replay) - float(old)) <= 1e-6 else "replay/reference divergence; source, origin, coordinate, or helper mismatch remains unresolved",
                "c21b_archived_onset_origin_count": int(c21b_win[old_arm].get("onset_kept_target", {}).get("n_origins", 0)),
                "c22_recomputed_c21b_onset_origin_count": int(mask_counts["onset_kept"]),
                "c21b_onset_kept_origin_count_matches": int(c21b_win[old_arm].get("onset_kept_target", {}).get("n_origins", 0)) == int(mask_counts["onset_kept"]),
            }
        c21b_reference[window] = c21_win_ref

    standardized_y = (y - np.asarray(chart.mean)[None, :]) / np.asarray(chart.scale)[None, :]
    support_w24_stats = _support_record_metrics(
        support_rows=rows_w24, origins=origins, H_step=h_step, standardized_y=standardized_y,
        x=x, chart=chart, prediction_arrays={arm: vals["test"] for arm, vals in preds.items()}, window_steps=HORIZONS["W_24"],
    )
    support_w24_strict_stats = _support_record_metrics(
        support_rows=rows_w24_strict, origins=origins, H_step=h_step, standardized_y=standardized_y,
        x=x, chart=chart, prediction_arrays={arm: vals["test"] for arm, vals in preds.items()}, window_steps=HORIZONS["W_24"],
    )
    support_w46_stats = _support_record_metrics(
        support_rows=rows_w46, origins=origins, H_step=h_step, standardized_y=standardized_y,
        x=x, chart=chart, prediction_arrays={arm: vals["test"] for arm, vals in preds.items()}, window_steps=HORIZONS["W_46"],
    )
    support_w46_strict_stats = _support_record_metrics(
        support_rows=rows_w46_strict, origins=origins, H_step=h_step, standardized_y=standardized_y,
        x=x, chart=chart, prediction_arrays={arm: vals["test"] for arm, vals in preds.items()}, window_steps=HORIZONS["W_46"],
    )

    # A matched comparison is common only when the focal target and every input event that
    # can enter the W24 observed-origin/forecast feature tensors has a registered partner.
    matched_rows: list[dict[str, Any]] = []
    matched_reasons: Counter[str] = Counter()
    mapping = phi_match_plan["mapping"]
    matched_targets = set(match_directions)
    for row_w24 in rows_w24:
        origin = int(row_w24["test_origin"])
        focal_target = int(row_w24["target_raw"])
        if focal_target not in matched_targets:
            matched_reasons["focal_target_unmatched_or_zero_loading"] += 1
            continue
        relevant_start, relevant_end = origin - 6 * h_step + 1, origin + 4 * h_step
        relevant = [e for e in union_events if relevant_start <= int(e["start"]) <= relevant_end]
        known_model_events = [
            e for e in relevant
            if (
                (e.get("source") == "opto_events_json" and bool(e.get("text_match")) and bool(e.get("text_valid_raw")))
                or (e.get("source") == "text_only" and bool(e.get("valid_raw")))
            ) and bool(e.get("kept"))
        ]
        if any(int(e["target"]) not in matched_targets for e in known_model_events):
            matched_reasons["unmatched_schedule_direction_in_phi_support"] += 1
            continue
        if any(
            (
                e.get("source") == "opto_events_json"
                and not (
                    bool(e.get("valid")) and bool(e.get("text_match")) and bool(e.get("kept"))
                    and e.get("target") is not None and int(e["target"]) in matched_targets
                    and e.get("end") is not None and int(e["end"]) > int(e["start"])
                )
            )
            or (
                e.get("source") == "text_only"
                and not (bool(e.get("valid_raw")) and bool(e.get("kept")) and int(e["target"]) in matched_targets)
            )
            for e in relevant
        ):
            matched_reasons["unknown_or_other_logged_onset_in_phi_support"] += 1
            continue
        matched_rows.append(dict(row_w24))
    matched_stats = _support_record_metrics(
        support_rows=matched_rows, origins=origins, H_step=h_step, standardized_y=standardized_y,
        x=x, chart=chart,
        prediction_arrays={"IsoKnown": preds["IsoKnown"]["test"], "IsoMatchedDirection": preds["IsoMatchedDirection"]["test"], "ScalarPulse": preds["ScalarPulse"]["test"]},
        window_steps=HORIZONS["W_24"],
    )
    matched_reasons["supported_common_matched_origins"] = len(matched_rows)

    # Probability calibration remains owned by the independent C22 module.
    try:
        import h6_c22_calibration as h6_c22_calibration
    except ModuleNotFoundError as exc:
        if exc.name != "h6_c22_calibration":
            raise
        raise RuntimeError("the independent h6_c22_calibration.py module is required to assemble C22 results") from exc
    prob_windows: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for window, (a0, a1) in WINDOWS_9D.items():
        prob_windows[window] = {}
        for arm in ("NoDriver", "ScalarPulse", "IsoKnown", "IsoPastOnly"):
            prob_windows[window][arm] = tuple(
                target_parts[part][:, a0:a1] - preds[arm][part][:, a0:a1]
                for part in ("fit", "cal", "stream", "test")
            )
    cal_audit = h6_c22_calibration.audit_probabilistic_record(
        origins=origins,
        cids=cids,
        H_step=h_step,
        cycle_frames=cycle_frames,
        cal_cycles=fin_cal,
        stream_origins=np.asarray(stream_no["stream_6h"], dtype=np.int64),
        masks=masks,
        windows=prob_windows,
        record_id=record_id,
        cal_cids=np.asarray(stream_no["cal_cids"], dtype=np.int64),
        stim_risk=stim_risk,
    )

    log_start_counts = Counter(int(e["start"]) for e in log_events)
    event_counts = {
        **text_counts,
        "in_range_json_logged_onsets": len(log_events),
        "json_invalid_or_unknown_target_onsets": sum(1 for e in log_events if not bool(e.get("valid")) or e.get("target") is None or int(e["target"]) not in raw_to_kept),
        "json_valid_timed_active_intervals": sum(1 for e in log_events if bool(e.get("valid")) and e.get("target") is not None and int(e["target"]) >= 0 and e.get("end") is not None and int(e["end"]) > int(e["start"])),
        "json_valid_but_unmatched_to_c15_text": sum(1 for e in union_events if e.get("source") == "opto_events_json" and not bool(e.get("text_match")) and bool(e.get("valid"))),
        "text_only_c15_events_not_matched_to_json": sum(1 for e in union_events if e.get("source") == "text_only"),
        "in_range_unknown_target_or_no_end_onsets": sum(1 for e in log_events if not bool(e.get("valid")) or e.get("end") is None or e.get("target") is None or int(e["target"]) not in raw_to_kept),
        "union_logged_or_text_onset_count": len(union_events),
        "event_log_available": bool(log_available),
        "valid_c15_event_pair_mismatch_count": sum(1 for e in union_events if e.get("source") == "opto_events_json" and bool(e.get("valid")) and not bool(e.get("text_match"))),
        "c21b_kept_starts_count": int(np.count_nonzero([e["kept"] for e in text_events])),
        "c21b_onset_kept_origin_count": int(mask_counts["onset_kept"]),
        "union_start_frame_duplicate_rows": int(sum(v > 1 for v in log_start_counts.values())),
        **_overlap_counts([e for e in text_events if e["valid_raw"]], int(np.sum(h6_c15.RANDI_PULSE_WIDTHS))),
        **{f"json_{key}": value for key, value in _overlap_counts(log_events, int(np.sum(h6_c15.RANDI_PULSE_WIDTHS))).items()},
    }
    ledger = {
        "raw_channels": int(raw.shape[1]),
        "kept_channels": int(np.count_nonzero(kept_mask)),
        "kept_channel_mask_sha256": hashlib.sha256(np.ascontiguousarray(kept_mask.astype(np.uint8)).tobytes()).hexdigest(),
        "raw_to_kept_map_sha256": h6_core.canonical_sha256({str(k): int(v) for k, v in sorted(raw_to_kept.items())}),
        "event_counts_and_support": event_counts,
        "c21b_onset_kept_definition": "exact original C21b onset_mask from C15 text events filtered by target in raw_to_kept and start in [0,T), any start in [u,u+H_step); no JSON changes to this legacy mask",
        "unknown_log_rule": "every in-range opto_events JSON start_frame is a possible competing onset regardless valid/target/end; unknown/invalid entries block no-self isolation and strict quiet, but do not prove light delivery",
        "support_reasons": {
            "W24_main": reasons_w24,
            "W24_strict_6H": reasons_w24_strict,
            "W46_diagnostic": reasons_w46,
            "W46_strict_6H": reasons_w46_strict,
            "matched_common_W24": dict(matched_reasons),
        },
        "W24_main_event_origin_metrics": support_w24_stats,
        "W24_strict_event_origin_metrics": support_w24_strict_stats,
        "W46_diagnostic_event_origin_metrics": support_w46_stats,
        "W46_strict_event_origin_metrics": support_w46_strict_stats,
        "matched_common_W24_metrics": matched_stats,
        "matched_identity": {
            **{key: value for key, value in phi_match_plan.items() if key != "mapping"},
            "mapping": {str(k): int(v) for k, v in sorted(mapping.items())},
            "identity_mismatch_count": int(sum(k == v for k, v in mapping.items())),
            "norm_preservation_max_abs_error": max((abs(float(np.linalg.norm(match_directions[k])) - float(np.linalg.norm(p[:, raw_to_kept[k]]))) for k in match_directions), default=0.0),
            "phase_and_timing": "event timestamps and all C15 pulse widths unchanged; only target direction replaced; unmatched target directions contribute zero",
        },
        "schedule_information": {
            "known_theta_active": iso_active,
            "past_theta_active": past_active,
            "iso_theta_sha256": h6_core.canonical_sha256(iso_theta.tolist()),
            "iso_past_theta_sha256": h6_core.canonical_sha256(past_theta.tolist()),
            "shuffled_meta_active_only": bool(c21_task.get("shuf_meta", {}).get("active", False)),
            "phi_true_matches_C21_builder": phi_exact,
            "known_mask_only_is_extra_fit": False,
            "source_availability": "post-hoc timestamps; no schedule issuance timestamp",
        },
        "test_support": {
            "n_origins": int(origins.size),
            "origin_frames_sha256_little_endian_int64": _sha256_array(origins),
            "test_cycle_ids_sha256_little_endian_int64": _sha256_array(cids),
            "c17_saved_task_n_test_origins": int(c17_vp_task["n_test_origins"]),
            "c17_saved_task_test_origin_sha256": str(c17_vp_task["test_origin_sha256"]),
            "c17_saved_task_test_origin_count_by_cycle": saved_c17_cycle_counts,
            "replay_matches_c17_saved_origin_digest_count_and_cids": bool(c17_origin_match),
            "masks_n_origins": mask_counts,
        },
        "c21b_replay_reference": c21b_reference,
        "probabilistic_audit": cal_audit,
    }
    source_hashes = {
        f"raw_fluorescence:{record_id}": h6_core.sha256_file(raw_path),
        f"stim_neurons:{record_id}": h6_core.sha256_file(target_path) if target_path.is_file() else "MISSING",
        f"stim_volume_i:{record_id}": h6_core.sha256_file(start_path) if start_path.is_file() else "MISSING",
        f"opto_events_json:{record_id}": h6_core.sha256_file(log_path) if log_path.is_file() else "MISSING",
    }
    input_hashes.update(source_hashes)
    legacy_comp = {}
    for arm, old_name in (("ScalarPulse", "ScalarPulse"), ("IsoKnown", "TargetPCA3_IsoKernel")):
        old = c21_task.get("cycle_equal_W46", {}).get(old_name, {}).get("trace_S_E")
        replay = deterministic["W_46"]["all"]["mse_cycle_equal"][arm]
        legacy_comp[arm] = {
            "c21_archived_W46_trace_S_E": float(old) if old is not None else None,
            "c22_replay_W46_cycle_equal_mse": replay,
            "delta": None if old is None or replay is None else float(replay - float(old)),
            "classification": "same deterministic all-test estimand" if old is not None and replay is not None and abs(float(replay) - float(old)) <= 1e-6 else "support/coordinate/stream discrepancy remains unresolved",
        }
    task_out = {
        "record_id": record_id,
        "record_status": "ok",
        "fit_cycles": fin_fit,
        "calibration_cycles": fin_cal,
        "test_cycles": fin_test,
        "prefix_end_frame": prefix_end,
        "cycle_frames": cycle_frames,
        "H_step": h_step,
        "test_origin_count": int(origins.size),
        "test_origin_sha256": _sha256_array(origins),
        "event_ledger": ledger,
        "deterministic_mse": deterministic,
        "legacy_c21_c21b_replay_comparisons": legacy_comp,
        "probabilistic_audit": cal_audit,
    }
    del raw, rec_vp, rec_no, stream_no, stream_vp, x, y, phi_true, phi_manual, phi_matched
    gc.collect()
    return task_out


def _load_clean14_ids() -> list[str]:
    payload = h6_core.strict_json_load(C21_CLEAN14_PATH)
    return sorted({str(task["record_id"]) for task in payload["tasks"].values() if isinstance(task, Mapping) and task.get("record_id") is not None})


def _summary(tasks: Mapping[str, Mapping[str, Any]], record_ids: Sequence[str], clean14_ids: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "n_records": len(record_ids),
        "record_ids": list(record_ids),
        "clean14_ids_embedded_only": sorted(set(record_ids).intersection(clean14_ids)),
        "clean14_replayed": False,
        "n_test_origins_total": sum(int(tasks[rid]["test_origin_count"]) for rid in record_ids),
    }
    windows: dict[str, Any] = {}
    for window in WINDOWS_9D:
        for group in ("all", "onset_kept", "onset_seen", "onset_unseen", "onset_mixed_or_unknown", "quiet", "stim_active", "stim_unknown_or_other", "early", "late"):
            by_arm: dict[str, list[float]] = defaultdict(list)
            n_records, n_origins = 0, 0
            for rid in record_ids:
                task = tasks[rid]
                metrics = task["deterministic_mse"][window][group]
                n_origins += int(metrics["n_origins"])
                arm_vals = metrics["mse_cycle_equal"]
                if any(v is not None for v in arm_vals.values()):
                    n_records += 1
                for arm, value in arm_vals.items():
                    if value is not None:
                        by_arm[arm].append(float(value))
            windows.setdefault(window, {})[group] = {
                "n_records_with_origins": n_records,
                "n_origins_total": n_origins,
                "arm_record_equal_mean_mse": {arm: _mean_or_none(vals) for arm, vals in by_arm.items()},
                "arm_record_equal_median_mse": {arm: _median_or_none(vals) for arm, vals in by_arm.items()},
            }
    result["deterministic_cycle_equal_by_window_group"] = windows
    primary = []
    matched = []
    for rid in record_ids:
        task = tasks[rid]
        metric = task["event_ledger"]["W24_main_event_origin_metrics"]["record_event_equal_mse"]
        if metric.get("IsoKnown") is not None and metric.get("ScalarPulse") is not None:
            primary.append(float(metric["IsoKnown"]) - float(metric["ScalarPulse"]))
        matched_metric = task["event_ledger"]["matched_common_W24_metrics"]["record_event_equal_mse"]
        if matched_metric.get("IsoKnown") is not None and matched_metric.get("IsoMatchedDirection") is not None:
            matched.append(float(matched_metric["IsoKnown"]) - float(matched_metric["IsoMatchedDirection"]))
    matched_records = sum(
        1 for rid in record_ids
        if tasks[rid]["event_ledger"]["matched_common_W24_metrics"]["record_event_equal_mse"].get("IsoKnown") is not None
        and tasks[rid]["event_ledger"]["matched_common_W24_metrics"]["record_event_equal_mse"].get("IsoMatchedDirection") is not None
    )
    primary_records = len(primary)
    result["interpretation_gates"] = {
        "W24_IsoKnown_minus_ScalarPulse_on_true_NoSelf_support": {
            "n_paired_records": primary_records,
            "mean_difference": _mean_or_none(primary),
            "median_difference": _median_or_none(primary),
            "descriptive_support_for_non_target_gain": bool(primary_records >= 5 and _mean_or_none(primary) is not None and _median_or_none(primary) is not None and _mean_or_none(primary) < 0.0 and _median_or_none(primary) < 0.0),
            "status": "supported under frozen descriptive gate" if primary_records >= 5 and _mean_or_none(primary) is not None and _median_or_none(primary) is not None and _mean_or_none(primary) < 0.0 and _median_or_none(primary) < 0.0 else "inconclusive; support below five or frozen sign rule not met; not a negative proof",
        },
        "W24_IsoKnown_minus_IsoMatchedDirection_on_matched_common_support": {
            "n_paired_records": matched_records,
            "mean_difference": _mean_or_none(matched),
            "median_difference": _median_or_none(matched),
            "descriptive_support_for_non_target_gain": bool(matched_records >= 5 and _mean_or_none(matched) is not None and _median_or_none(matched) is not None and _mean_or_none(matched) < 0.0 and _median_or_none(matched) < 0.0),
            "status": "supported under frozen descriptive gate" if matched_records >= 5 and _mean_or_none(matched) is not None and _median_or_none(matched) is not None and _mean_or_none(matched) < 0.0 and _median_or_none(matched) < 0.0 else "inconclusive; support below five or frozen sign rule not met; not a negative proof",
        },
        "joint_non_target_gain_interpretation": {
            "primary_paired_records": primary_records,
            "matched_paired_records": matched_records,
            "descriptive_support_for_non_target_gain": bool(
                primary_records >= 5 and matched_records >= 5
                and _mean_or_none(primary) is not None and _median_or_none(primary) is not None
                and _mean_or_none(primary) < 0.0 and _median_or_none(primary) < 0.0
                and _mean_or_none(matched) is not None and _median_or_none(matched) is not None
                and _mean_or_none(matched) < 0.0 and _median_or_none(matched) < 0.0
            ),
            "status": "supported under frozen descriptive gate" if (
                primary_records >= 5 and matched_records >= 5
                and _mean_or_none(primary) is not None and _median_or_none(primary) is not None
                and _mean_or_none(primary) < 0.0 and _median_or_none(primary) < 0.0
                and _mean_or_none(matched) is not None and _median_or_none(matched) is not None
                and _mean_or_none(matched) < 0.0 and _median_or_none(matched) < 0.0
            ) else "inconclusive; either paired contrast fails the frozen descriptive gate; not a negative proof",
        },
        "overall_claim": "No C23 pass/fail or direct full-network propagation claim is made by this C22 audit.",
    }
    return result


def run_audit() -> dict[str, Any]:
    if not C21_PATH.is_file() or not C21B_PATH.is_file():
        raise FileNotFoundError("required frozen C21 and C21b Top26 archives are missing")
    c21_payload = h6_core.strict_json_load(C21_PATH)
    c21b_payload = h6_core.strict_json_load(C21B_PATH)
    if c21_payload.get("status") != "complete" or c21b_payload.get("status") != "complete":
        raise ValueError("C21/C21b Top26 frozen archives must both be complete")
    if c21_payload.get("cohort") != "randi_top26" or c21b_payload.get("cohort") != "randi_top26":
        raise ValueError("C22 is locked to the existing randi_top26 archives")
    c17_index, c17_vp, c17_path, c17_digest, _ = h6_c18._load_c17_sources("randi_top26_valid_pulse")
    record_ids = h6_c17._sort_ids([str(task["record_id"]) for task in c21_payload["tasks"].values()])
    if set(record_ids) != {str(task["record_id"]) for task in c21b_payload["tasks"].values()}:
        raise ValueError("C21 and C21b Top26 record membership differs")
    if set(record_ids) != {str(task["record_id"]) for task in c17_vp["tasks"].values() if int(task.get("fold", -1)) == 2}:
        raise ValueError("saved C17 valid-pulse Fold-2 membership differs from Top26")
    clean14_ids = _load_clean14_ids()
    manifest_rows = _load_manifest_rows()
    input_hashes: dict[str, str] = {
        "archive:c21_randi_top26.json": h6_core.sha256_file(C21_PATH),
        "archive:c21b_prob_randi_top26.json": h6_core.sha256_file(C21B_PATH),
        "archive:c21_randi_clean14.json_id_membership_only": h6_core.sha256_file(C21_CLEAN14_PATH),
        "archive:c17_index": h6_core.sha256_file(h6_c17.DEFAULT_INDEX),
        "archive:c17_randi_top26_valid_pulse": c17_digest,
        "input:rawrandi_manifest.csv": h6_core.sha256_file(h6_c15.RANDI_LADDER_ROOT / "manifest.csv"),
    }
    tasks: dict[str, Any] = {}
    for index, record_id in enumerate(record_ids, 1):
        key = f"{record_id}_fold_2"
        c21_task = c21_payload["tasks"].get(key)
        c21b_task = c21b_payload["tasks"].get(key)
        c17_task = c17_vp["tasks"].get(key)
        if not all(isinstance(v, Mapping) for v in (c21_task, c21b_task, c17_task)):
            raise ValueError(f"missing frozen archive task for {record_id}")
        if record_id not in manifest_rows:
            raise ValueError(f"RawRandi manifest lacks Top26 record {record_id}")
        print(f"[C22 {index}/{len(record_ids)}] replaying frozen record {record_id}", flush=True)
        tasks[record_id] = _record_audit(
            record_id=record_id, row=manifest_rows[record_id], c21_task=c21_task, c21b_task=c21b_task,
            c17_vp_task=c17_task, input_hashes=input_hashes,
        )
    result = {
        "schema": PROTOCOL_SPEC["schema"],
        "status": "complete",
        "cohort": "randi_top26",
        "protocol_lock": PROTOCOL_LOCK,
        "input_hashes_sha256": dict(sorted(input_hashes.items())),
        "input_hashes_manifest_sha256": h6_core.canonical_sha256(dict(sorted(input_hashes.items()))),
        "membership": {
            "record_ids": record_ids,
            "n_records": len(record_ids),
            "clean14_ids_embedded_only": sorted(set(record_ids).intersection(clean14_ids)),
            "clean14_replayed": False,
        },
        "source_references": {
            "c21_archive_schema": c21_payload.get("schema"),
            "c21b_archive_schema": c21b_payload.get("schema"),
            "c21_protocol_sha256": c21_payload.get("protocol_lock", {}).get("protocol_sha256"),
            "c21b_protocol_sha256": c21b_payload.get("protocol_lock", {}).get("protocol_sha256"),
            "c17_valid_pulse_archive_name": c17_path.name,
            "c17_valid_pulse_archive_sha256": c17_digest,
            "c17_index_protocol_sha256": c17_index.get("protocol_lock", {}).get("protocol_sha256"),
        },
        "summary": _summary(tasks, record_ids, clean14_ids),
        "tasks": tasks,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[C22] wrote {OUTPUT_PATH.name}; protocol_sha256={PROTOCOL_LOCK['protocol_sha256']}", flush=True)
    return result


def main() -> None:
    run_audit()


if __name__ == "__main__":
    main()

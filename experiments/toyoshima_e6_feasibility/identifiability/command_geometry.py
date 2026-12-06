#!/usr/bin/env python3
"""Continuous-time command-feature moments for the frozen E6 schedules.

This producer reads protocol arrays only. It never reads neural Y. Numerical
output requires an explicit --go flag and a precompute hash binding.
"""
from __future__ import annotations

import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
import bisect
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_REL = "experiments/toyoshima_state_recency_design/protocol.json"
CARD_REL = "experiments/toyoshima_e6_feasibility/identifiability/PRESCORE_CARD.zh-CN.md"
SCHEMA_REL = "experiments/toyoshima_e6_feasibility/identifiability/result_schema.json"
PRECOMPUTE_REL = "experiments/toyoshima_e6_feasibility/identifiability/precompute_manifest.json"
EXPECTED_PROTOCOL_SHA256 = "de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf"
FEATURES = ("u", "f1", "f3", "f10", "f30")
TAUS = (1.0, 3.0, 10.0, 30.0)
EPS64 = np.finfo(np.float64).eps


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    u: float


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_json_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def command_value(level_mM: int) -> float:
    if level_mM not in (25, 50):
        raise ValueError(f"unexpected command concentration: {level_mM!r} mM")
    return (float(level_mM) - 50.0) / 25.0


def load_contract(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
    if protocol_sha != EXPECTED_PROTOCOL_SHA256:
        raise ValueError(f"frozen protocol SHA mismatch: {protocol_sha}")
    protocol = json.loads(protocol_bytes)
    e6 = protocol.get("E6")
    if not isinstance(e6, dict) or e6.get("status") != "FUTURE_DESIGN_NOT_COLLECTION_READY":
        raise ValueError("protocol E6 status differs from the reviewed design-only contract")
    return protocol, e6, protocol_sha


def build_command_segments(e6: dict[str, Any], dwell: list[int]) -> list[Segment]:
    pre = e6["measurement_contract"]["common_periodic_preamble"]
    plans = e6["candidate_schedules"]
    cycle = float(pre["cycle_seconds"])
    half = cycle / 2.0
    ncycles = int(pre["warmup_cycles"] + pre["calibration_cycles"] + pre["guard_cycles"])
    preamble_seconds = float(plans["preamble_seconds"])
    suffix_seconds = float(plans["suffix_seconds"])
    declared_preamble = float(pre["warmup_seconds"] + pre["calibration_seconds"] + pre["guard_seconds"])
    if half * 2 != cycle or ncycles * cycle != preamble_seconds or declared_preamble != preamble_seconds:
        raise ValueError("preamble arithmetic differs from the reviewed E6 contract")
    if len(dwell) != int(plans["interval_count"]) or sum(dwell) != suffix_seconds:
        raise ValueError("suffix dwell array length or duration differs from E6")

    segments: list[Segment] = []
    t = 0.0
    for _ in range(ncycles):
        segments.append(Segment(t, t + half, command_value(25)))
        t += half
        segments.append(Segment(t, t + half, command_value(50)))
        t += half
    if t != preamble_seconds:
        raise ValueError("constructed common preamble does not end at E6 suffix start")

    level = int(plans["first_level_mM"])
    for duration in dwell:
        next_t = t + float(duration)
        segments.append(Segment(t, next_t, command_value(level)))
        t = next_t
        level = 75 - level
    if t != preamble_seconds + suffix_seconds:
        raise ValueError("constructed suffix does not end at the E6 session boundary")
    return segments


def level_at(segments: list[Segment], starts: list[float], t: float) -> float:
    if t < 0.0 or t >= segments[-1].end:
        return 0.0
    i = bisect.bisect_right(starts, t) - 1
    return segments[i].u


def difference_segments(segments: list[Segment], shift_s: float = 60.0) -> list[Segment]:
    starts = [seg.start for seg in segments]
    lo, hi = -shift_s, 480.0
    events = {lo, hi}
    for seg in segments:
        for event in (seg.start, seg.end):
            for shifted in (event, event - shift_s):
                if lo < shifted < hi:
                    events.add(shifted)
    boundaries = sorted(events)
    out: list[Segment] = []
    for a, b in zip(boundaries, boundaries[1:]):
        mid = (a + b) / 2.0
        v = level_at(segments, starts, mid + shift_s) - level_at(segments, starts, mid)
        out.append(Segment(a, b, v))
    return out


def advance(states: np.ndarray, u: float, dt: float, taus: tuple[float, ...] = TAUS) -> np.ndarray:
    if dt <= 0.0:
        return states.copy()
    decay = np.array([math.exp(-dt / tau) for tau in taus], dtype=np.float64)
    return u + (states - u) * decay


def interval_moments(u: float, states: np.ndarray, dt: float, taus: tuple[float, ...] = TAUS) -> tuple[np.ndarray, np.ndarray]:
    """Return ∫X and ∫XXᵀ for one constant-command, exponential-state interval."""
    c = states - u
    i_tau = np.array([-tau * math.expm1(-dt / tau) for tau in taus], dtype=np.float64)
    f_int = u * dt + c * i_tau
    m1 = np.empty(5, dtype=np.float64)
    m1[0] = u * dt
    m1[1:] = f_int

    m2 = np.empty((5, 5), dtype=np.float64)
    m2[0, 0] = u * u * dt
    m2[0, 1:] = u * f_int
    m2[1:, 0] = m2[0, 1:]
    for i, tau_i in enumerate(taus):
        for j in range(i, len(taus)):
            tau_j = taus[j]
            harmonic_tau = tau_i * tau_j / (tau_i + tau_j)
            i_ij = -harmonic_tau * math.expm1(-dt / harmonic_tau)
            value = (u * u * dt + u * c[i] * i_tau[i] + u * c[j] * i_tau[j]
                     + c[i] * c[j] * i_ij)
            m2[i + 1, j + 1] = value
            m2[j + 1, i + 1] = value
    return m1, m2


def integrate_features(segments: list[Segment], window: tuple[float, float]) -> tuple[float, np.ndarray, np.ndarray]:
    """Propagate from the first segment's zero state; integrate only the window."""
    left, right = window
    states = np.zeros(len(TAUS), dtype=np.float64)
    total = 0.0
    m1 = np.zeros(5, dtype=np.float64)
    m2 = np.zeros((5, 5), dtype=np.float64)
    for seg in segments:
        if seg.end <= left:
            states = advance(states, seg.u, seg.end - seg.start)
            continue
        if seg.start < right:
            a = max(seg.start, left)
            b = min(seg.end, right)
            at_a = advance(states, seg.u, a - seg.start) if a > seg.start else states
            if b > a:
                p1, p2 = interval_moments(seg.u, at_a, b - a)
                total += b - a
                m1 += p1
                m2 += p2
        states = advance(states, seg.u, seg.end - seg.start)
    if not math.isclose(total, right - left, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"integrated exposure {total} != requested window {right-left}")
    return total, m1, m2


def state_at(segments: list[Segment], target: float) -> np.ndarray:
    states = np.zeros(len(TAUS), dtype=np.float64)
    for seg in segments:
        if seg.end <= target:
            states = advance(states, seg.u, seg.end - seg.start)
            continue
        if seg.start < target:
            states = advance(states, seg.u, target - seg.start)
        break
    return states


def matrix_list(matrix: np.ndarray) -> list[list[float]]:
    return [[float(x) for x in row] for row in matrix]


def vector_list(vector: np.ndarray) -> list[float]:
    return [float(x) for x in vector]


def unit_l2_gram(matrix: np.ndarray) -> tuple[np.ndarray, list[int], np.ndarray]:
    diagonal = np.diag(matrix)
    if np.any(diagonal < 0.0):
        raise ValueError("negative Gram diagonal; do not silently clip")
    norms = np.sqrt(diagonal)
    zero = [int(i) for i, value in enumerate(norms) if value == 0.0]
    denom = np.outer(norms, norms)
    normalized = np.divide(matrix, denom, out=np.zeros_like(matrix), where=denom > 0.0)
    return normalized, zero, norms


def psd_diagnostic(matrix: np.ndarray) -> dict[str, Any]:
    order = matrix.shape[0]
    values = np.linalg.eigvalsh(matrix)
    norm2 = float(np.linalg.norm(matrix, ord=2))
    bound = 100.0 * order * EPS64 * norm2
    minimum = float(values[0])
    if minimum < -bound:
        raise ValueError(f"PSD check failed: min_eigenvalue={minimum}, bound={bound}")
    resolved = values > bound
    if np.any(resolved):
        condition = float(values[-1] / values[resolved][0])
        condition_scope = "full" if int(np.count_nonzero(resolved)) == order else "resolved_support_only"
    else:
        condition = None
        condition_scope = "unresolved"
    return {
        "eigenvalues": vector_list(values),
        "min_eigenvalue": minimum,
        "roundoff_bound": bound,
        "raw_condition_number": condition,
        "raw_condition_scope": condition_scope,
        "status": "within_roundoff_bound",
    }


def normalized_spectrum(matrix: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float]:
    values, vectors = np.linalg.eigh(matrix)
    order = matrix.shape[0]
    lambda_max = max(0.0, float(values[-1]))
    factors = (10.0, 100.0, 1000.0)
    thresholds = [factor * order * EPS64 * lambda_max for factor in factors]
    ranks = [int(np.count_nonzero(values > threshold)) for threshold in thresholds]
    rank = ranks[1]
    supported = values[values > thresholds[1]]
    condition = float(values[-1] / supported[0]) if len(supported) else None
    scope = "full" if rank == order else ("resolved_support_only" if rank else "unresolved")
    return ({
        "eigenvalues": vector_list(values),
        "rank_threshold_factors": [10, 100, 1000],
        "rank_thresholds": [float(x) for x in thresholds],
        "numerical_ranks": ranks,
        "condition_number": condition,
        "condition_scope": scope,
    }, values, vectors, float(thresholds[1]))


def make_case(case_id: str, role: str, schedule_key: str, dwell: list[int], window: tuple[float, float], segments: list[Segment]) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
    duration, m1, raw = integrate_features(segments, window)
    mean = m1 / duration
    centered = raw - np.outer(m1, m1) / duration
    augmented = np.zeros((6, 6), dtype=np.float64)
    augmented[0, 0] = duration
    augmented[0, 1:] = m1
    augmented[1:, 0] = m1
    augmented[1:, 1:] = raw
    raw_norm, raw_zero, _ = unit_l2_gram(raw)
    centered_norm, centered_zero, _ = unit_l2_gram(centered)
    augmented_norm, augmented_zero, _ = unit_l2_gram(augmented)
    checks = {
        "raw_gram": psd_diagnostic(raw),
        "centered_gram": psd_diagnostic(centered),
        "augmented_gram": psd_diagnostic(augmented),
    }
    raw_spectrum, _, _, _ = normalized_spectrum(raw_norm)
    centered_spectrum, centered_values, centered_vectors, centered_threshold = normalized_spectrum(centered_norm)
    augmented_spectrum, _, _, _ = normalized_spectrum(augmented_norm)
    case: dict[str, Any] = {
        "case_id": case_id,
        "role": role,
        "schedule_key": schedule_key,
        "window_global_s": [int(window[0]), int(window[1])],
        "schedule_dwell_seconds": [int(x) for x in dwell],
        "duration_s": float(duration),
        "first_moment": vector_list(m1),
        "mean": vector_list(mean),
        "raw_gram": matrix_list(raw),
        "centered_gram": matrix_list(centered),
        "augmented_gram": matrix_list(augmented),
        "unit_l2_gram": {
            "uncentered": matrix_list(raw_norm),
            "centered": matrix_list(centered_norm),
            "augmented": matrix_list(augmented_norm),
            "uncentered_zero_norm_columns": raw_zero,
            "centered_zero_norm_columns": centered_zero,
            "augmented_zero_norm_columns": augmented_zero,
        },
        "spectral_diagnostics": {
            "R_raw": raw_spectrum,
            "R_centered": centered_spectrum,
            "R_augmented": augmented_spectrum,
        },
        "matrix_checks": checks,
    }
    return case, centered, centered_values, centered_vectors, centered_threshold


def generalized_geometry(centered: np.ndarray, gr: np.ndarray, values: np.ndarray, vectors: np.ndarray, threshold: float) -> dict[str, Any]:
    p = centered.shape[0]
    diagonal = np.diag(centered)
    if np.any(diagonal < 0.0):
        raise ValueError("negative centered-Gram diagonal; do not silently clip")
    scales = np.sqrt(diagonal)
    active = scales > 0.0
    safe = np.where(active, scales, 1.0)
    denom = np.outer(safe, safe)
    rr = np.divide(gr, denom, out=np.zeros_like(gr), where=active[:, None] & active[None, :])
    keep = values > threshold
    rank = int(np.count_nonzero(keep))
    if rank:
        v = vectors[:, keep]
        d = values[keep]
        whitened = (v.T @ rr @ v) / np.sqrt(np.outer(d, d))
        whitened = (whitened + whitened.T) * 0.5
        generalized = np.linalg.eigvalsh(whitened)
        bound = 100.0 * p * EPS64 * max(1.0, float(np.linalg.norm(whitened, ord=2)))
        if float(generalized[0]) < -bound or float(generalized[-1]) > 1.0 + bound:
            raise ValueError("generalized spectrum violates the predeclared [0,1] roundoff bound")
        beta_basis = v / safe[:, None]
    else:
        generalized = np.empty(0, dtype=np.float64)
        bound = 100.0 * p * EPS64
        beta_basis = np.empty((p, 0), dtype=np.float64)
    return {
        "centered_correlation_eigenvalues": vector_list(values),
        "resolved_rank": rank,
        "rank_threshold": float(threshold),
        "resolved_beta_basis": [vector_list(beta_basis[:, i]) for i in range(rank)],
        "generalized_eigenvalues": vector_list(generalized),
        "generalized_roundoff_bound": float(bound),
        "spectrum_scope": "five_dimensional_numerically_resolved" if rank == 5 else "resolved_support_only",
    }


def exact_periodic_delta_log_abs(tau: float) -> float:
    return -450.0 / tau + math.log(-math.expm1(-30.0 / tau))


def periodic_underflow_bounds(taus: tuple[float, ...] = TAUS) -> list[dict[str, Any]]:
    bounds: list[dict[str, Any]] = []
    log_half = math.log(0.5)
    for i, tau_i in enumerate(taus):
        log_ai = exact_periodic_delta_log_abs(tau_i)
        for j in range(i, len(taus)):
            tau_j = taus[j]
            log_aj = exact_periodic_delta_log_abs(tau_j)
            harmonic_tau = tau_i * tau_j / (tau_i + tau_j)
            log_integral = math.log(harmonic_tau) + math.log(-math.expm1(-60.0 / harmonic_tau))
            log_abs = log_half + log_ai + log_aj + log_integral
            if math.exp(log_abs) == 0.0:
                bounds.append({
                    "matrix": "target_periodic_bridge.clock_geometry.G_R",
                    "row": FEATURES[i + 1],
                    "column": FEATURES[j + 1],
                    "log_abs_bound": float(log_abs),
                    "reason": "exact finite-history component is nonzero but its squared-moment entry underflows binary64",
                })
                if i != j:
                    bounds.append({
                        "matrix": "target_periodic_bridge.clock_geometry.G_R",
                        "row": FEATURES[j + 1],
                        "column": FEATURES[i + 1],
                        "log_abs_bound": float(log_abs),
                        "reason": "symmetric exact finite-history component is nonzero but its squared-moment entry underflows binary64",
                    })
    return bounds


def check_periodic_transient(delta420: np.ndarray) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for i, tau in enumerate(TAUS):
        log_abs = exact_periodic_delta_log_abs(tau)
        expected = math.exp(-450.0 / tau) * math.expm1(-30.0 / tau)
        observed = float(delta420[i])
        if expected != 0.0:
            if observed == 0.0:
                raise ValueError(f"representable periodic delta underflowed numerically for tau={tau}")
            relative = abs(observed - expected) / abs(expected)
            if relative > 1e-9:
                raise ValueError(f"periodic delta initial-state check failed for tau={tau}: rel={relative}")
            checks.append({"tau_s": int(tau), "delta420": observed, "exact_log_abs": log_abs,
                           "component_relative_error": relative, "status": "representable_checked"})
        else:
            if observed != 0.0:
                raise ValueError(f"periodic delta is unexpectedly representable for tau={tau}")
            checks.append({"tau_s": int(tau), "delta420": None, "exact_log_abs": log_abs,
                           "component_relative_error": None, "status": "underflow_log_bound"})
    return checks


def compute(protocol_path: Path, card_path: Path, schema_path: Path, precompute_path: Path) -> dict[str, Any]:
    protocol, e6, protocol_sha = load_contract(protocol_path)
    for path in (card_path, schema_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    producer_path = Path(__file__).resolve()
    hashes = {
        "protocol_sha256": protocol_sha,
        "card_sha256": sha256(card_path),
        "producer_sha256": sha256(producer_path),
        "schema_sha256": sha256(schema_path),
    }
    if not precompute_path.is_file():
        raise FileNotFoundError(f"pre-score hash binding is required: {precompute_path}")
    precompute = json.loads(precompute_path.read_text(encoding="utf-8"))
    if precompute.get("status") != "ARMED_NO_SCORES":
        raise ValueError("precompute manifest is not in ARMED_NO_SCORES state")
    for key, value in hashes.items():
        if precompute.get(key) != value:
            raise ValueError(f"precompute hash mismatch for {key}")

    plans = e6["candidate_schedules"]
    start = float(e6["measurement_contract"]["common_periodic_preamble"]["suffix_start_session_second"])
    primary_duration = float(plans["primary_match"]["suffix_interval_seconds"][1])
    suffix_end = start + float(plans["suffix_seconds"])
    primary_end = start + primary_duration
    case_specs = [
        ("source_periodic_bridge", "source", "periodic_bridge", plans["periodic_bridge"]["dwell_seconds"], (start, suffix_end)),
        ("source_training_variable", "source", "training_variable", plans["training_variable"]["dwell_seconds"], (start, suffix_end)),
        ("target_periodic_bridge", "target", "periodic_bridge", plans["periodic_bridge"]["dwell_seconds"], (start, primary_end)),
        ("target_heldout_A", "target", "heldout_A", plans["heldout_A"]["dwell_seconds"], (start, primary_end)),
        ("target_heldout_B", "target", "heldout_B", plans["heldout_B"]["dwell_seconds"], (start, primary_end)),
    ]
    schedule_payload = {
        "preamble": {"cycle_seconds": e6["measurement_contract"]["common_periodic_preamble"]["cycle_seconds"],
                     "levels_mM": [25, 50], "first_level_mM": 25, "start_s": 0, "end_s": start},
        "cases": [{"case_id": cid, "role": role, "schedule_key": key,
                   "dwell_seconds": [int(x) for x in dwell], "window_global_s": list(window)}
                  for cid, role, key, dwell, window in case_specs],
    }
    schedule_sha = stable_json_hash(schedule_payload)
    if precompute.get("schedule_arrays_sha256") != schedule_sha:
        raise ValueError("precompute schedule-array hash mismatch")
    if precompute.get("schedule_payload") != schedule_payload:
        raise ValueError("precompute schedule payload differs from actual E6 protocol arrays")
    cases: list[dict[str, Any]] = []
    target_centered: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    built: dict[str, tuple[list[Segment], list[int]]] = {}
    for case_id, role, schedule_key, dwell, window in case_specs:
        dwell = [int(x) for x in dwell]
        segments = build_command_segments(e6, dwell)
        case, centered, values, vectors, threshold = make_case(case_id, role, schedule_key, dwell, window, segments)
        cases.append(case)
        built[case_id] = (segments, dwell)
        if role == "target":
            target_centered[case_id] = (centered, values, vectors, threshold)

    periodic_segments = built["target_periodic_bridge"][0]
    v_segments = difference_segments(periodic_segments)
    delta420_periodic = state_at(v_segments, start)
    transient_check = check_periodic_transient(delta420_periodic)
    underflow_bounds = periodic_underflow_bounds()

    for case in cases:
        if case["role"] != "target":
            continue
        segments = built[case["case_id"]][0]
        delta_segments = difference_segments(segments)
        _, _, difference_m2 = integrate_features(delta_segments, (start, start + 60.0))
        gr = 0.5 * difference_m2
        centered, values, vectors, threshold = target_centered[case["case_id"]]
        gr_info = psd_diagnostic(gr)
        remainder_info = psd_diagnostic(centered - gr)
        geometry = generalized_geometry(centered, gr, values, vectors, threshold)
        geometry.update({
            "G_R": matrix_list(gr),
            "G_C_minus_G_R": matrix_list(centered - gr),
            "G_R_frobenius_norm": float(np.linalg.norm(gr, ord="fro")),
            "G_R_psd": gr_info,
            "G_C_minus_G_R_psd": remainder_info,
        })
        case["clock_geometry"] = geometry
    return {
        "schema": "toyoshima_e6_command_geometry_v1",
        "status": "COMMAND_ONLY_NO_Y",
        "provenance": {
            "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
            "protocol_sha256": hashes["protocol_sha256"],
            "card_path": card_path.relative_to(ROOT).as_posix(),
            "card_sha256": hashes["card_sha256"],
            "producer_path": producer_path.relative_to(ROOT).as_posix(),
            "producer_sha256": hashes["producer_sha256"],
            "schema_path": schema_path.relative_to(ROOT).as_posix(),
            "schema_sha256": hashes["schema_sha256"],
            "precompute_manifest_sha256": sha256(precompute_path),
            "schedule_arrays_sha256": schedule_sha,
            "inputs_used": "E6 protocol JSON command arrays only; no neural Y, images, fitted coefficients, or sampling clock",
        },
        "contract": {
            "feature_order": list(FEATURES),
            "u_mapping": "u=(mM-50)/25; 25mM=-1; 50mM=0",
            "filter_taus_s": [1, 3, 10, 30],
            "filter_init": "all filters zero at session t=0; continuous through full preamble and suffix",
            "time_unit": "s",
            "matrix_unit": "s times feature_i times feature_j",
            "matrix_compare": "Frobenius norm: atol=1e-10 s + rtol=1e-10*max(operand norms); dimensionless matrices use atol=1e-10 + rtol=1e-10*max(operand norms)",
            "gr_compare_relative": "relative Frobenius error <=1e-9 against independent G_R norm; no absolute pass for tiny nonzero periodic tail",
            "generalized_spectrum_atol": 1e-8,
            "rank_rule": "R_C centered-correlation eigenvalue >100*p*eps64*lambda_max(R_C); no ridge; rank<5 means resolved-support-only bounds",
            "psd_roundoff_rule": "100*p*eps64*||M||_2, using each matrix's own norm",
            "generalized_range_roundoff_rule": "100*p*eps64*max(1,||whitened generalized matrix||_2)",
        },
        "cases": cases,
        "periodic_transient_check": transient_check,
        "underflow_log_bounds": underflow_bounds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="E6 command-only analytic event moments; no neural Y.")
    parser.add_argument("--protocol", type=Path, default=ROOT / PROTOCOL_REL)
    parser.add_argument("--card", type=Path, default=ROOT / CARD_REL)
    parser.add_argument("--schema", type=Path, default=ROOT / SCHEMA_REL)
    parser.add_argument("--precompute", type=Path, default=ROOT / PRECOMPUTE_REL)
    parser.add_argument("--output", type=Path, required=True, help="new JSON result path; existing files are never overwritten")
    parser.add_argument("--go", action="store_true", help="required after parent GO; computes command-only moments, never neural outcomes")
    args = parser.parse_args()
    if not args.go:
        parser.error("numerical output is gated; wait for parent GO, then pass --go")
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists():
        parser.error(f"refusing to overwrite existing output: {output}")
    if not output.parent.is_dir():
        parser.error(f"output parent must already exist: {output.parent}")
    try:
        result = compute(args.protocol.resolve(), args.card.resolve(), args.schema.resolve(), args.precompute.resolve())
        output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"command geometry aborted: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

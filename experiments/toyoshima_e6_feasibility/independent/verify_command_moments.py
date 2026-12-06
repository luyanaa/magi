#!/usr/bin/env python3
"""Independent E6 command-only moment audit; never reads or creates neural Y.

Numerical output requires --go, --output, and a matching PRE_SCORE_BINDING.json.
The contract is experiments/toyoshima_e6_feasibility/identifiability/PRESCORE_CARD.zh-CN.md.
Run only as .venv/bin/python with the project's fixed BLAS/OpenMP thread limits.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Sequence

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

TAUS = (1.0, 3.0, 10.0, 30.0)
FEATURES = ("u", "f1", "f3", "f10", "f30")
P = len(FEATURES)
QORDER = 128
REL_MATRIX_TOL = 1e-10
ABS_MATRIX_TOL = 1e-10
REL_GR_TOL = 1e-9
LAMBDA_ABS_TOL = 1e-8

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
DEFAULT_PROTOCOL = REPO / "experiments/toyoshima_state_recency_design/protocol.json"
DEFAULT_CARD = REPO / "experiments/toyoshima_e6_feasibility/identifiability/PRESCORE_CARD.zh-CN.md"
DEFAULT_BINDING = SCRIPT.with_name("PRE_SCORE_BINDING.json")
DEFAULT_SCHEMA = REPO / "experiments/toyoshima_e6_feasibility/identifiability/result_schema.json"
DEFAULT_PRODUCER = REPO / "experiments/toyoshima_e6_feasibility/identifiability/command_geometry.py"
DEFAULT_PRECOMPUTE = REPO / "experiments/toyoshima_e6_feasibility/identifiability/precompute_manifest.json"

# A command interval is (start, stop, constant_u), half-open in time.
Segment = tuple[float, float, float]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_contract(protocol_path: Path) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    e6 = protocol["E6"]
    plans = e6["candidate_schedules"]
    preamble = e6["measurement_contract"]["common_periodic_preamble"]
    start = float(preamble["suffix_start_session_second"])
    suffix = float(plans["suffix_seconds"])
    primary = plans["primary_match"]["suffix_interval_seconds"]
    if e6.get("status") != "FUTURE_DESIGN_NOT_COLLECTION_READY":
        raise ValueError("unexpected E6 status; refusing changed protocol")
    if start != 420 or suffix != 540 or primary != [0, 120]:
        raise ValueError("unexpected E6 timing or primary-window contract")
    if int(plans.get("first_level_mM", 0)) != 25:
        raise ValueError("unexpected suffix first concentration")
    primary_match = plans["primary_match"]
    if (
        primary_match.get("all_groups_same_elapsed_time_preamble_and_first_level") is not True
        or primary_match.get("each_level_exposure_seconds") != 60
    ):
        raise ValueError("unexpected primary matching contract")
    if int(preamble["cycle_seconds"]) != 60:
        raise ValueError("unexpected common-preamble cycle")
    if plans.get("preamble_seconds") != start or plans.get("session_total_seconds") != start + suffix:
        raise ValueError("unexpected session boundary metadata")
    if (
        preamble.get("warmup_cycles") != 4
        or preamble.get("calibration_cycles") != 2
        or preamble.get("guard_cycles") != 1
        or preamble.get("calibration_session_interval_seconds") != [240, 360]
        or preamble.get("guard_session_interval_seconds") != [360, 420]
    ):
        raise ValueError("unexpected common-preamble phase metadata")
    arrays = {
        "periodic_bridge": plans["periodic_bridge"]["dwell_seconds"],
        "training_variable": plans["training_variable"]["dwell_seconds"],
        "heldout_A": plans["heldout_A"]["dwell_seconds"],
        "heldout_B": plans["heldout_B"]["dwell_seconds"],
    }
    expected_first = {
        "periodic_bridge": [30, 30, 30, 30],
        "training_variable": [20, 20, 20, 20],
        "heldout_A": [20, 20, 40, 40],
        "heldout_B": [40, 40, 20, 20],
    }
    for key, dwell in arrays.items():
        if len(dwell) != 18 or sum(dwell) != suffix or list(dwell[:4]) != expected_first[key]:
            raise ValueError(f"schedule contract mismatch: {key}")
        if any(int(x) not in (20, 30, 40) for x in dwell):
            raise ValueError(f"unsupported dwell in {key}")
        low = sum(int(x) for i, x in enumerate(dwell) if i % 2 == 0)
        high = sum(int(x) for i, x in enumerate(dwell) if i % 2 == 1)
        if low != suffix // 2 or high != suffix // 2:
            raise ValueError(f"unequal concentration exposure in {key}")
    specs = [
        ("source_periodic_bridge", "source", "periodic_bridge", arrays["periodic_bridge"], (start, start + suffix)),
        ("source_training_variable", "source", "training_variable", arrays["training_variable"], (start, start + suffix)),
        ("target_periodic_bridge", "target", "periodic_bridge", arrays["periodic_bridge"], (start, start + primary[1])),
        ("target_heldout_A", "target", "heldout_A", arrays["heldout_A"], (start, start + primary[1])),
        ("target_heldout_B", "target", "heldout_B", arrays["heldout_B"], (start, start + primary[1])),
    ]
    return {"protocol": protocol, "E6": e6, "case_specs": specs}


def append_segment(out: list[Segment], start: float, stop: float, u: float) -> None:
    if stop <= start:
        raise ValueError("non-positive command interval")
    if out and out[-1][1] == start and out[-1][2] == u:
        old = out[-1]
        out[-1] = (old[0], stop, u)
    else:
        out.append((start, stop, u))


def command_segments(dwell: Sequence[int]) -> list[Segment]:
    """Build the exact 420-s prefix and one alternating 540-s suffix."""
    out: list[Segment] = []
    t = 0.0
    for _ in range(7):
        append_segment(out, t, t + 30.0, -1.0)
        append_segment(out, t + 30.0, t + 60.0, 0.0)
        t += 60.0
    if t != 420.0:
        raise AssertionError("preamble construction failed")
    for i, seconds in enumerate(dwell):
        u = -1.0 if i % 2 == 0 else 0.0
        append_segment(out, t, t + float(seconds), u)
        t += float(seconds)
    if t != 960.0:
        raise AssertionError("session duration construction failed")
    return out


def event_times(segments: Sequence[Segment]) -> list[float]:
    return [segments[0][0], *(seg[0] for seg in segments[1:]), segments[-1][1]]


def value_at(t: float, segments: Sequence[Segment], starts: Sequence[float]) -> float:
    if t < 0.0:
        return 0.0
    i = bisect.bisect_right(starts, t) - 1
    if i < 0:
        return 0.0
    return segments[min(i, len(segments) - 1)][2]


def convolution(t: float, segments: Sequence[Segment], tau: float, integration_start: float) -> float:
    """Direct event convolution; use 0 for u and -60 for shifted difference input v."""
    terms: list[float] = []
    for a, b, level in segments:
        if a >= t:
            break
        lo = max(a, integration_start)
        hi = min(b, t)
        if level == 0.0 or hi <= lo:
            continue
        span = hi - lo
        terms.append(level * math.exp(-(t - hi) / tau) * (-math.expm1(-span / tau)))
    return math.fsum(terms)


def features_at(t: float, segments: Sequence[Segment], starts: Sequence[float]) -> np.ndarray:
    return np.asarray(
        [value_at(t, segments, starts)]
        + [convolution(t, segments, tau, 0.0) for tau in TAUS],
        dtype=np.float64,
    )


def difference_segments(segments: Sequence[Segment]) -> list[Segment]:
    """Build v(r)=u(r+60)-u(r) on [-60,480], including E and E-60."""
    points = {-60.0, 480.0}
    for e in event_times(segments):
        if -60.0 < e < 480.0:
            points.add(e)
        shifted = e - 60.0
        if -60.0 < shifted < 480.0:
            points.add(shifted)
    ordered = sorted(points)
    starts = [seg[0] for seg in segments]
    out: list[Segment] = []
    for left, right in zip(ordered, ordered[1:]):
        mid = (left + right) / 2.0
        v = value_at(mid + 60.0, segments, starts) - value_at(mid, segments, starts)
        append_segment(out, left, right, v)
    return out


def difference_features_at(t: float, vsegments: Sequence[Segment]) -> np.ndarray:
    vstarts = [seg[0] for seg in vsegments]
    return np.asarray(
        [value_at(t, vsegments, vstarts)]
        + [convolution(t, vsegments, tau, -60.0) for tau in TAUS],
        dtype=np.float64,
    )


def breakpoints(segments: Sequence[Segment], lo: float, hi: float) -> list[float]:
    points = {float(lo), float(hi)}
    for t in event_times(segments):
        if lo < t < hi:
            points.add(float(t))
    return sorted(points)


def quadrature_nodes(intervals: Sequence[float], nodes: np.ndarray, weights: np.ndarray, refine: bool):
    for lo, hi in zip(intervals, intervals[1:]):
        cuts = (lo, (lo + hi) / 2.0, hi) if refine else (lo, hi)
        for a, b in zip(cuts, cuts[1:]):
            half = (b - a) / 2.0
            center = (a + b) / 2.0
            for node, weight in zip(nodes, weights):
                yield center + half * float(node), half * float(weight)


def moments_for_window(
    segments: Sequence[Segment], lo: float, hi: float, nodes: np.ndarray, weights: np.ndarray, refine: bool
) -> dict:
    points = breakpoints(segments, lo, hi)
    samples = list(quadrature_nodes(points, nodes, weights, refine))
    ts = np.fromiter((x[0] for x in samples), dtype=np.float64)
    ws = np.fromiter((x[1] for x in samples), dtype=np.float64)
    starts = [seg[0] for seg in segments]
    values = np.vstack([features_at(float(t), segments, starts) for t in ts])
    m1 = ws @ values
    raw = (values.T * ws) @ values
    duration = hi - lo
    centered = raw - np.outer(m1, m1) / duration
    augmented = np.zeros((P + 1, P + 1), dtype=np.float64)
    augmented[0, 0] = duration
    augmented[0, 1:] = m1
    augmented[1:, 0] = m1
    augmented[1:, 1:] = raw
    return {"M1": m1, "G_raw": raw, "G_C": centered, "G_aug": augmented}


def gram_difference(
    vsegments: Sequence[Segment], nodes: np.ndarray, weights: np.ndarray, refine: bool
) -> np.ndarray:
    points = breakpoints(vsegments, 420.0, 480.0)
    samples = list(quadrature_nodes(points, nodes, weights, refine))
    ts = np.fromiter((x[0] for x in samples), dtype=np.float64)
    ws = np.fromiter((x[1] for x in samples), dtype=np.float64)
    values = np.vstack([difference_features_at(float(t), vsegments) for t in ts])
    return 0.5 * ((values.T * ws) @ values)
def decimal_value_at(t: Decimal, segments: Sequence[tuple[Decimal, Decimal, Decimal]]) -> Decimal:
    if t < 0:
        return Decimal(0)
    for start, stop, level in segments:
        if start <= t < stop:
            return level
    return segments[-1][2] if segments and t >= segments[-1][1] else Decimal(0)


def decimal_convolution(
    t: Decimal, segments: Sequence[tuple[Decimal, Decimal, Decimal]], tau: Decimal
) -> Decimal:
    """Direct finite-history event convolution evaluated in the active Decimal context."""
    terms = []
    zero = Decimal(0)
    for start, stop, level in segments:
        if start >= t:
            break
        lo = max(start, zero)
        hi = min(stop, t)
        if level == zero or hi <= lo:
            continue
        span = hi - lo
        terms.append(level * (-(t - hi) / tau).exp() * (Decimal(1) - (-span / tau).exp()))
    return sum(terms, zero)


def decimal_features_at(
    t: Decimal, segments: Sequence[tuple[Decimal, Decimal, Decimal]]
) -> tuple[Decimal, ...]:
    return (
        decimal_value_at(t, segments),
        *(decimal_convolution(t, segments, Decimal(int(tau))) for tau in TAUS),
    )


def phase_fold_gram(
    segments: Sequence[Segment], nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Two-half projection residual from 80-digit direct event convolution of X(t), X(t+60)."""
    points = breakpoints(difference_segments(segments), 420.0, 480.0)
    samples = list(quadrature_nodes(points, nodes, weights, refine=False))
    decimal_segments = tuple(
        (Decimal(int(start)), Decimal(int(stop)), Decimal(int(level)))
        for start, stop, level in segments
    )
    result = np.zeros((P, P), dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec = 80
        for t, weight in samples:
            left = decimal_features_at(Decimal.from_float(float(t)), decimal_segments)
            right = decimal_features_at(Decimal.from_float(float(t)) + Decimal(60), decimal_segments)
            mean = tuple((left_value + right_value) / Decimal(2) for left_value, right_value in zip(left, right))
            r0 = np.asarray([float(value - center) for value, center in zip(left, mean)], dtype=np.float64)
            r1 = np.asarray([float(value - center) for value, center in zip(right, mean)], dtype=np.float64)
            result += float(weight) * (np.outer(r0, r0) + np.outer(r1, r1))
    return result


def normalized_gram(matrix: np.ndarray) -> tuple[np.ndarray, list[int], list[int], list[float]]:
    diagonal = np.diag(matrix)
    if np.any(diagonal < 0.0):
        raise ArithmeticError("negative diagonal in a PSD Gram")
    active = [int(i) for i, value in enumerate(diagonal) if value > 0.0]
    zero = [int(i) for i, value in enumerate(diagonal) if value == 0.0]
    norms = np.zeros(len(diagonal), dtype=np.float64)
    norms[active] = np.sqrt(diagonal[active])
    result = np.zeros_like(matrix, dtype=np.float64)
    if active:
        scale = norms[active]
        result[np.ix_(active, active)] = matrix[np.ix_(active, active)] / np.outer(scale, scale)
    return result, active, zero, norms.tolist()


def psd_record(matrix: np.ndarray) -> dict:
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    norm2 = float(np.linalg.norm(symmetric, ord=2)) if matrix.size else 0.0
    bound = 100.0 * matrix.shape[0] * np.finfo(np.float64).eps * norm2
    asymmetry = float(np.linalg.norm(matrix - matrix.T, ord="fro"))
    minimum = float(eigenvalues[0]) if len(eigenvalues) else 0.0
    if minimum < -bound or asymmetry > bound:
        raise ArithmeticError(
            f"PSD/symmetry check failed: min_eigenvalue={minimum}, bound={bound}, asymmetry={asymmetry}"
        )
    resolved = eigenvalues > bound
    rank = int(np.count_nonzero(resolved))
    condition = float(eigenvalues[-1] / eigenvalues[resolved][0]) if rank else None
    scope = "full" if rank == matrix.shape[0] else ("resolved_support_only" if rank else "unresolved")
    return {
        "eigenvalues": eigenvalues.tolist(),
        "min_eigenvalue": minimum,
        "roundoff_bound": bound,
        "raw_condition_number": condition,
        "raw_condition_scope": scope,
        "status": "within_roundoff_bound",
    }


def normalized_spectrum(matrix: np.ndarray) -> dict:
    eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    order = matrix.shape[0]
    maximum = max(0.0, float(eigenvalues[-1]))
    factors = (10, 100, 1000)
    thresholds = [factor * order * np.finfo(np.float64).eps * maximum for factor in factors]
    ranks = [int(np.count_nonzero(eigenvalues > threshold)) for threshold in thresholds]
    rank = ranks[1]
    supported = eigenvalues[eigenvalues > thresholds[1]]
    condition = float(eigenvalues[-1] / supported[0]) if len(supported) else None
    scope = "full" if rank == order else ("resolved_support_only" if rank else "unresolved")
    return {
        "eigenvalues": eigenvalues.tolist(),
        "rank_threshold_factors": list(factors),
        "rank_thresholds": thresholds,
        "numerical_ranks": ranks,
        "condition_number": condition,
        "condition_scope": scope,
    }

    # normalized_spectrum is reported for all feature bases, never used to prune columns.


def generalized_spectrum(gc: np.ndarray, gr: np.ndarray) -> dict:
    rc, active, _, norms = normalized_gram(gc)
    rr = np.zeros_like(rc)
    if active:
        scale = np.asarray(norms, dtype=np.float64)[active]
        rr[np.ix_(active, active)] = gr[np.ix_(active, active)] / np.outer(scale, scale)
    eigenvalues, vectors = np.linalg.eigh(0.5 * (rc + rc.T))
    threshold = 100.0 * P * np.finfo(np.float64).eps * max(float(eigenvalues[-1]), 0.0)
    keep = eigenvalues > threshold
    rank = int(np.count_nonzero(keep))
    if rank:
        basis = vectors[:, keep]
        scales = np.asarray(norms, dtype=np.float64)
        safe = np.where(scales > 0.0, scales, 1.0)
        whitened_basis = basis / np.sqrt(eigenvalues[keep])[None, :]
        whitened = whitened_basis.T @ rr @ whitened_basis
        lambdas = np.linalg.eigvalsh(0.5 * (whitened + whitened.T))
        beta = basis / safe[:, None]
        beta[scales == 0.0, :] = 0.0
    else:
        beta = np.empty((P, 0), dtype=np.float64)
        lambdas = np.empty(0, dtype=np.float64)
        whitened = np.empty((0, 0), dtype=np.float64)
    bound = 100.0 * P * np.finfo(np.float64).eps * max(
        1.0, float(np.linalg.norm(whitened, ord=2)) if rank else 0.0
    )
    if rank and (lambdas[0] < -bound or lambdas[-1] > 1.0 + bound):
        raise ArithmeticError("generalized spectrum exceeds its predeclared [0,1] bound")
    return {
        "centered_correlation_eigenvalues": eigenvalues.tolist(),
        "resolved_rank": rank,
        "rank_threshold": threshold,
        "resolved_beta_basis": [beta[:, i].tolist() for i in range(rank)],
        "generalized_eigenvalues": lambdas.tolist(),
        "generalized_roundoff_bound": bound,
        "spectrum_scope": "five_dimensional_numerically_resolved" if rank == P else "resolved_support_only",
    }


def json_matrix(matrix: np.ndarray) -> list:
    return np.asarray(matrix, dtype=np.float64).tolist()


def frobenius_norm(matrix: np.ndarray) -> float:
    value = np.asarray(matrix, dtype=np.float64)
    return float(np.linalg.norm(value) if value.ndim == 1 else np.linalg.norm(value, ord="fro"))


def schedule_payload(e6: dict, case_specs: Sequence[tuple]) -> dict:
    start = float(e6["measurement_contract"]["common_periodic_preamble"]["suffix_start_session_second"])
    return {
        "preamble": {
            "cycle_seconds": e6["measurement_contract"]["common_periodic_preamble"]["cycle_seconds"],
            "levels_mM": [25, 50], "first_level_mM": 25, "start_s": 0, "end_s": start,
        },
        "cases": [
            {"case_id": case_id, "role": role, "schedule_key": key,
             "dwell_seconds": [int(x) for x in dwell], "window_global_s": list(window)}
            for case_id, role, key, dwell, window in case_specs
        ],
    }


def stable_json_sha(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def matrix_comparison(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {
            "status": "shape_mismatch",
            "independent_shape": list(a.shape),
            "producer_shape": list(b.shape),
            "passed": False,
        }
    difference = frobenius_norm(a - b)
    tolerance = ABS_MATRIX_TOL + REL_MATRIX_TOL * max(frobenius_norm(a), frobenius_norm(b))
    return {"frobenius_difference": difference, "tolerance": tolerance, "passed": difference <= tolerance}


def scalar_comparison(a: float | None, b: float | None) -> dict:
    if a is None or b is None:
        return {"status": "undefined_null" if a is None and b is None else "null_mismatch", "passed": None if a is None and b is None else False}
    difference = abs(float(a) - float(b))
    tolerance = ABS_MATRIX_TOL + REL_MATRIX_TOL * max(abs(float(a)), abs(float(b)))
    return {"absolute_difference": difference, "tolerance": tolerance, "passed": difference <= tolerance}

def relative_array_comparison(a: np.ndarray, b: np.ndarray, tolerance: float = 1e-12) -> dict:
    if a.shape != b.shape:
        return {
            "status": "shape_mismatch", "independent_shape": list(a.shape),
            "producer_shape": list(b.shape), "passed": False,
        }
    checks = [relative_scalar_check(float(x), float(y), tolerance) for x, y in zip(a.flat, b.flat)]
    summary = audit_summary([item["passed"] for item in checks])
    return {
        **summary,
        "max_relative_difference": max((item.get("relative_difference", 0.0) for item in checks), default=0.0),
        "passed": outcome_from_status(summary["status"]),
    }

def affine_gauge_checks(
    segments: Sequence[Segment], lo: float, hi: float, base: dict,
    nodes: np.ndarray, weights: np.ndarray, gr: np.ndarray | None = None,
) -> dict:
    """Directly integrate one fixed invertible affine feature gauge and check congruence."""
    transform = np.eye(P, dtype=np.float64)
    transform[0, 1] = 0.25
    transform[1, 3] = -0.125
    transform[2, 4] = 0.5
    transform[4, 0] = 0.125
    shift = np.asarray([0.25, -0.5, 0.125, 0.25, -0.125], dtype=np.float64)
    if np.linalg.det(transform) == 0.0:
        raise ArithmeticError("affine gauge matrix is singular")
    points = breakpoints(segments, lo, hi)
    starts = [seg[0] for seg in segments]
    samples = list(quadrature_nodes(points, nodes, weights, refine=False))
    direct_m1 = np.zeros(P, dtype=np.float64)
    direct_raw = np.zeros((P, P), dtype=np.float64)
    for t, weight in samples:
        gauged = transform @ features_at(t, segments, starts) + shift
        direct_m1 += weight * gauged
        direct_raw += weight * np.outer(gauged, gauged)
    duration = hi - lo
    transformed_m1 = transform @ base["M1"] + duration * shift
    transformed_raw = (
        transform @ base["G_raw"] @ transform.T
        + np.outer(transform @ base["M1"], shift)
        + np.outer(shift, transform @ base["M1"])
        + duration * np.outer(shift, shift)
    )
    transformed_centered = transform @ base["G_C"] @ transform.T
    direct_centered = direct_raw - np.outer(direct_m1, direct_m1) / duration
    augmented_transform = np.zeros((P + 1, P + 1), dtype=np.float64)
    augmented_transform[0, 0] = 1.0
    augmented_transform[1:, 0] = shift
    augmented_transform[1:, 1:] = transform
    transformed_augmented = augmented_transform @ base["G_aug"] @ augmented_transform.T
    direct_augmented = np.zeros((P + 1, P + 1), dtype=np.float64)
    direct_augmented[0, 0] = duration
    direct_augmented[0, 1:] = direct_m1
    direct_augmented[1:, 0] = direct_m1
    direct_augmented[1:, 1:] = direct_raw
    checks = {
        "first_moment": matrix_comparison(direct_m1, transformed_m1),
        "raw_gram": matrix_comparison(direct_raw, transformed_raw),
        "centered_translation_and_congruence": matrix_comparison(direct_centered, transformed_centered),
        "augmented_congruence": matrix_comparison(direct_augmented, transformed_augmented),
    }
    if gr is not None:
        vsegments = difference_segments(segments)
        vpoints = breakpoints(vsegments, 420.0, 480.0)
        direct_gr = np.zeros((P, P), dtype=np.float64)
        direct_shifted_gr = np.zeros((P, P), dtype=np.float64)
        starts = [seg[0] for seg in segments]
        for t, weight in quadrature_nodes(vpoints, nodes, weights, refine=False):
            gauged_difference = transform @ difference_features_at(t, vsegments)
            left = transform @ features_at(t, segments, starts) + shift
            right = transform @ features_at(t + 60.0, segments, starts) + shift
            shifted_difference = right - left
            direct_gr += 0.5 * weight * np.outer(gauged_difference, gauged_difference)
            direct_shifted_gr += 0.5 * weight * np.outer(shifted_difference, shifted_difference)
        transformed_gr = transform @ gr @ transform.T
        transformed_gc = transform @ base["G_C"] @ transform.T
        original_geometry = generalized_spectrum(base["G_C"], gr)
        transformed_geometry = generalized_spectrum(transformed_gc, transformed_gr)
        original_lambdas = np.asarray(original_geometry["generalized_eigenvalues"], dtype=np.float64)
        transformed_lambdas = np.asarray(transformed_geometry["generalized_eigenvalues"], dtype=np.float64)
        if len(original_lambdas) != len(transformed_lambdas):
            lambda_check = {"status": "support_dimension_mismatch", "passed": False}
        else:
            errors = np.abs(np.sort(original_lambdas) - np.sort(transformed_lambdas))
            max_error = float(np.max(errors)) if len(errors) else 0.0
            lambda_check = {
                "absolute_errors_sorted": errors.tolist(), "max_absolute_error": max_error,
                "tolerance": LAMBDA_ABS_TOL, "passed": max_error <= LAMBDA_ABS_TOL,
            }
        checks["difference_gram_congruence"] = matrix_comparison(direct_gr, transformed_gr)
        checks["generalized_eigenvalue_affine_invariance"] = lambda_check
        checks["constant_translation_cancels_from_difference"] = matrix_comparison(
            direct_shifted_gr, direct_gr
        )
    return {
        "transform": transform.tolist(),
        "constant_shift": shift.tolist(),
        "checks": checks,
        **audit_summary([value["passed"] for value in checks.values()]),
    }


def audit_one_psd(matrix: np.ndarray, record: dict | None) -> dict:
    if record is None:
        return {"status": "missing", "passed": False}
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    norm2 = float(np.linalg.norm(symmetric, ord=2))
    bound = 100.0 * matrix.shape[0] * np.finfo(np.float64).eps * norm2
    resolved = eigenvalues > bound
    rank = int(np.count_nonzero(resolved))
    condition = float(eigenvalues[-1] / eigenvalues[resolved][0]) if rank else None
    scope = "full" if rank == matrix.shape[0] else ("resolved_support_only" if rank else "unresolved")
    reported_bound = record.get("roundoff_bound")
    reported_bound = float(reported_bound) if reported_bound is not None else math.nan
    if not math.isfinite(reported_bound):
        bound_passed, bound_error = False, None
    elif bound == 0.0:
        bound_passed = bool(reported_bound == 0.0)
        bound_error = None if bound_passed else 1.0
    else:
        bound_error = abs(reported_bound - bound) / abs(bound)
        bound_passed = bool(bound_error <= 1e-12)
    symmetry = frobenius_norm(matrix - matrix.T)
    expected_status = (
        "within_roundoff_bound"
        if float(eigenvalues[0]) >= -bound and symmetry <= bound else "outside_roundoff_bound"
    )
    checks = {
        "eigenvalues": matrix_comparison(eigenvalues, np.asarray(record.get("eigenvalues", []), dtype=np.float64)),
        "min_eigenvalue": scalar_comparison(float(eigenvalues[0]), record.get("min_eigenvalue")),
        "symmetry_frobenius": symmetry,
        "symmetry_within_roundoff_bound": bool(symmetry <= bound),
        "roundoff_bound_relative_error": bound_error,
        "roundoff_bound_passed": bound_passed,
        "raw_condition_number": scalar_comparison(condition, record.get("raw_condition_number")),
        "raw_condition_scope": record.get("raw_condition_scope") == scope,
        "status": record.get("status") == expected_status == "within_roundoff_bound",
    }
    outcomes = [
        checks["eigenvalues"]["passed"], checks["min_eigenvalue"]["passed"],
        checks["symmetry_within_roundoff_bound"], checks["raw_condition_number"]["passed"],
        checks["roundoff_bound_passed"], checks["raw_condition_scope"], checks["status"],
    ]
    return {
        "checks": checks,
        "passed": False if False in outcomes else (None if None in outcomes else True),
    }


def audit_psd_records(case: dict) -> dict:
    raw_fields = ("raw_gram", "centered_gram", "augmented_gram")
    missing = [key for key in raw_fields if key not in case]
    if missing:
        return {
            "status": "NUMERICAL_MISMATCH", "missing_fields": missing,
            "passed_count": 0, "mismatch_count": len(missing), "unresolved_count": 0,
        }
    matrices = {
        "raw_gram": np.asarray(case["raw_gram"], dtype=np.float64),
        "centered_gram": np.asarray(case["centered_gram"], dtype=np.float64),
        "augmented_gram": np.asarray(case["augmented_gram"], dtype=np.float64),
    }
    audits = {
        name: audit_one_psd(matrix, case.get("matrix_checks", {}).get(name))
        for name, matrix in matrices.items()
    }
    summary = audit_summary([item["passed"] for item in audits.values()])
    return {**summary, "cases": audits}


def audit_spectral_diagnostics(case: dict) -> dict:
    unit = case.get("unit_l2_gram")
    if not isinstance(unit, dict) or any(key not in unit for key in ("uncentered", "centered", "augmented")):
        return {"status": "NUMERICAL_MISMATCH", "missing_fields": ["unit_l2_gram"], "passed_count": 0, "mismatch_count": 1, "unresolved_count": 0}
    matrices = {
        "R_raw": np.asarray(unit["uncentered"], dtype=np.float64),
        "R_centered": np.asarray(unit["centered"], dtype=np.float64),
        "R_augmented": np.asarray(unit["augmented"], dtype=np.float64),
    }
    spectral_records = case.get("spectral_diagnostics", {})
    audits = {}
    for name, matrix in matrices.items():
        order = matrix.shape[0]
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        maximum = max(0.0, float(eigenvalues[-1]))
        factors = [10, 100, 1000]
        thresholds = [factor * order * np.finfo(np.float64).eps * maximum for factor in factors]
        ranks = [int(np.count_nonzero(eigenvalues > threshold)) for threshold in thresholds]
        supported = eigenvalues[eigenvalues > thresholds[1]]
        condition = float(eigenvalues[-1] / supported[0]) if len(supported) else None
        scope = "full" if ranks[1] == order else ("resolved_support_only" if ranks[1] else "unresolved")
        record = case.get("spectral_diagnostics", {}).get(name)
        if record is None:
            audits[name] = {"status": "missing", "passed": False}
            continue
        checks = {
            "eigenvalues": matrix_comparison(eigenvalues, np.asarray(record.get("eigenvalues", []), dtype=np.float64)),
            "rank_threshold_factors": record.get("rank_threshold_factors") == factors,
            "rank_thresholds": relative_array_comparison(
                np.asarray(thresholds, dtype=np.float64),
                np.asarray(record.get("rank_thresholds", []), dtype=np.float64),
            ),
            "numerical_ranks": record.get("numerical_ranks") == ranks,
            "condition_number": scalar_comparison(condition, record.get("condition_number")),
            "condition_scope": record.get("condition_scope") == scope,
        }
        outcomes = [
            checks["eigenvalues"]["passed"], checks["rank_threshold_factors"],
            checks["rank_thresholds"]["passed"], checks["numerical_ranks"],
            checks["condition_number"]["passed"], checks["condition_scope"],
        ]
        audits[name] = {
            "checks": checks,
            "passed": False if False in outcomes else (None if None in outcomes else True),
        }
    outcomes = [item["passed"] for item in audits.values()]
    status = "NUMERICAL_MISMATCH" if False in outcomes else ("AUDIT_UNRESOLVED" if None in outcomes else "NUMERICAL_AGREEMENT")
    return {"status": status, "spectra": audits, "passed_count": sum(value is True for value in outcomes),
            "mismatch_count": sum(value is False for value in outcomes), "unresolved_count": sum(value is None for value in outcomes)}


def basis_metric_identity(case: dict) -> dict:
    geometry = case.get("clock_geometry")
    if geometry is None:
        return {"status": "not_applicable", "passed": True}
    required = ("resolved_beta_basis", "G_R", "centered_correlation_eigenvalues", "generalized_eigenvalues")
    missing = [key for key in required if key not in geometry]
    if "centered_gram" not in case or missing:
        return {
            "status": "NUMERICAL_MISMATCH",
            "missing_fields": missing + (["centered_gram"] if "centered_gram" not in case else []),
            "passed": False,
        }
    vectors = geometry["resolved_beta_basis"]
    rank = len(vectors)
    if not rank:
        return {"status": "undefined_zero_resolved_support", "rank": 0, "passed": None}
    basis = np.asarray(vectors, dtype=np.float64).T
    centered = np.asarray(case["centered_gram"], dtype=np.float64)
    remainder = np.asarray(geometry["G_R"], dtype=np.float64)
    c_metric = basis.T @ centered @ basis
    r_metric = basis.T @ remainder @ basis
    diagonal = np.diag(c_metric)
    if np.any(diagonal <= 0.0):
        return {"status": "invalid_nonpositive_resolved_metric", "rank": rank, "passed": False}
    expected_c = np.asarray(geometry["centered_correlation_eigenvalues"], dtype=np.float64)[-rank:]
    whitened = r_metric / np.sqrt(np.outer(diagonal, diagonal))
    lambdas = np.linalg.eigvalsh(0.5 * (whitened + whitened.T))
    observed = np.asarray(geometry["generalized_eigenvalues"], dtype=np.float64)
    c_offdiag = matrix_comparison(c_metric - np.diag(diagonal), np.zeros_like(c_metric))
    c_eigen = matrix_comparison(np.sort(diagonal), np.sort(expected_c))
    if len(lambdas) != len(observed):
        generalized = {"status": "support_dimension_mismatch", "passed": False}
    else:
        errors = np.abs(np.sort(lambdas) - np.sort(observed))
        generalized = {
            "absolute_errors_sorted": errors.tolist(),
            "tolerance": LAMBDA_ABS_TOL,
            "passed": bool(not len(errors) or np.max(errors) <= LAMBDA_ABS_TOL),
        }
    outcomes = [c_offdiag["passed"], c_eigen["passed"], generalized["passed"]]
    return {
        "status": "NUMERICAL_MISMATCH" if False in outcomes else "NUMERICAL_AGREEMENT",
        "rank": rank,
        "centered_metric_offdiagonal": c_offdiag,
        "centered_metric_eigenvalues": c_eigen,
        "generalized_metric_eigenvalues": generalized,
        "passed": all(outcomes),
    }


def audit_summary(outcomes: Sequence[bool | None]) -> dict:
    status = "NUMERICAL_MISMATCH" if False in outcomes else (
        "AUDIT_UNRESOLVED" if None in outcomes or not outcomes else "NUMERICAL_AGREEMENT"
    )
    return {
        "status": status,
        "passed": True if status == "NUMERICAL_AGREEMENT" else (False if status == "NUMERICAL_MISMATCH" else None),
        "passed_count": sum(value is True for value in outcomes),
        "mismatch_count": sum(value is False for value in outcomes),
        "unresolved_count": sum(value is None for value in outcomes),
    }

def relative_scalar_check(expected: float | None, reported: float | None, tolerance: float) -> dict:
    if expected is None or reported is None:
        return scalar_comparison(expected, reported)
    difference = abs(float(expected) - float(reported))
    scale = max(abs(float(expected)), abs(float(reported)))
    passed = difference == 0.0 if scale == 0.0 else difference <= tolerance * scale
    return {
        "absolute_difference": difference,
        "relative_difference": difference / scale if scale else 0.0,
        "relative_tolerance": tolerance,
        "passed": passed,
    }


def support_projector(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    if not vectors:
        return np.empty((P, 0), dtype=np.float64)
    basis = np.asarray(vectors, dtype=np.float64).reshape((-1, P)).T
    return np.linalg.qr(basis)[0][:, :basis.shape[1]]


def audit_clock_geometry(case: dict) -> dict:
    geometry = case.get("clock_geometry")
    if geometry is None:
        return {"status": "not_applicable", "passed": True}
    required = (
        "G_R", "G_C_minus_G_R", "G_R_frobenius_norm", "G_R_psd",
        "G_C_minus_G_R_psd", "centered_correlation_eigenvalues", "resolved_rank",
        "rank_threshold", "resolved_beta_basis", "generalized_eigenvalues",
        "generalized_roundoff_bound", "spectrum_scope",
    )
    missing = [key for key in required if key not in geometry]
    if missing or "centered_gram" not in case:
        return {
            "status": "missing_clock_geometry_field", "missing_fields": missing,
            "missing_centered_gram": "centered_gram" not in case, "passed": False,
        }
    centered = np.asarray(case["centered_gram"], dtype=np.float64)
    gr = np.asarray(geometry["G_R"], dtype=np.float64)
    expected_remainder = centered - gr
    expected = generalized_spectrum(centered, gr)
    reported_basis = geometry["resolved_beta_basis"]
    expected_basis = expected["resolved_beta_basis"]
    if expected["resolved_rank"] != len(reported_basis):
        projector_check = {"status": "rank_mismatch", "passed": False}
    elif expected["resolved_rank"] == 0:
        projector_check = {"status": "undefined_zero_energy_support", "passed": None}
    else:
        projector_check = matrix_comparison(
            support_projector(expected_basis) @ support_projector(expected_basis).T,
            support_projector(reported_basis) @ support_projector(reported_basis).T,
        )
    eigenvalues = matrix_comparison(
        np.asarray(expected["centered_correlation_eigenvalues"], dtype=np.float64),
        np.asarray(geometry["centered_correlation_eigenvalues"], dtype=np.float64),
    )
    lambdas = np.asarray(expected["generalized_eigenvalues"], dtype=np.float64)
    reported_lambdas = np.asarray(geometry["generalized_eigenvalues"], dtype=np.float64)
    if not len(lambdas) and not len(reported_lambdas):
        lambda_check = {"status": "undefined_zero_energy_support", "passed": None}
    elif len(lambdas) != len(reported_lambdas):
        lambda_check = {"status": "support_dimension_mismatch", "passed": False}
    else:
        errors = np.abs(np.sort(lambdas) - np.sort(reported_lambdas))
        max_error = float(np.max(errors)) if len(errors) else 0.0
        lambda_check = {
            "absolute_errors_sorted": errors.tolist(),
            "tolerance": LAMBDA_ABS_TOL,
            "passed": max_error <= LAMBDA_ABS_TOL,
        }
    remainder = geometry.get("G_C_minus_G_R")
    checks = {
        "remainder_identity": (
            {"status": "missing", "passed": False} if remainder is None
            else matrix_comparison(expected_remainder, np.asarray(remainder, dtype=np.float64))
        ),
        "G_R_psd": audit_one_psd(gr, geometry.get("G_R_psd")),
        "G_C_minus_G_R_psd": audit_one_psd(
            expected_remainder, geometry.get("G_C_minus_G_R_psd")
        ),
        "G_R_frobenius_norm": relative_scalar_check(
            frobenius_norm(gr) if frobenius_norm(gr) else None,
            geometry.get("G_R_frobenius_norm"), 1e-12,
        ),
        "centered_correlation_eigenvalues": eigenvalues,
        "resolved_rank": {
            "expected": expected["resolved_rank"],
            "reported": geometry["resolved_rank"],
            "passed": expected["resolved_rank"] == geometry["resolved_rank"],
        },
        "rank_threshold": relative_scalar_check(
            expected["rank_threshold"], geometry["rank_threshold"], 1e-12
        ),
        "support_projector": projector_check,
        "generalized_eigenvalues": lambda_check,
        "generalized_roundoff_bound": relative_scalar_check(
            expected["generalized_roundoff_bound"], geometry["generalized_roundoff_bound"], 1e-12
        ),
        "spectrum_scope": {
            "expected": expected["spectrum_scope"],
            "reported": geometry["spectrum_scope"],
            "passed": expected["spectrum_scope"] == geometry["spectrum_scope"],
        },
    }
    outcomes = [item.get("passed") for item in checks.values()]
    return {**audit_summary(outcomes), "checks": checks}


def compare_spectral_records(independent: dict, producer: dict) -> dict:
    names = ("R_raw", "R_centered", "R_augmented")
    paired, outcomes = {}, []
    for name in names:
        left = independent.get("spectral_diagnostics", {}).get(name)
        right = producer.get("spectral_diagnostics", {}).get(name)
        if left is None or right is None:
            paired[name] = {"status": "missing", "passed": False}
            outcomes.append(False)
            continue
        required = (
            "eigenvalues", "rank_threshold_factors", "rank_thresholds",
            "numerical_ranks", "condition_number", "condition_scope",
        )
        missing = [key for key in required if key not in left or key not in right]
        if missing:
            paired[name] = {"status": "missing_spectral_fields", "missing_fields": missing, "passed": False}
            outcomes.append(False)
            continue
        checks = {
            "eigenvalues": matrix_comparison(
                np.asarray(left["eigenvalues"], dtype=np.float64),
                np.asarray(right["eigenvalues"], dtype=np.float64),
            ),
            "rank_threshold_factors": left["rank_threshold_factors"] == right["rank_threshold_factors"],
            "rank_thresholds": relative_array_comparison(
                np.asarray(left["rank_thresholds"], dtype=np.float64),
                np.asarray(right["rank_thresholds"], dtype=np.float64),
            ),
            "numerical_ranks": left["numerical_ranks"] == right["numerical_ranks"],
            "condition_number": scalar_comparison(left["condition_number"], right["condition_number"]),
            "condition_scope": left["condition_scope"] == right["condition_scope"],
        }
        checks_passed = [
            checks["eigenvalues"]["passed"], checks["rank_threshold_factors"],
            checks["rank_thresholds"]["passed"], checks["numerical_ranks"],
            checks["condition_number"]["passed"], checks["condition_scope"],
        ]
        outcomes.extend(checks_passed)
        paired[name] = {
            "checks": checks,
            "passed": False if False in checks_passed else (None if None in checks_passed else True),
        }
    return {**audit_summary(outcomes), "spectra": paired}


def compare_case(independent: dict, producer: dict, base: dict) -> dict:
    outcomes: list[bool | None] = []
    results: dict[str, dict] = {}
    metadata_fields = (
        "case_id", "role", "schedule_key", "window_global_s",
        "schedule_dwell_seconds", "duration_s",
    )
    metadata_match = all(independent.get(key) == producer.get(key) for key in metadata_fields)
    results["schedule_metadata"] = {"passed": metadata_match}
    outcomes.append(metadata_match)
    producer_m1 = (
        np.asarray(producer["mean"], dtype=np.float64) * float(producer["duration_s"])
        if "mean" in producer and "duration_s" in producer else None
    )
    pairs = {
        "first_moment": (base.get("M1"), producer.get("first_moment")),
        "M1_from_mean": (base.get("M1"), producer_m1),
        "raw_gram": (independent.get("raw_gram"), producer.get("raw_gram")),
        "centered_gram": (independent.get("centered_gram"), producer.get("centered_gram")),
        "augmented_gram": (independent.get("augmented_gram"), producer.get("augmented_gram")),
        "unit_l2_uncentered": (
            independent.get("unit_l2_gram", {}).get("uncentered"),
            producer.get("unit_l2_gram", {}).get("uncentered"),
        ),
        "unit_l2_centered": (
            independent.get("unit_l2_gram", {}).get("centered"),
            producer.get("unit_l2_gram", {}).get("centered"),
        ),
        "unit_l2_augmented": (
            independent.get("unit_l2_gram", {}).get("augmented"),
            producer.get("unit_l2_gram", {}).get("augmented"),
        ),
    }
    for name, (left, right) in pairs.items():
        check = (
            {"status": "missing", "passed": False} if left is None or right is None
            else matrix_comparison(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64))
        )
        results[name] = check
        outcomes.append(check["passed"])
    independent_psd = audit_psd_records(independent)
    producer_psd = audit_psd_records(producer)
    independent_spectral = audit_spectral_diagnostics(independent)
    producer_spectral = audit_spectral_diagnostics(producer)
    independent_clock = audit_clock_geometry(independent)
    producer_clock = audit_clock_geometry(producer)
    spectral_pair = compare_spectral_records(independent, producer)
    results["independent_psd_audit"] = independent_psd
    results["producer_psd_audit"] = producer_psd
    results["independent_spectral_audit"] = independent_spectral
    results["producer_spectral_audit"] = producer_spectral
    results["independent_clock_geometry_audit"] = independent_clock
    results["producer_clock_geometry_audit"] = producer_clock
    results["spectral_comparison"] = spectral_pair
    for audit in (
        independent_psd, producer_psd, independent_spectral, producer_spectral,
        independent_clock, producer_clock, spectral_pair,
    ):
        outcomes.append(outcome_from_status(audit["status"]))
    own_geometry = independent.get("clock_geometry")
    other_geometry = producer.get("clock_geometry")
    if own_geometry is not None:
        if other_geometry is None:
            results["clock_geometry"] = {"status": "missing", "passed": False}
            outcomes.append(False)
        else:
            own_gr = np.asarray(own_geometry["G_R"], dtype=np.float64)
            other_gr_raw = other_geometry.get("G_R")
            if other_gr_raw is None:
                gr_check = {"status": "missing", "passed": False}
            else:
                other_gr = np.asarray(other_gr_raw, dtype=np.float64)
                if own_gr.shape != other_gr.shape:
                    gr_check = {
                        "status": "shape_mismatch", "independent_shape": list(own_gr.shape),
                        "producer_shape": list(other_gr.shape), "passed": False,
                    }
                else:
                    denominator = frobenius_norm(own_gr)
                    difference = frobenius_norm(own_gr - other_gr)
                    gr_check = {
                        "relative_frobenius_difference": difference / denominator if denominator else None,
                        "status": "unresolved_zero_reference_norm" if denominator == 0.0 else "compared",
                        "passed": None if denominator == 0.0 else difference / denominator <= REL_GR_TOL,
                    }
            results["G_R"] = gr_check
            outcomes.append(gr_check["passed"])
            other_remainder = other_geometry.get("G_C_minus_G_R")
            remainder_check = (
                {"status": "missing", "passed": False} if other_remainder is None
                else matrix_comparison(
                    np.asarray(own_geometry["G_C_minus_G_R"], dtype=np.float64),
                    np.asarray(other_remainder, dtype=np.float64),
                )
            )
            results["G_C_minus_G_R"] = remainder_check
            outcomes.append(remainder_check["passed"])
            own_center = np.asarray(own_geometry["centered_correlation_eigenvalues"], dtype=np.float64)
            other_center_raw = other_geometry.get("centered_correlation_eigenvalues")
            center_check = (
                {"status": "missing", "passed": False} if other_center_raw is None
                else matrix_comparison(
                    np.sort(own_center), np.sort(np.asarray(other_center_raw, dtype=np.float64))
                )
            )
            results["centered_correlation_eigenvalues"] = center_check
            outcomes.append(center_check["passed"])
            mine = np.asarray(own_geometry.get("generalized_eigenvalues", []), dtype=np.float64)
            other_values = np.asarray(other_geometry.get("generalized_eigenvalues", []), dtype=np.float64)
            if not len(mine) and not len(other_values):
                lambda_check = {"status": "undefined_zero_energy_support", "passed": None}
            elif len(mine) != len(other_values):
                lambda_check = {
                    "status": "support_dimension_mismatch", "independent_count": len(mine),
                    "producer_count": len(other_values), "passed": False,
                }
            else:
                errors = np.abs(np.sort(mine) - np.sort(other_values))
                max_error = float(np.max(errors)) if len(errors) else 0.0
                lambda_check = {
                    "status": "compared", "absolute_errors_sorted": errors.tolist(),
                    "max_absolute_error": max_error, "tolerance": LAMBDA_ABS_TOL,
                    "passed": max_error <= LAMBDA_ABS_TOL,
                }
            results["generalized_eigenvalues"] = lambda_check
            outcomes.append(lambda_check["passed"])
            own_vectors = own_geometry.get("resolved_beta_basis", [])
            other_vectors = other_geometry.get("resolved_beta_basis", [])
            own_basis = np.asarray(own_vectors, dtype=np.float64).reshape((-1, P)).T if own_vectors else np.empty((P, 0))
            other_basis = np.asarray(other_vectors, dtype=np.float64).reshape((-1, P)).T if other_vectors else np.empty((P, 0))
            if own_basis.shape[1] != other_basis.shape[1]:
                projector = {"status": "rank_mismatch", "passed": False}
            elif own_basis.shape[1] == 0:
                projector = {"status": "undefined_zero_energy_support", "passed": None}
            else:
                own_q = np.linalg.qr(own_basis)[0][:, :own_basis.shape[1]]
                other_q = np.linalg.qr(other_basis)[0][:, :other_basis.shape[1]]
                projector = matrix_comparison(own_q @ own_q.T, other_q @ other_q.T)
                projector["status"] = "compared"
            results["resolved_support_projector"] = projector
            outcomes.append(projector["passed"])
            for label, item in (
                ("independent_metric_identity", basis_metric_identity(independent)),
                ("producer_metric_identity", basis_metric_identity(producer)),
            ):
                results[label] = item
                outcomes.append(item.get("passed"))
    elif other_geometry is not None:
        results["clock_geometry"] = {"status": "unexpected_clock_geometry_for_source", "passed": False}
        outcomes.append(False)
    return {**audit_summary(outcomes), "checks": results}


def build_case(
    spec: tuple, nodes: np.ndarray, weights: np.ndarray
) -> tuple[dict, dict, dict]:
    case_id, role, schedule_key, dwell, window = spec
    lo, hi = map(float, window)
    segments = command_segments(dwell)
    base = moments_for_window(segments, lo, hi, nodes, weights, refine=False)
    refined = moments_for_window(segments, lo, hi, nodes, weights, refine=True)
    base["R_raw"], active_raw, zero_raw, norms_raw = normalized_gram(base["G_raw"])
    base["R_centered"], active_centered, zero_centered, norms_centered = normalized_gram(base["G_C"])
    base["R_augmented"], _, zero_augmented, norms_augmented = normalized_gram(base["G_aug"])
    spectra = {
        "R_raw": normalized_spectrum(base["R_raw"]),
        "R_centered": normalized_spectrum(base["R_centered"]),
        "R_augmented": normalized_spectrum(base["R_augmented"]),
    }
    refined["R_raw"], _, _, _ = normalized_gram(refined["G_raw"])
    refined["R_centered"], _, _, _ = normalized_gram(refined["G_C"])
    refined["R_augmented"], _, _, _ = normalized_gram(refined["G_aug"])
    checks = {
        "raw_gram": psd_record(base["G_raw"]),
        "centered_gram": psd_record(base["G_C"]),
        "augmented_gram": psd_record(base["G_aug"]),
    }
    duration = hi - lo
    case = {
        "case_id": case_id,
        "role": role,
        "schedule_key": schedule_key,
        "window_global_s": [int(lo), int(hi)],
        "schedule_dwell_seconds": [int(x) for x in dwell],
        "duration_s": duration,
        "first_moment": json_matrix(base["M1"]),
        "mean": (base["M1"] / duration).tolist(),
        "raw_gram": json_matrix(base["G_raw"]),
        "centered_gram": json_matrix(base["G_C"]),
        "augmented_gram": json_matrix(base["G_aug"]),
        "unit_l2_gram": {
            "uncentered": json_matrix(base["R_raw"]),
            "centered": json_matrix(base["R_centered"]),
            "augmented": json_matrix(base["R_augmented"]),
            "uncentered_zero_norm_columns": zero_raw,
            "centered_zero_norm_columns": zero_centered,
            "augmented_zero_norm_columns": zero_augmented,
        },
        "spectral_diagnostics": spectra,
        "matrix_checks": checks,
    }
    convergence = {
        key: frobenius_norm(np.asarray(base[key]) - np.asarray(refined[key]))
        for key in ("M1", "G_raw", "G_C", "G_aug", "R_raw", "R_centered", "R_augmented")
    }
    convergence_checks = {
        key: matrix_comparison(np.asarray(base[key]), np.asarray(refined[key]))
        for key in ("M1", "G_raw", "G_C", "G_aug", "R_raw", "R_centered", "R_augmented")
    }
    diagnostics = {
        "case_id": case_id,
        "quadrature": {
            "order": QORDER,
            "event_split": True,
            "refinement": "128-point Gauss-Legendre on each half of every event interval",
        },
        "quadrature_refinement_frobenius_residuals": convergence,
        "quadrature_convergence": {
            "checks": convergence_checks,
            **audit_summary([check["passed"] for check in convergence_checks.values()]),
        },
        "normalization_l2_norms": {
            "uncentered": norms_raw, "centered": norms_centered, "augmented": norms_augmented,
        },
        "moment_identity_residuals": {
            "centered_gram": frobenius_norm(
                base["G_C"] - (base["G_raw"] - np.outer(base["M1"], base["M1"]) / duration)
            ),
            "augmented_gram": frobenius_norm(
                base["G_aug"] - np.block([
                    [np.asarray([[duration]]), base["M1"][None, :]],
                    [base["M1"][:, None], base["G_raw"]],
                ])
            ),
        },
        "analytic_rank_prediction": {
            "centered_gram": 5,
            "augmented_gram": 6,
            "G_R": None if role == "source" else (4 if case_id == "target_periodic_bridge" else 5),
        },
        "base_for_producer_comparison": {"M1": json_matrix(base["M1"])},
    }
    centered_identity = base["G_raw"] - np.outer(base["M1"], base["M1"]) / duration
    augmented_identity = np.block([
        [np.asarray([[duration]]), base["M1"][None, :]],
        [base["M1"][:, None], base["G_raw"]],
    ])
    diagnostics["moment_identity_checks"] = {
        "centered_gram": matrix_comparison(base["G_C"], centered_identity),
        "augmented_gram": matrix_comparison(base["G_aug"], augmented_identity),
    }
    diagnostics["psd_record_self_audit"] = audit_psd_records(case)
    diagnostics["spectral_diagnostics_self_audit"] = audit_spectral_diagnostics(case)
    if role == "source":
        diagnostics["affine_gauge_checks"] = affine_gauge_checks(
            segments, lo, hi, base, nodes, weights
        )
    if role == "target":
        vsegments = difference_segments(segments)
        gr = gram_difference(vsegments, nodes, weights, refine=False)
        gr_refined = gram_difference(vsegments, nodes, weights, refine=True)
        geometry = generalized_spectrum(base["G_C"], gr)
        geometry.update({
            "G_R": json_matrix(gr),
            "G_C_minus_G_R": json_matrix(base["G_C"] - gr),
            "G_R_frobenius_norm": frobenius_norm(gr) if frobenius_norm(gr) else None,
            "G_R_psd": psd_record(gr),
            "G_C_minus_G_R_psd": psd_record(base["G_C"] - gr),
        })
        case["clock_geometry"] = geometry
        convergence["G_R"] = frobenius_norm(gr - gr_refined)
        gr_norm = frobenius_norm(gr)
        gr_refinement_error = frobenius_norm(gr - gr_refined)
        gr_refinement = {
            "relative_frobenius_difference": gr_refinement_error / gr_norm if gr_norm else None,
            "status": "unresolved_zero_reference_norm" if gr_norm == 0.0 else "compared",
            "passed": None if gr_norm == 0.0 else gr_refinement_error / gr_norm <= REL_GR_TOL,
        }
        diagnostics["quadrature_convergence"]["checks"]["G_R"] = gr_refinement
        diagnostics["quadrature_convergence"].update(
            audit_summary([check["passed"] for check in diagnostics["quadrature_convergence"]["checks"].values()])
        )
        diagnostics["affine_gauge_checks"] = affine_gauge_checks(
            segments, lo, hi, base, nodes, weights, gr
        )
        diagnostics["clock_geometry_self_audit"] = audit_clock_geometry(case)
        phase = phase_fold_gram(segments, nodes, weights)
        phase_denominator = frobenius_norm(gr)
        phase_error = frobenius_norm(phase - gr)
        diagnostics["phase_fold_identity"] = {
            "method": "direct event-convolution X(t), X(t+60) and two-half residual",
            "G_R_relative_frobenius_residual": phase_error / phase_denominator if phase_denominator else None,
            "status": "unresolved_zero_reference_norm" if phase_denominator == 0.0 else "compared",
            "passed": None if phase_denominator == 0.0 else phase_error / phase_denominator <= REL_GR_TOL,
        }
        diagnostics["metric_identity"] = basis_metric_identity(case)
    return case, {"M1": base["M1"]}, diagnostics


def periodic_transient_check(segments: Sequence[Segment]) -> list[dict]:
    vsegments = difference_segments(segments)
    min_subnormal_log = math.log(float.fromhex("0x0.0000000000001p-1022"))
    checks = []
    for tau in TAUS:
        log_abs = -450.0 / tau + math.log(-math.expm1(-30.0 / tau))
        exact = -math.exp(log_abs) if log_abs >= min_subnormal_log else 0.0
        if exact == 0.0:
            checks.append({
                "tau_s": int(tau), "delta420": None, "exact_log_abs": log_abs,
                "component_relative_error": None, "status": "underflow_log_bound",
            })
            continue
        observed = convolution(420.0, vsegments, tau, -60.0)
        relative = abs(observed - exact) / abs(exact)
        if relative > 1e-9:
            raise ArithmeticError(f"periodic transient check failed for tau={tau}: relative_error={relative}")
        checks.append({
            "tau_s": int(tau), "delta420": observed, "exact_log_abs": log_abs,
            "component_relative_error": relative, "status": "representable_checked",
        })
    return checks


def underflow_log_bounds() -> list[dict]:
    minimum_subnormal_log = math.log(float.fromhex("0x0.0000000000001p-1022"))
    bounds = []
    for i, tau_i in enumerate(TAUS):
        log_i = -450.0 / tau_i + math.log(-math.expm1(-30.0 / tau_i))
        for j in range(i, len(TAUS)):
            tau_j = TAUS[j]
            harmonic_tau = tau_i * tau_j / (tau_i + tau_j)
            log_j = -450.0 / tau_j + math.log(-math.expm1(-30.0 / tau_j))
            log_value = (
                math.log(0.5) + log_i + log_j + math.log(harmonic_tau)
                + math.log(-math.expm1(-60.0 / harmonic_tau))
            )
            if math.exp(log_value) != 0.0:
                continue
            for row_i, column_i in ((i + 1, j + 1), (j + 1, i + 1)) if i != j else ((i + 1, j + 1),):
                bounds.append({
                    "matrix": "target_periodic_bridge.clock_geometry.G_R",
                    "row": FEATURES[row_i], "column": FEATURES[column_i],
                    "log_abs_bound": log_value,
                    "reason": "exact finite-history component is nonzero but its squared-moment entry underflows binary64",
                })
    return bounds


def repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError as exc:
        raise ValueError(f"input/output must remain within the repository: {path}") from exc


def make_input_context(args) -> dict:
    input_paths = {
        "protocol": args.protocol.resolve(),
        "card": args.card.resolve(),
        "schema": args.schema.resolve(),
        "producer": args.producer.resolve(),
        "precompute": args.precompute.resolve(),
        "proof": SCRIPT.with_name("PRESCORE_RANK_PROOF_REVIEW.zh-CN.md"),
    }
    if any(not path.is_file() for path in input_paths.values()):
        raise SystemExit("a pinned pre-score input file is missing")
    hashes = {key: sha256(path) for key, path in input_paths.items()}
    static_binding = json.loads(args.binding.read_text(encoding="utf-8"))
    binding_keys = {
        "code_sha256": sha256(SCRIPT),
        "proof_sha256": hashes["proof"],
        "card_sha256": hashes["card"],
        "protocol_sha256": hashes["protocol"],
        "producer_sha256": hashes["producer"],
        "schema_sha256": hashes["schema"],
        "precompute_manifest_sha256": hashes["precompute"],
    }
    for key, observed in binding_keys.items():
        if static_binding.get(key) != observed:
            raise SystemExit(f"pre-score binding mismatch: {key}")
    contract = load_contract(input_paths["protocol"])
    precompute = json.loads(input_paths["precompute"].read_text(encoding="utf-8"))
    if precompute.get("status") != "ARMED_NO_SCORES":
        raise SystemExit("precompute manifest is not in ARMED_NO_SCORES state")
    schedule_sha = stable_json_sha(schedule_payload(contract["E6"], contract["case_specs"]))
    manifest_hashes = {
        "protocol_sha256": hashes["protocol"],
        "card_sha256": hashes["card"],
        "producer_sha256": hashes["producer"],
        "schema_sha256": hashes["schema"],
        "schedule_arrays_sha256": schedule_sha,
    }
    for key, value in manifest_hashes.items():
        if precompute.get(key) != value:
            raise SystemExit(f"precompute manifest binding mismatch: {key}")
    return {
        "paths": input_paths,
        "hashes": hashes,
        "code_sha256": binding_keys["code_sha256"],
        "static_binding": static_binding,
        "contract": contract,
        "schedule_sha256": schedule_sha,
        "manifest_hashes": manifest_hashes,
    }


def write_json_exclusive(path: Path, value: dict) -> None:
    path = path.resolve()
    repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def outcome_from_status(status: str) -> bool | None:
    if status in ("NUMERICAL_AGREEMENT", "not_applicable"):
        return True
    if status == "NUMERICAL_MISMATCH":
        return False
    return None


def independent_self_audit(case_diagnostics: dict, transient: Sequence[dict]) -> dict:
    outcomes: list[bool | None] = []
    for diagnostic in case_diagnostics.values():
        for key in (
            "quadrature_convergence", "psd_record_self_audit",
            "spectral_diagnostics_self_audit", "affine_gauge_checks",
            "clock_geometry_self_audit",
        ):
            if key in diagnostic:
                outcomes.append(outcome_from_status(diagnostic[key]["status"]))
        for check in diagnostic.get("moment_identity_checks", {}).values():
            outcomes.append(check["passed"])
        for key in ("phase_fold_identity", "metric_identity"):
            if key in diagnostic:
                outcomes.append(diagnostic[key].get("passed"))
    transient_checks = []
    for item in transient:
        passed = (
            item["component_relative_error"] <= 1e-9
            if item["status"] == "representable_checked" else None
        )
        transient_checks.append({"tau_s": item["tau_s"], "status": item["status"], "passed": passed})
        outcomes.append(passed)
    return {**audit_summary(outcomes), "periodic_transient_checks": transient_checks}


def compare_transient_records(independent: dict, producer: dict) -> dict:
    own = independent.get("periodic_transient_check")
    other = producer.get("periodic_transient_check")
    if not isinstance(own, list) or not isinstance(other, list):
        return {"status": "missing_transient_records", "passed": False}
    outcomes: list[bool | None] = []
    rows = []
    if len(own) != len(other):
        return {"status": "length_mismatch", "independent_count": len(own), "producer_count": len(other), "passed": False}
    for left, right in zip(own, other):
        fields_ok = left.get("tau_s") == right.get("tau_s") and left.get("status") == right.get("status")
        log_check = relative_scalar_check(left.get("exact_log_abs"), right.get("exact_log_abs"), 1e-12)
        if left.get("delta420") is None and right.get("delta420") is None:
            delta_check = {"status": "unrepresentable_component", "passed": None}
        elif left.get("delta420") is None or right.get("delta420") is None:
            delta_check = {"status": "null_mismatch", "passed": False}
        else:
            difference = abs(float(left["delta420"]) - float(right["delta420"]))
            scale = max(abs(float(left["delta420"])), abs(float(right["delta420"])))
            relative = difference / scale if scale else 0.0
            delta_check = {"relative_difference": relative, "passed": relative <= 1e-9}
        rel_left, rel_right = left.get("component_relative_error"), right.get("component_relative_error")
        component_check = scalar_comparison(rel_left, rel_right)
        row_outcomes = [fields_ok, log_check["passed"], delta_check["passed"], component_check["passed"]]
        outcomes.extend(row_outcomes)
        rows.append({
            "tau_s": left.get("tau_s"), "field_identity": fields_ok,
            "exact_log_abs": log_check, "delta420": delta_check,
            "component_relative_error": component_check,
            "passed": False if False in row_outcomes else (None if None in row_outcomes else True),
        })
    own_bounds = independent.get("underflow_log_bounds")
    other_bounds = producer.get("underflow_log_bounds")
    if not isinstance(own_bounds, list) or not isinstance(other_bounds, list) or len(own_bounds) != len(other_bounds):
        bound_check = {"status": "missing_or_length_mismatch", "passed": False}
    else:
        bound_outcomes, comparisons = [], []
        for left, right in zip(own_bounds, other_bounds):
            identity = all(left.get(key) == right.get(key) for key in ("matrix", "row", "column", "reason"))
            log_check = relative_scalar_check(left.get("log_abs_bound"), right.get("log_abs_bound"), 1e-12)
            bound_outcomes.extend((identity, log_check["passed"]))
            comparisons.append({"field_identity": identity, "log_abs_bound": log_check})
        bound_check = {
            **audit_summary(bound_outcomes), "comparisons": comparisons,
        }
    outcomes.append(
        bound_check["passed"] if "passed" in bound_check
        else outcome_from_status(bound_check["status"])
    )
    status = "NUMERICAL_MISMATCH" if False in outcomes else (
        "AUDIT_UNRESOLVED" if None in outcomes else "NUMERICAL_AGREEMENT"
    )
    return {
        "status": status,
        "passed_count": sum(value is True for value in outcomes),
        "mismatch_count": sum(value is False for value in outcomes),
        "unresolved_count": sum(value is None for value in outcomes),
        "transient_rows": rows,
        "underflow_log_bounds": bound_check,
    }


def numeric_counts(value) -> tuple[int, int]:
    if isinstance(value, bool) or value is None:
        return 0, 0
    if isinstance(value, (int, float)):
        return 1, int(math.isfinite(float(value)))
    if isinstance(value, list):
        counts = [numeric_counts(item) for item in value]
    elif isinstance(value, dict):
        counts = [numeric_counts(item) for item in value.values()]
    else:
        return 0, 0
    return sum(item[0] for item in counts), sum(item[1] for item in counts)


def collect_errors(value, output: dict) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            metric = {
                "frobenius_difference": "max_frobenius_difference",
                "relative_frobenius_difference": "max_relative_frobenius_difference",
                "max_absolute_error": "max_absolute_spectral_error",
            }.get(key)
            if metric and isinstance(item, (int, float)) and math.isfinite(float(item)):
                output[metric] = max(output.get(metric, 0.0), abs(float(item)))
            collect_errors(item, output)
    elif isinstance(value, list):
        for item in value:
            collect_errors(item, output)


def compare_producer_output(producer_path: Path, independent: dict, bases: dict, context: dict) -> dict:
    if not producer_path.is_file():
        return {"status": "NUMERICAL_MISMATCH", "reason": "producer_result_missing", "passed_count": 0, "mismatch_count": 1, "unresolved_count": 0}
    producer_path = producer_path.resolve()
    repo_path(producer_path)
    producer = json.loads(producer_path.read_text(encoding="utf-8"))
    if producer.get("schema") != "toyoshima_e6_command_geometry_v1" or producer.get("status") != "COMMAND_ONLY_NO_Y":
        return {"status": "NUMERICAL_MISMATCH", "reason": "producer_result_not_command_only_schema", "passed_count": 0, "mismatch_count": 1, "unresolved_count": 0}
    expected_provenance = {
        "protocol_sha256": context["hashes"]["protocol"],
        "card_sha256": context["hashes"]["card"],
        "producer_sha256": context["hashes"]["producer"],
        "schema_sha256": context["hashes"]["schema"],
        "precompute_manifest_sha256": context["hashes"]["precompute"],
        "schedule_arrays_sha256": context["schedule_sha256"],
    }
    provenance = producer.get("provenance", {})
    provenance_mismatches = [
        key for key, value in expected_provenance.items() if provenance.get(key) != value
    ]
    if provenance_mismatches:
        return {
            "status": "NUMERICAL_MISMATCH", "reason": "producer_result_provenance_mismatch",
            "provenance_mismatches": provenance_mismatches,
            "producer_result_path": repo_path(producer_path),
            "producer_result_sha256": sha256(producer_path),
            "passed_count": 0, "mismatch_count": 1, "unresolved_count": 0,
        }
    expected_ids = [spec[0] for spec in context["contract"]["case_specs"]]
    own_cases = {case["case_id"]: case for case in independent["cases"]}
    producer_list = producer.get("cases", [])
    producer_ids = [case.get("case_id") for case in producer_list]
    producer_cases = {case.get("case_id"): case for case in producer_list}
    structure_ok = (
        len(independent["cases"]) == 5 and set(own_cases) == set(expected_ids)
        and len(producer_list) == 5 and set(producer_ids) == set(expected_ids)
        and len(producer_ids) == len(set(producer_ids))
    )
    outcomes: list[bool | None] = [structure_ok]
    comparisons, values = {}, {}
    for case_id in expected_ids:
        if case_id not in own_cases or case_id not in producer_cases:
            comparisons[case_id] = {"status": "missing_case", "passed": False}
            outcomes.append(False)
            continue
        own, other = own_cases[case_id], producer_cases[case_id]
        comparison = compare_case(own, other, bases[case_id])
        comparisons[case_id] = comparison
        outcomes.append(comparison["passed"])
        values[case_id] = {
            "independent": {
                "spectral_eigenvalues": {
                    key: val["eigenvalues"] for key, val in own["spectral_diagnostics"].items()
                },
                "resolved_rank": (own.get("clock_geometry") or {}).get("resolved_rank"),
                "generalized_eigenvalues": (own.get("clock_geometry") or {}).get("generalized_eigenvalues"),
            },
            "producer": {
                "spectral_eigenvalues": {
                    key: val["eigenvalues"] for key, val in other["spectral_diagnostics"].items()
                },
                "resolved_rank": (other.get("clock_geometry") or {}).get("resolved_rank"),
                "generalized_eigenvalues": (other.get("clock_geometry") or {}).get("generalized_eigenvalues"),
            },
        }
    transient = compare_transient_records(independent, producer)
    outcomes.append(outcome_from_status(transient["status"]))
    summary = audit_summary(outcomes)
    max_errors = {}
    collect_errors(comparisons, max_errors)
    own_finite = numeric_counts(independent["cases"])
    producer_finite = numeric_counts(producer_list)
    return {
        "schema": "toyoshima_e6_independent_comparison_receipt_v1",
        **summary,
        "producer_result_path": repo_path(producer_path),
        "producer_result_sha256": sha256(producer_path),
        "case_structure_match": structure_ok,
        "case_statuses": {case_id: item.get("status") for case_id, item in comparisons.items()},
        "case_comparisons": comparisons,
        "periodic_transient_comparison": transient,
        "finite_numeric_entries": {
            "independent": {"total": own_finite[0], "finite": own_finite[1]},
            "producer": {"total": producer_finite[0], "finite": producer_finite[1]},
        },
        "max_errors": max_errors,
        "eigenvalues": values,
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--producer", type=Path, default=DEFAULT_PRODUCER)
    parser.add_argument("--precompute", type=Path, default=DEFAULT_PRECOMPUTE)
    parser.add_argument("--binding", type=Path, default=DEFAULT_BINDING)
    parser.add_argument("--producer-json", type=Path, help="published command-only producer result; read only after independent calculation")
    parser.add_argument("--output", type=Path, help="new independent command-only result path")
    parser.add_argument("--go", action="store_true", help="explicit parent authorization for command-only geometry calculation")
    return parser


def main() -> int:
    args = make_parser().parse_args()
    if not args.go:
        print(json.dumps({"status": "WAITING_FOR_PARENT_GO_NO_GEOMETRY_COMPUTED"}))
        return 0
    if args.output is None:
        raise SystemExit("--output is required with --go")
    context = make_input_context(args)
    output = args.output if args.output.is_absolute() else REPO / args.output
    output = output.resolve()
    repo_path(output)
    binding_output = output.with_suffix(output.suffix + ".binding.json")
    diagnostic_output = output.with_suffix(output.suffix + ".diagnostics.json")
    if any(path.exists() for path in (output, binding_output, diagnostic_output)):
        raise SystemExit("refusing to overwrite independent result, binding, or diagnostics")
    binding_record = {
        "status": "PRE_SCORE_BINDING_RECORDED_BEFORE_MOMENTS",
        "code_path": repo_path(SCRIPT),
        "code_sha256": context["code_sha256"],
        "proof_path": repo_path(context["paths"]["proof"]),
        "proof_sha256": context["hashes"]["proof"],
        "protocol_path": repo_path(context["paths"]["protocol"]),
        "protocol_sha256": context["hashes"]["protocol"],
        "card_path": repo_path(context["paths"]["card"]),
        "card_sha256": context["hashes"]["card"],
        "producer_path": repo_path(context["paths"]["producer"]),
        "producer_sha256": context["hashes"]["producer"],
        "schema_path": repo_path(context["paths"]["schema"]),
        "schema_sha256": context["hashes"]["schema"],
        "precompute_manifest_sha256": context["hashes"]["precompute"],
        "schedule_arrays_sha256": context["schedule_sha256"],
        "parent_go_flag": True,
    }
    write_json_exclusive(binding_output, binding_record)
    nodes, weights = np.polynomial.legendre.leggauss(QORDER)
    cases, bases, case_diagnostics = [], {}, {}
    for spec in context["contract"]["case_specs"]:
        case, base, diagnostics = build_case(spec, nodes, weights)
        cases.append(case)
        bases[case["case_id"]] = base
        case_diagnostics[case["case_id"]] = diagnostics
    periodic_case = next(spec for spec in context["contract"]["case_specs"] if spec[0] == "target_periodic_bridge")
    transient = periodic_transient_check(command_segments(periodic_case[3]))
    self_audit = independent_self_audit(case_diagnostics, transient)
    output_record = {
        "schema": "toyoshima_e6_command_geometry_v1",
        "status": "COMMAND_ONLY_NO_Y",
        "provenance": {
            "protocol_path": repo_path(context["paths"]["protocol"]),
            "protocol_sha256": context["hashes"]["protocol"],
            "card_path": repo_path(context["paths"]["card"]),
            "card_sha256": context["hashes"]["card"],
            "producer_path": repo_path(context["paths"]["producer"]),
            "producer_sha256": context["hashes"]["producer"],
            "schema_path": repo_path(context["paths"]["schema"]),
            "schema_sha256": context["hashes"]["schema"],
            "precompute_manifest_sha256": context["hashes"]["precompute"],
            "schedule_arrays_sha256": context["schedule_sha256"],
            "inputs_used": "E6 protocol JSON command arrays only; no neural Y, images, fitted coefficients, or sampling clock",
        },
        "contract": {
            "feature_order": list(FEATURES),
            "u_mapping": "u=(mM-50)/25; 25mM=-1; 50mM=0",
            "filter_taus_s": [1, 3, 10, 30],
            "filter_init": "all filters zero at session t=0; continuous through full preamble and suffix",
            "time_unit": "s",
            "matrix_unit": "s times feature_i times feature_j",
            "matrix_compare": "Frobenius error <= atol + rtol*max(operand Frobenius norms), atol=1e-10 and rtol=1e-10; matrices are in s*feature_i*feature_j units where dimensional, otherwise dimensionless",
            "gr_compare_relative": "relative Frobenius error <=1e-9 against independent G_R norm; no absolute pass for tiny nonzero periodic tail",
            "generalized_spectrum_atol": 1e-8,
            "rank_rule": "R_C centered-correlation eigenvalue >100*p*eps64*lambda_max(R_C); no ridge; rank<5 means resolved-support-only bounds",
            "psd_roundoff_rule": "100*p*eps64*||M||_2, using each matrix's own norm",
            "generalized_range_roundoff_rule": "100*p*eps64*max(1,||whitened generalized matrix||_2)",
        },
        "cases": cases,
        "periodic_transient_check": transient,
        "underflow_log_bounds": underflow_log_bounds(),
    }
    comparison = (
        compare_producer_output(args.producer_json, output_record, bases, context)
        if args.producer_json is not None else None
    )
    combined = audit_summary([
        outcome_from_status(self_audit["status"]),
        outcome_from_status(comparison["status"]) if comparison is not None else None,
    ])
    write_json_exclusive(output, output_record)
    diagnostics_record = {
        "schema": "toyoshima_e6_independent_quadrature_diagnostics_v1",
        "code_sha256": context["code_sha256"],
        "proof_sha256": context["hashes"]["proof"],
        "independent_result_sha256": sha256(output),
        "quadrature": {
            "order": QORDER, "event_split": True,
            "nested_refinement": "128-point Gauss-Legendre on each half event interval",
        },
        "cases": case_diagnostics,
        "self_audit": self_audit,
        "producer_comparison": comparison,
        "combined_audit": combined,
        "inputs_used": "E6 protocol command arrays only; no neural Y, images, fitted coefficients, or sampling clock",
    }
    write_json_exclusive(diagnostic_output, diagnostics_record)
    status = comparison["status"] if comparison is not None else "INDEPENDENT_ONLY_NOT_COMPARED"
    print(json.dumps({
        "status": status,
        "output": repo_path(output),
        "binding": repo_path(binding_output),
        "diagnostics_receipt": repo_path(diagnostic_output),
        "case_ids": [case["case_id"] for case in cases],
        "self_audit": {
            key: self_audit[key]
            for key in ("status", "passed_count", "mismatch_count", "unresolved_count")
        },
        "combined_audit": combined,
        "comparison_max_errors": comparison.get("max_errors") if comparison else None,
        "comparison_finite_counts": comparison.get("finite_numeric_entries") if comparison else None,
    }, ensure_ascii=False))
    if combined["status"] == "NUMERICAL_MISMATCH":
        return 2
    if combined["status"] == "AUDIT_UNRESOLVED":
        return 3
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

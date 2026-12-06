#!/usr/bin/env python3
"""Metadata-only exact geometry diagnostic; never opens processed neural signals."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = ROOT / "experiments/toyoshima_state_recency_design/window_plan.json"
PREFLIGHT_PATH = ROOT / "experiments/toyoshima_past_trajectory/independent/metadata_preflight.json"
OUT_PATH = Path(__file__).resolve().parent / "projection_results.json"
N_FRAMES = 6000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boundary(first_frame: float, half_period: float, cycle: int) -> int:
    return math.floor(first_frame + cycle * 2 * half_period)


def interval_from_cycles(first_frame: float, half_period: float, start: int, end: int) -> list[int]:
    return [boundary(first_frame, half_period, start), boundary(first_frame, half_period, end)]


def frame_count(interval: list[int]) -> int:
    return interval[1] - interval[0]


def mean_index(interval: list[int]) -> Fraction:
    a, b = interval
    return Fraction(a + b - 1, 2)


def h_cov(a: list[int], b: list[int]) -> Fraction:
    n_a, n_b = frame_count(a), frame_count(b)
    overlap = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    mu_a = mean_index(a) - Fraction(N_FRAMES - 1, 2)
    mu_b = mean_index(b) - Fraction(N_FRAMES - 1, 2)
    q_norm = Fraction(N_FRAMES * (N_FRAMES**2 - 1), 12)
    return Fraction(overlap, n_a * n_b) - Fraction(1, N_FRAMES) - mu_a * mu_b / q_norm


def metric_fractions(c: list[int], r: list[int], t: list[int]) -> dict[str, Fraction]:
    vm = h_cov(c, c)
    vr = h_cov(r, r)
    cov_mr = h_cov(c, r)
    vy = h_cov(t, t)
    cov_ym = h_cov(t, c)
    cov_yr = h_cov(t, r)
    det = vm * vr - cov_mr**2
    if min(vm, vr, vy, det) <= 0:
        raise ArithmeticError("Non-positive covariance variance/determinant in frozen geometry")
    r2_level = cov_ym**2 / (vy * vm)
    r2_recent = cov_yr**2 / (vy * vr)
    r2_history = (cov_ym**2 * vr - 2 * cov_ym * cov_yr * cov_mr + cov_yr**2 * vm) / (vy * det)
    return {
        "r2_level": r2_level,
        "r2_recent": r2_recent,
        "r2_history": r2_history,
        "r2_increment_vs_level": r2_history - r2_level,
        "r2_increment_vs_recent": r2_history - r2_recent,
    }


def metric_values(metrics: dict[str, Fraction]) -> dict[str, float]:
    return {key: float(value) for key, value in metrics.items()}


def summarize(rows: list[dict], metric_keys: list[str], denominator_key: str, expected_key: str | None = None) -> dict:
    result = {denominator_key: len(rows)}
    if expected_key:
        result[expected_key] = len(rows)
    for key in metric_keys:
        vals = [row[key] for row in rows]
        result[key] = {
            "median": float(statistics.median(vals)),
            "min": min(vals),
            "max": max(vals),
        }
        if key.startswith("r2_increment"):
            result[key].update({
                "positive": sum(value > 0 for value in vals),
                "negative": sum(value < 0 for value in vals),
                "zero": sum(value == 0 for value in vals),
            })
    return result


def contrast_weights(first_frame: float, half_period: float, start: int) -> tuple[list[int], list[Fraction]]:
    cycles = [interval_from_cycles(first_frame, half_period, start + i, start + i + 1) for i in range(3)]
    centers = [mean_index(cycle) for cycle in cycles]
    if not centers[0] < centers[1] < centers[2]:
        raise ArithmeticError("Non-increasing exact cycle centers")
    # Exact divided-difference coefficients; a common positive factor is irrelevant to sign.
    coeffs = [centers[1] - centers[2], centers[2] - centers[0], centers[0] - centers[1]]
    if sum(coeffs, Fraction(0)) != 0 or sum((a * c for a, c in zip(coeffs, centers)), Fraction(0)) != 0:
        raise ArithmeticError("Exact affine-annihilation proof failed")
    return cycles, coeffs


def main() -> None:
    plan_bytes = PLAN_PATH.read_bytes()
    preflight_bytes = PREFLIGHT_PATH.read_bytes()
    plan = json.loads(plan_bytes)
    preflight = json.loads(preflight_bytes)
    plan_records = {str(row["sample_id"]): row for row in plan["records"]}
    meta_rows = {(str(row["sample_id"]), int(row["lag_cycles"])): row for row in preflight["cycle_split_rows"]}
    if len(plan_records) != 20 or len(meta_rows) != 40:
        raise ValueError("Expected 20 frozen records and 40 metadata C/T rows")

    exact_rows: list[dict] = []
    for sample_id, record in plan_records.items():
        ff = record["first_frame"]
        hp = record["half_period_frames"]
        n = math.floor((N_FRAMES - ff) / (2 * hp))
        if n != record["N"] or record["frames"] != N_FRAMES:
            raise ValueError(f"Frozen complete-cycle/frame mismatch for record {sample_id}")
        by_lag = {
            int(cell["ell"]): cell
            for cell in record["cells"]
            if cell.get("anchor_id") == "late" and cell.get("arm_id") in ("ell1", "ell5")
        }
        if set(by_lag) != {1, 5}:
            raise ValueError(f"Missing frozen late ell1/ell5 cells for record {sample_id}")
        for lag, cell in sorted(by_lag.items()):
            meta = meta_rows[(sample_id, lag)]
            if meta["first_frame"] != ff or meta["half_period_frames"] != hp:
                raise ValueError(f"Preflight timing differs from frozen plan for {sample_id}, lag {lag}")
            c_start, c_end = cell["calibration_cycles"]
            t_start, t_end = cell["assessment_cycles"]
            if meta["calibration_cycles"] != [c_start, c_end] or meta["assessment_cycles"] != [t_start, t_end]:
                raise ValueError(f"Preflight cycle bounds differ from frozen plan for {sample_id}, lag {lag}")
            c = interval_from_cycles(ff, hp, c_start, c_end)
            r = interval_from_cycles(ff, hp, c_start + 1, c_end)
            t = interval_from_cycles(ff, hp, t_start, t_end)
            split = boundary(ff, hp, c_start + 1)
            if c != cell["calibration_frames"] or t != cell["assessment_frames"]:
                raise ValueError(f"Full-precision boundary recomputation mismatch for {sample_id}, lag {lag}")
            if c != meta["calibration_frames"] or t != meta["assessment_frames"] or split != meta["split_frame"]:
                raise ValueError(f"Independent metadata geometry mismatch for {sample_id}, lag {lag}")
            if not (0 <= c[0] < split < c[1] <= N_FRAMES and 0 <= t[0] < t[1] <= N_FRAMES):
                raise ValueError(f"Invalid half-open support for {sample_id}, lag {lag}")
            m = metric_fractions(c, r, t)
            exact_rows.append({
                "sample_id": sample_id,
                "animal": str(record["animal"]),
                "AN": int(record["anesthesia"]),
                "lag_cycles": lag,
                "N_complete_cycles": n,
                "C_frames": c,
                "last_C_cycle_frames": r,
                "T_frames": t,
                "n_frames": {"C": frame_count(c), "last_C_cycle": frame_count(r), "T": frame_count(t)},
                "_metrics": m,
            })

    metrics_keys = ["r2_level", "r2_recent", "r2_history", "r2_increment_vs_level", "r2_increment_vs_recent"]
    output_rows = []
    for row in exact_rows:
        item = {key: value for key, value in row.items() if key != "_metrics"}
        item.update(metric_values(row["_metrics"]))
        output_rows.append(item)

    by_stratum_records: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in output_rows:
        by_stratum_records[(row["AN"], row["lag_cycles"])].append(row)
    record_descriptives = []
    for (an, lag), rows in sorted(by_stratum_records.items()):
        expected = 12 if an == 0 else 8
        if len(rows) != expected:
            raise ValueError(f"Record denominator mismatch in AN{an}, lag {lag}")
        record_descriptives.append({
            "AN": an,
            "lag_cycles": lag,
            "expected_records": expected,
            **summarize(rows, metrics_keys, "n_records"),
        })

    unit_values: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for row in output_rows:
        unit_values[(row["animal"], row["AN"], row["lag_cycles"])].append(row)
    unit_rows = []
    for (animal, an, lag), rows in sorted(unit_values.items(), key=lambda x: (x[0][1], x[0][2], int(x[0][0]))):
        unit_rows.append({
            "animal": animal,
            "AN": an,
            "lag_cycles": lag,
            "record_ids": sorted(row["sample_id"] for row in rows),
            "record_count": len(rows),
            **{key: float(sum((row[key] for row in rows), Fraction(0)) / len(rows)) for key in metrics_keys},
        })
    by_stratum_units: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in unit_rows:
        by_stratum_units[(row["AN"], row["lag_cycles"])].append(row)
    unit_descriptives = []
    for (an, lag), rows in sorted(by_stratum_units.items()):
        expected = 11 if an == 0 else 8
        if len(rows) != expected:
            raise ValueError(f"Animal×AN denominator mismatch in AN{an}, lag {lag}")
        unit_descriptives.append({
            "AN": an,
            "lag_cycles": lag,
            "expected_animal_by_AN_units": expected,
            **summarize(rows, metrics_keys, "n_animal_by_AN_units"),
        })

    design_checks = []
    for record in plan_records.values():
        ff = record["first_frame"]
        hp = record["half_period_frames"]
        n = record["N"]
        for gap in (1, 5):
            start = n - 6 - gap
            past_end = n - 3 - gap
            target_start = n - 3
            if start < 2 or past_end - start != 3 or n - target_start != 3 or target_start - past_end != gap:
                raise ValueError(f"Three-cycle design geometry failed for {record['sample_id']}, gap {gap}")
            past_cycles, past_a = contrast_weights(ff, hp, start)
            target_cycles, target_a = contrast_weights(ff, hp, target_start)
            if past_cycles[-1][1] > target_cycles[0][0] or target_cycles[-1][1] > N_FRAMES:
                raise ValueError(f"Past/target frame support overlaps or exceeds trace for {record['sample_id']}, gap {gap}")
            design_checks.append({
                "sample_id": str(record["sample_id"]),
                "AN": int(record["anesthesia"]),
                "gap_cycles": gap,
                "N_complete_cycles": n,
                "past_cycle_indices": [start, past_end],
                "gap_cycle_indices": [past_end, target_start],
                "target_cycle_indices": [target_start, n],
                "past_frame_support": [past_cycles[0][0], past_cycles[-1][1]],
                "target_frame_support": [target_cycles[0][0], target_cycles[-1][1]],
                "past_A_exact": [str(value) for value in past_a],
                "target_A_exact": [str(value) for value in target_a],
                "exact_affine_annihilation": True,
            })

    result = {
        "schema": "toyoshima_projection_identifiability_metadata_diagnostic_v1",
        "status": "METADATA_ONLY_ANALYTIC_DIAGNOSTIC_COMPLETED_NO_SIGNAL_VALUES",
        "scope": {
            "input_signal_arrays_opened": False,
            "new_Y_values_or_predictions_computed": False,
            "cohort_records": 20,
            "cohort_animals": 17,
            "animal_by_AN_units": {"AN0": 11, "AN1": 8},
            "diagnostic_geometries": 40,
            "input_hashes_sha256": {
                "window_plan.json": sha256(PLAN_PATH),
                "metadata_preflight.json": sha256(PREFLIGHT_PATH),
            },
        },
        "assumption": "H(A,B) is a geometry-only covariance under a hypothetical white-isotropic preprojection process and idealized global OLS affine projection Q; it is not neural-noise estimation or attribution.",
        "projection": {
            "N_frames": N_FRAMES,
            "S": N_FRAMES * (N_FRAMES**2 - 1) // 12,
            "window_covariance_formula": "overlap/(nA*nB)-1/N-muA*muB/S",
            "population_R2": "intercept linear prediction under the hypothetical covariance; common positive spherical-direction scale cancels",
            "history_feature_span": "(m,z)=(m,r-m) spans the same linear space as (m,r)",
        },
        "record_rows": output_rows,
        "record_descriptives_by_AN_lag": record_descriptives,
        "animal_by_AN_unit_rows": unit_rows,
        "animal_by_AN_descriptives_by_AN_lag": unit_descriptives,
        "three_cycle_affine_invariance_checks": {
            "records_times_gaps_checked": len(design_checks),
            "cycle_windowing": "past=[N-6-gap,N-3-gap); gap=[N-3-gap,N-3); target=[N-3,N)",
            "minimum_past_start_cycle": min(row["past_cycle_indices"][0] for row in design_checks),
            "all_support_nonoverlapping": True,
            "proof_arithmetic": "exact Fractions from half-integer frame centers",
            "cases": design_checks,
        },
    }
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"projection_diagnostic=completed records={len(plan_records)} geometries={len(output_rows)} animal_by_AN_units={len(unit_rows)} three_cycle_checks={len(design_checks)} minimum_past_start={result['three_cycle_affine_invariance_checks']['minimum_past_start_cycle']}")
    print(f"result={OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

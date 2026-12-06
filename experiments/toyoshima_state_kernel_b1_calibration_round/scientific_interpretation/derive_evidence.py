#!/usr/bin/env python3
"""Derive bounded numerical evidence from the completed synthetic B1 run.

This reads saved task diagnostics one task at a time and, for CAL2 only, the
three named oracle-score arrays needed for the exact score identity. It never
loads stimulus/real-data arrays, refits models, or writes raw score arrays.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments/toyoshima_state_kernel_b1_calibration_round"
DESIGN = ROOT / "experiments/toyoshima_state_kernel_b1_calibration_design"
RUN = ROUND / "runs/full_calibration_001"
VERIFY = ROUND / "verification/verify_20261113T151552Z_f4ffc4d468"
REAL = ROOT / "experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness"
OUTPUT = ROUND / "scientific_interpretation/evidence_summary.json"
PROTOCOL_SHA256 = "8f776874712f5b3ee112a1562bca879c11e2300a6251fd635bc369fe091275dd"
CORE_SHA256 = "398003667c00da3bb0f4e41b5e65494d63edbee1a7caef9b36e725bfe7fa4b94"
RUNNER_SHA256 = "fbfc33720c16d3dbec60bfdb444baec93ae114af7acef3922c2992dfc732c8ae"
ANALYTIC_CAL2_STATE_GAP = 0.43152310867767135
TOL = 2e-10


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def close(a: float, b: float, label: str, tol: float = TOL) -> float:
    error = abs(float(a) - float(b))
    if not math.isfinite(error) or error > tol:
        raise AssertionError(f"{label}: {a!r} != {b!r} (abs error {error})")
    return error


def distribution(values: list[float], planned: int, failures: list[str]) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    if finite.size and not np.isfinite(finite).all():
        raise AssertionError("nonfinite completed replicate value; do not silently drop it")
    if finite.size:
        q025, q25, median, q75, q975 = np.quantile(
            finite, [0.025, 0.25, 0.5, 0.75, 0.975], method="linear"
        )
        sd = float(np.std(finite, ddof=1)) if finite.size > 1 else None
        result: dict[str, Any] = {
            "mean": float(np.mean(finite)),
            "sd": sd,
            "median": float(median),
            "iqr": float(q75 - q25),
            "q025": float(q025),
            "q975": float(q975),
            "sign_counts": {
                "lt_zero": int(np.count_nonzero(finite < 0.0)),
                "gt_zero": int(np.count_nonzero(finite > 0.0)),
                "eq_zero": int(np.count_nonzero(finite == 0.0)),
            },
            "mcse_of_replicate_mean": (sd / math.sqrt(finite.size)) if sd is not None else None,
        }
    else:
        result = {
            "mean": None, "sd": None, "median": None, "iqr": None,
            "q025": None, "q975": None,
            "sign_counts": {"lt_zero": 0, "gt_zero": 0, "eq_zero": 0},
            "mcse_of_replicate_mean": None,
        }
    result.update({
        "planned_R": int(planned),
        "valid_R": int(finite.size),
        "failure_count": int(len(failures)),
        "failure_task_ids": list(failures),
        "complete": finite.size == planned and not failures,
        "spread_is_between_datasets_not_MCSE": True,
    })
    return result


def reconcile_saved_distribution(derived: dict[str, Any], saved: dict[str, Any], label: str) -> float:
    stored = saved["replicate_distribution"]["valid_subset_descriptive_only"]
    mapping = {
        "mean": "mean", "sd": "sd", "median": "median", "iqr": "iqr",
        "q025": "empirical_q025", "q975": "empirical_q975",
    }
    max_error = 0.0
    for field, stored_field in mapping.items():
        error = close(derived[field], stored[stored_field], f"{label}.{field}", tol=5e-12)
        max_error = max(max_error, error)
    if derived["valid_R"] != saved["replicate_distribution"]["valid_denominator"]:
        raise AssertionError(f"{label}: saved valid denominator mismatch")
    if derived["planned_R"] != saved["replicate_distribution"]["planned_denominator"]:
        raise AssertionError(f"{label}: saved planned denominator mismatch")
    return max_error


def new_fit_accumulator() -> dict[str, Any]:
    return {
        "tasks": 0,
        "selected_settings": Counter(),
        "final_calibration_status": Counter(),
        "temperature_grid_boundary": Counter(),
        "calibration_warning": Counter(),
        "candidate_status": Counter(),
        "candidate_temperature_boundary": Counter(),
        "k2_start_status": Counter(),
    }


def add_fit_diagnostics(acc: dict[str, Any], diag: dict[str, Any], head: str) -> None:
    model = diag[f"model_{head}"]
    temperature = float(diag[f"native_temperature_{head}"])
    setting = f"K={int(model['components'])};eta={float(model['eta']):.8g};T={temperature:.17g}"
    acc["selected_settings"][setting] += 1
    acc["tasks"] += 1

    final = diag[f"final_calibration_{head}"]
    acc["final_calibration_status"][str(final.get("status"))] += 1
    acc["temperature_grid_boundary"][str(bool(final.get("temperature_at_grid_boundary"))).lower()] += 1
    warning = final.get("warning")
    acc["calibration_warning"][str(warning)] += 1

    selection = diag[f"inner_selection_{head}"]
    for candidate in selection.get("candidate_audits", []):
        acc["candidate_status"][str(candidate.get("status"))] += 1
        boundary = candidate.get("temperature_boundary")
        if boundary is not None:
            acc["candidate_temperature_boundary"][str(bool(boundary)).lower()] += 1
        for start in candidate.get("start_diagnostics") or []:
            acc["k2_start_status"][str(start.get("status"))] += 1


def finish_fit_accumulator(acc: dict[str, Any]) -> dict[str, Any]:
    starts = dict(sorted(acc["k2_start_status"].items()))
    invalid = {key: value for key, value in starts.items() if "invalid" in key.lower() or "fail" in key.lower()}
    return {
        "completed_tasks_with_diagnostics": int(acc["tasks"]),
        "selected_K_eta_temperature_frequencies": dict(sorted(acc["selected_settings"].items())),
        "final_calibration_status_counts": dict(sorted(acc["final_calibration_status"].items())),
        "final_temperature_at_grid_boundary_counts": dict(sorted(acc["temperature_grid_boundary"].items())),
        "final_calibration_warning_counts": dict(sorted(acc["calibration_warning"].items())),
        "inner_candidate_status_counts": dict(sorted(acc["candidate_status"].items())),
        "candidate_temperature_boundary_counts": dict(sorted(acc["candidate_temperature_boundary"].items())),
        "k2_start_diagnostic_status_counts": starts,
        "k2_start_diagnostic_invalid_or_failure_status_counts": invalid,
        "k2_start_diagnostic_converged_count": int(starts.get("converged", 0)),
        "k2_start_diagnostic_finite_at_iteration_cap_count": int(starts.get("finite_at_iteration_cap", 0)),
    }


def task_path(card: str, record: str, fold: int, k_bracket: str, arm_id: str, replicate: int) -> Path:
    return RUN / "tasks" / card / f"record_{record}_fold_{fold}" / k_bracket / arm_id / f"replicate_{replicate:03d}"


def update_inventory(inventory: Any, relative_path: str, digest: str) -> None:
    inventory.update(relative_path.encode("utf-8"))
    inventory.update(b"\0")
    inventory.update(digest.encode("ascii"))
    inventory.update(b"\n")


def read_task_artifact(path: Path, inventory: Any, counts: Counter[str]) -> tuple[bytes, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    update_inventory(inventory, relative(path), digest)
    counts[path.name] += 1
    return raw, digest


def archive_cycle_equal_oracle_gap(
    archive_path: Path,
    expected_cycles: list[int],
    expected_origin_count: int,
    inventory: Any,
    counts: Counter[str],
) -> float:
    archive_sha = sha256_file(archive_path)
    update_inventory(inventory, relative(archive_path), archive_sha)
    counts[archive_path.name] += 1
    required = {"nll_oracle_composed", "nll_oracle_direct", "origin_cycle_ids"}
    with np.load(archive_path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise AssertionError(f"{archive_path}: missing score arrays {sorted(missing)}")
        comp = np.asarray(archive["nll_oracle_composed"], dtype=np.float64)
        direct = np.asarray(archive["nll_oracle_direct"], dtype=np.float64)
        cycle_ids = np.asarray(archive["origin_cycle_ids"], dtype=np.int64)
    if comp.ndim != 1 or direct.shape != comp.shape or cycle_ids.shape != comp.shape:
        raise AssertionError(f"{archive_path}: oracle score array shapes differ")
    if comp.size != expected_origin_count:
        raise AssertionError(f"{archive_path}: {comp.size} origins != planned {expected_origin_count}")
    if not np.isfinite(comp).all() or not np.isfinite(direct).all():
        raise AssertionError(f"{archive_path}: nonfinite oracle score")
    observed_cycles = sorted(int(value) for value in np.unique(cycle_ids))
    if observed_cycles != expected_cycles:
        raise AssertionError(f"{archive_path}: cycles {observed_cycles} != planned {expected_cycles}")
    cycle_means = []
    for cycle in expected_cycles:
        selected = cycle_ids == cycle
        if not selected.any():
            raise AssertionError(f"{archive_path}: planned cycle {cycle} has no score origins")
        cycle_means.append(float(np.mean(comp[selected] - direct[selected])))
    return float(np.mean(np.asarray(cycle_means, dtype=np.float64)))


def run_card1(protocol: dict[str, Any], saved_summary: dict[str, Any], inventory: Any,
              inventory_counts: Counter[str], fit_acc: dict[str, Any], task_value_digest: Any) -> tuple[dict[str, Any], dict[str, list[float]], int, list[str]]:
    result: dict[str, Any] = {}
    raw_values: dict[str, list[float]] = {}
    seen = 0
    all_failures: list[str] = []
    planned_r = int(saved_summary["R_per_block"])
    for key, saved in sorted(saved_summary["blocks"].items()):
        template, k_bracket = key.split("|")
        record, fold_text = template.split("_")
        fold = int(fold_text)
        arm_id = f"closed_{k_bracket}"
        values: list[float] = []
        excess_comp_values: list[float] = []
        excess_direct_values: list[float] = []
        max_excess_delta_error = 0.0
        failures: list[str] = []
        saved_values = saved["replicate_deltas"]
        if len(saved_values) != planned_r:
            raise AssertionError(f"CAL1 {key}: saved replicate count differs from planned R")
        for replicate in range(planned_r):
            directory = task_path("B1-CAL-1", record, fold, k_bracket, arm_id, replicate)
            status_path = directory / "status.json"
            status_raw, _ = read_task_artifact(status_path, inventory, inventory_counts)
            status = json.loads(status_raw, parse_constant=_reject_constant)
            task = status["task"]
            task_id = task["task_id"]
            if task.get("template") != template or task.get("k_bracket") != k_bracket or int(task.get("replicate")) != replicate:
                raise AssertionError(f"CAL1 task path/task metadata mismatch: {task_id}")
            seen += 1
            task_value_digest.update(f"{task_id}|{status['status']}|".encode())
            if status.get("status") != "completed":
                failures.append(task_id)
                all_failures.append(task_id)
                continue
            diag_path = directory / "models_charts_and_diagnostics.json"
            diag_raw, _ = read_task_artifact(diag_path, inventory, inventory_counts)
            diag = json.loads(diag_raw, parse_constant=_reject_constant)
            delta = float(status["delta_cycle_equal_mean"])
            cycle_summary = diag["cycle_summaries"]
            diag_delta = float(cycle_summary["delta_NLL_comp_minus_direct"]["cycle_equal_mean"])
            excess_comp = float(cycle_summary["excess_oracle_log_score_comp"]["cycle_equal_mean"])
            excess_direct = float(cycle_summary["excess_oracle_log_score_direct"]["cycle_equal_mean"])
            close(delta, diag_delta, f"{task_id}.status_vs_diagnostics_delta", tol=2e-12)
            close(delta, float(saved_values[replicate]), f"{task_id}.saved_summary_delta", tol=2e-12)
            identity_error = close(delta, excess_comp - excess_direct, f"{task_id}.delta_vs_true_excess_difference")
            max_excess_delta_error = max(max_excess_delta_error, identity_error)
            values.append(delta)
            excess_comp_values.append(excess_comp)
            excess_direct_values.append(excess_direct)
            task_value_digest.update(f"{delta:.17g}\n".encode())
            fit_group = f"B1-CAL-1|{template}|{k_bracket}"
            add_fit_diagnostics(fit_acc[fit_group]["state_h"], diag, "state_h")
            add_fit_diagnostics(fit_acc[fit_group]["state_direct_2h"], diag, "state_direct_2h")
        if failures != list(saved.get("failures", [])):
            raise AssertionError(f"CAL1 {key}: saved failure list disagrees with task statuses")
        summary = distribution(values, planned_r, failures)
        summary["saved_summary_max_abs_difference"] = reconcile_saved_distribution(summary, saved, f"CAL1 {key}") if values else None
        summary["saved_complete_R100"] = bool(saved.get("complete_R100"))
        summary["saved_distribution_status"] = saved["replicate_distribution"]["status"]
        result[key] = {
            "template": template,
            "record_id": record,
            "outer_fold": fold,
            "K_bracket": k_bracket,
            "delta_NLL_composed_minus_direct": summary,
            "excess_comp": distribution(excess_comp_values, planned_r, failures),
            "excess_direct": distribution(excess_direct_values, planned_r, failures),
            "max_abs_delta_minus_excess_comp_minus_excess_direct": max_excess_delta_error,
        }
        raw_values[key] = values
    return result, raw_values, seen, all_failures


def run_card2(protocol: dict[str, Any], saved_summary: dict[str, Any], inventory: Any,
              inventory_counts: Counter[str], fit_acc: dict[str, Any], task_value_digest: Any) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]], int, list[str]]:
    result: dict[str, Any] = {}
    raw: dict[str, dict[str, list[float]]] = {}
    seen = 0
    all_failures: list[str] = []
    planned_r = int(saved_summary["R_per_arm"])
    split = protocol["shared_design"]["split_geometry"]
    origin_counts = split["expected_common_origin_counts"]
    for key, saved in sorted(saved_summary["arms"].items()):
        template, k_bracket, lambda_label = key.split("|")
        record, fold_text = template.split("_")
        fold = int(fold_text)
        lambda_value = float(lambda_label.split("=")[1])
        lambda_token = "0" if lambda_value == 0.0 else "0p5"
        arm_id = f"lambda_{lambda_token}_{k_bracket}"
        values: dict[str, list[float]] = {name: [] for name in ("delta", "oracle_gap", "excess_comp", "fitted_comp_gap", "excess_direct")}
        failures: list[str] = []
        saved_values = saved["replicate_deltas"]
        if len(saved_values) != planned_r:
            raise AssertionError(f"CAL2 {key}: saved replicate count differs from planned R")
        cycle_start, cycle_stop = split[f"fold_{fold}"]["final_test_cycles"]
        expected_cycles = list(range(int(cycle_start), int(cycle_stop)))
        expected_count = int(origin_counts[record][f"outer_{fold}"]["test"])
        for replicate in range(planned_r):
            directory = task_path("B1-CAL-2", record, fold, k_bracket, arm_id, replicate)
            status_path = directory / "status.json"
            status_raw, _ = read_task_artifact(status_path, inventory, inventory_counts)
            status = json.loads(status_raw, parse_constant=_reject_constant)
            task = status["task"]
            task_id = task["task_id"]
            if task.get("template") != template or task.get("k_bracket") != k_bracket or int(task.get("replicate")) != replicate:
                raise AssertionError(f"CAL2 task path/task metadata mismatch: {task_id}")
            close(float(task["lambda"]), lambda_value, f"{task_id}.lambda", tol=0.0)
            seen += 1
            task_value_digest.update(f"{task_id}|{status['status']}|".encode())
            if status.get("status") != "completed":
                failures.append(task_id)
                all_failures.append(task_id)
                continue
            diag_path = directory / "models_charts_and_diagnostics.json"
            diag_raw, _ = read_task_artifact(diag_path, inventory, inventory_counts)
            diag = json.loads(diag_raw, parse_constant=_reject_constant)
            cycle_summary = diag["cycle_summaries"]
            delta = float(status["delta_cycle_equal_mean"])
            diag_delta = float(cycle_summary["delta_NLL_comp_minus_direct"]["cycle_equal_mean"])
            excess_comp = float(cycle_summary["excess_oracle_log_score_comp"]["cycle_equal_mean"])
            excess_direct = float(cycle_summary["excess_oracle_log_score_direct"]["cycle_equal_mean"])
            close(delta, diag_delta, f"{task_id}.status_vs_diagnostics_delta", tol=2e-12)
            close(delta, float(saved_values[replicate]), f"{task_id}.saved_summary_delta", tol=2e-12)
            archive_path = directory / "per_origin_scores_and_batch_mc.npz"
            oracle_gap = archive_cycle_equal_oracle_gap(
                archive_path, expected_cycles, expected_count, inventory, inventory_counts
            )
            fitted_comp_gap = excess_comp - oracle_gap
            close(delta, excess_comp - excess_direct, f"{task_id}.delta_vs_excess_difference")
            identity_error = close(delta, oracle_gap + fitted_comp_gap - excess_direct, f"{task_id}.CAL2_score_identity")
            values["delta"].append(delta)
            values["oracle_gap"].append(oracle_gap)
            values["excess_comp"].append(excess_comp)
            values["fitted_comp_gap"].append(fitted_comp_gap)
            values["excess_direct"].append(excess_direct)
            task_value_digest.update(
                f"{delta:.17g}|{oracle_gap:.17g}|{excess_comp:.17g}|{fitted_comp_gap:.17g}|{excess_direct:.17g}|{identity_error:.4g}\n".encode()
            )
            fit_group = f"B1-CAL-2|{template}|{k_bracket}|lambda={lambda_value:g}"
            add_fit_diagnostics(fit_acc[fit_group]["state_h"], diag, "state_h")
            add_fit_diagnostics(fit_acc[fit_group]["state_direct_2h"], diag, "state_direct_2h")
        if failures != list(saved.get("failures", [])):
            raise AssertionError(f"CAL2 {key}: saved failure list disagrees with task statuses")
        arm_summary: dict[str, Any] = {
            "template": template,
            "record_id": record,
            "outer_fold": fold,
            "K_bracket": k_bracket,
            "lambda": lambda_value,
            "planned_R": planned_r,
            "valid_R": len(values["delta"]),
            "failure_count": len(failures),
            "failure_task_ids": failures,
            "complete": len(values["delta"]) == planned_r and not failures,
            "metrics": {},
        }
        if values["delta"]:
            for metric, metric_values in values.items():
                arm_summary["metrics"][metric] = distribution(metric_values, planned_r, failures)
        saved_distribution = saved["replicate_distribution"]
        arm_summary["saved_summary"] = {
            "complete_R100": bool(saved.get("complete_R100")),
            "distribution_status": saved_distribution["status"],
        }
        if values["delta"]:
            arm_summary["saved_summary"]["delta_max_abs_difference"] = reconcile_saved_distribution(
                arm_summary["metrics"]["delta"], saved, f"CAL2 {key}"
            )
        result[key] = arm_summary
        raw[key] = values
    return result, raw, seen, all_failures


def cal2_contrasts(raw: dict[str, dict[str, list[float]]], saved_summary: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
    output: dict[str, Any] = {}
    max_g_error = 0.0
    max_replicate_identity_error = 0.0
    for key, metrics in raw.items():
        if not metrics["delta"]:
            continue
        delta = np.asarray(metrics["delta"], dtype=np.float64)
        reconstructed = (
            np.asarray(metrics["oracle_gap"], dtype=np.float64)
            + np.asarray(metrics["fitted_comp_gap"], dtype=np.float64)
            - np.asarray(metrics["excess_direct"], dtype=np.float64)
        )
        error = float(np.max(np.abs(delta - reconstructed)))
        max_replicate_identity_error = max(max_replicate_identity_error, error)
        if error > TOL:
            raise AssertionError(f"{key}: replicate-level score identity error {error}")
    metric_names = ("oracle_gap", "fitted_comp_gap", "excess_direct", "delta")
    for g_key, saved_g in sorted(saved_summary["predeclared_g_contrasts"].items()):
        template, k_bracket = g_key.split("|")
        key0 = f"{template}|{k_bracket}|lambda=0"
        key5 = f"{template}|{k_bracket}|lambda=0.5"
        arm0, arm5 = raw[key0], raw[key5]
        if len(arm0["delta"]) != 100 or len(arm5["delta"]) != 100:
            output[g_key] = {"status": "not_estimable", "reason": "one or both predeclared arms incomplete"}
            continue
        terms: dict[str, Any] = {}
        for metric in metric_names:
            a0 = np.asarray(arm0[metric], dtype=np.float64)
            a5 = np.asarray(arm5[metric], dtype=np.float64)
            sd0 = float(np.std(a0, ddof=1))
            sd5 = float(np.std(a5, ddof=1))
            diff = float(np.mean(a5) - np.mean(a0))
            mcse = math.sqrt(sd5 * sd5 / a5.size + sd0 * sd0 / a0.size)
            terms[metric] = {
                "lambda_0_mean": float(np.mean(a0)),
                "lambda_0p5_mean": float(np.mean(a5)),
                "contrast_lambda0p5_minus_lambda0": diff,
                "independent_arm_mcse": mcse,
            }
        g = terms["delta"]["contrast_lambda0p5_minus_lambda0"]
        g_mcse = terms["delta"]["independent_arm_mcse"]
        max_g_error = max(max_g_error, close(g, float(saved_g["g"]), f"{g_key}.saved_g", tol=5e-12))
        max_g_error = max(max_g_error, close(g_mcse, float(saved_g["independent_arm_mcse"]), f"{g_key}.saved_g_mcse", tol=5e-12))
        identity_contrast = (
            terms["oracle_gap"]["contrast_lambda0p5_minus_lambda0"]
            + terms["fitted_comp_gap"]["contrast_lambda0p5_minus_lambda0"]
            - terms["excess_direct"]["contrast_lambda0p5_minus_lambda0"]
        )
        identity_error = close(g, identity_contrast, f"{g_key}.contrast_identity")
        terms["identity"] = {
            "delta_contrast_minus_oracle_plus_fit_gap_minus_direct_excess": identity_error,
            "decomposition_sum": identity_contrast,
        }
        terms["oracle_gap"]["difference_from_analytic_state_average_0p43152310867767135"] = (
            terms["oracle_gap"]["contrast_lambda0p5_minus_lambda0"] - ANALYTIC_CAL2_STATE_GAP
        )
        output[g_key] = {
            "status": "estimable",
            "g": g,
            "independent_arm_mcse": g_mcse,
            "saved_g_reconciliation_abs_error": abs(g - float(saved_g["g"])),
            "paired_mcse_used": False,
            "exploratory_descriptive_score_identity_not_causal_attribution": True,
            "terms": terms,
        }
    return output, max_g_error, max_replicate_identity_error


def population_evidence(population: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    checked_cycles = 0
    max_identity_error = 0.0
    max_saved_cycle_error = 0.0
    for template, item in sorted(population["templates"].items()):
        for analysis_name, analysis in sorted(item["analyses"].items()):
            cycle_rows = analysis["test_cycle_results"]
            cycles = sorted(cycle_rows, key=int)
            decomposition = analysis["composed_6D_joint_gaussian_KL_decomposition"]
            per_mean = np.asarray(decomposition["per_origin_mean_kl_component"], dtype=np.float64)
            per_cov = np.asarray(decomposition["per_origin_covariance_kl_component"], dtype=np.float64)
            per_excess = np.asarray(decomposition["per_origin_excess_oracle_nll"], dtype=np.float64)
            expected_count = sum(int(cycle_rows[cycle]["support"]) for cycle in cycles)
            if not (per_mean.size == per_cov.size == per_excess.size == expected_count):
                raise AssertionError(f"{template}/{analysis_name}: saved per-origin arrays do not match cycle supports")
            offset = 0
            cycle_evidence: dict[str, Any] = {}
            comp_mean, comp_cov, comp_excess = [], [], []
            direct_mean, direct_cov, direct_excess = [], [], []
            for cycle in cycles:
                row = cycle_rows[cycle]
                support = int(row["support"])
                end = offset + support
                for values, field, name in (
                    (per_mean[offset:end], "mean_KL_component_comp", "comp mean KL"),
                    (per_cov[offset:end], "covariance_KL_component_comp", "comp covariance KL"),
                    (per_excess[offset:end], "excess_oracle_log_score_comp", "comp excess"),
                ):
                    computed = float(np.mean(values))
                    error = close(computed, float(row[field]), f"{template}/{analysis_name}/cycle{cycle}/{name}")
                    max_saved_cycle_error = max(max_saved_cycle_error, error)
                comp_m = float(row["mean_KL_component_comp"])
                comp_c = float(row["covariance_KL_component_comp"])
                comp_e = float(row["excess_oracle_log_score_comp"])
                direct_m = float(row["mean_KL_component_direct"])
                direct_c = float(row["covariance_KL_component_direct"])
                direct_e = float(row["excess_oracle_log_score_direct"])
                max_identity_error = max(max_identity_error, close(comp_m + comp_c, comp_e, f"{template}/{analysis_name}/cycle{cycle}/comp_KL_identity"))
                max_identity_error = max(max_identity_error, close(direct_m + direct_c, direct_e, f"{template}/{analysis_name}/cycle{cycle}/direct_KL_identity"))
                cycle_evidence[cycle] = {
                    "support": support,
                    "delta_NLL_composed_minus_direct": float(row["delta_NLL_comp_minus_direct"]),
                    "true_excess_composed": comp_e,
                    "true_excess_direct": direct_e,
                    "exact_joint_6D_composed_mean_KL": comp_m,
                    "exact_joint_6D_composed_covariance_KL": comp_c,
                    "exact_joint_6D_direct_mean_KL": direct_m,
                    "exact_joint_6D_direct_covariance_KL": direct_c,
                }
                comp_mean.append(comp_m)
                comp_cov.append(comp_c)
                comp_excess.append(comp_e)
                direct_mean.append(direct_m)
                direct_cov.append(direct_c)
                direct_excess.append(direct_e)
                offset = end
                checked_cycles += 1
            equal = lambda values: float(np.mean(np.asarray(values, dtype=np.float64)))
            stored_equal = analysis["cycle_equal_summary"]
            metrics = {
                "delta_NLL_composed_minus_direct": equal([cycle_evidence[c]["delta_NLL_composed_minus_direct"] for c in cycles]),
                "true_excess_composed": equal(comp_excess),
                "true_excess_direct": equal(direct_excess),
                "exact_joint_6D_composed_mean_KL": equal(comp_mean),
                "exact_joint_6D_composed_covariance_KL": equal(comp_cov),
                "exact_joint_6D_direct_mean_KL": equal(direct_mean),
                "exact_joint_6D_direct_covariance_KL": equal(direct_cov),
            }
            for metric, stored_key in (
                ("delta_NLL_composed_minus_direct", "delta_NLL_comp_minus_direct"),
                ("true_excess_composed", "excess_oracle_log_score_comp"),
                ("true_excess_direct", "excess_oracle_log_score_direct"),
                ("exact_joint_6D_composed_mean_KL", "mean_KL_component_comp"),
                ("exact_joint_6D_composed_covariance_KL", "covariance_KL_component_comp"),
                ("exact_joint_6D_direct_mean_KL", "mean_KL_component_direct"),
                ("exact_joint_6D_direct_covariance_KL", "covariance_KL_component_direct"),
            ):
                error = close(metrics[metric], float(stored_equal[stored_key]["cycle_equal_mean"]), f"{template}/{analysis_name}/{metric}_cycle_equal")
                max_saved_cycle_error = max(max_saved_cycle_error, error)
            max_identity_error = max(max_identity_error, close(metrics["exact_joint_6D_composed_mean_KL"] + metrics["exact_joint_6D_composed_covariance_KL"], metrics["true_excess_composed"], f"{template}/{analysis_name}/composed_cycle_equal_KL_identity"))
            max_identity_error = max(max_identity_error, close(metrics["exact_joint_6D_direct_mean_KL"] + metrics["exact_joint_6D_direct_covariance_KL"], metrics["true_excess_direct"], f"{template}/{analysis_name}/direct_cycle_equal_KL_identity"))
            rows.append({
                "template": template,
                "record_id": str(item["record_id"]),
                "outer_fold": int(item["outer_fold"]),
                "analysis": analysis_name,
                "population_fit": "fixed K1 eta=0.05; deterministic population moments; not finite K1/K2 selection",
                "temperature_state_h": float(analysis["temperature_state_h"]),
                "temperature_state_direct_2h": float(analysis["temperature_state_direct_2h"]),
                "metrics_cycle_equal": metrics,
                "test_cycles": cycle_evidence,
                "saved_joint_decomposition_max_abs_excess_identity_error": float(decomposition["max_abs_excess_identity_error"]),
                "saved_joint_decomposition_max_abs_nll_identity_error": float(decomposition["max_abs_nll_identity_error"]),
            })
    checks = {
        "template_count": len(population["templates"]),
        "analysis_count": len(rows),
        "cycle_rows_checked_against_saved_per_origin_arrays": checked_cycles,
        "max_abs_joint_mean_plus_covariance_minus_true_excess": max_identity_error,
        "max_abs_derived_vs_saved_population_cycle_summary": max_saved_cycle_error,
        "joint_KL_identity_checked_per_cycle_and_cycle_equal_for_both_laws": True,
    }
    if checks["template_count"] != 4 or checks["analysis_count"] != 8:
        raise AssertionError("population analysis should have 4 templates × 2 temperature analyses")
    return rows, checks
def finite_population_comparison(cal1_groups: dict[str, Any], population_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    population_by_key = {(row["template"], row["analysis"]): row for row in population_rows}
    comparisons: list[dict[str, Any]] = []
    for template in ("4_1", "4_2", "6_1", "6_2"):
        for k_bracket in ("K_I", "K_AR095"):
            finite = cal1_groups[f"{template}|{k_bracket}"]["delta_NLL_composed_minus_direct"]
            for analysis in ("population_K1_eta_005_T1", "population_K1_eta_005_T_grid"):
                population = population_by_key[(template, analysis)]
                population_mean = float(population["metrics_cycle_equal"]["delta_NLL_composed_minus_direct"])
                comparisons.append({
                    "template": template,
                    "K_bracket": k_bracket,
                    "finite_CAL1_replicate_mean": float(finite["mean"]),
                    "finite_CAL1_replicate_MCSE": float(finite["mcse_of_replicate_mean"]),
                    "finite_CAL1_between_dataset_sd": float(finite["sd"]),
                    "population_analysis": analysis,
                    "population_fixed_K1_eta005_delta_NLL": population_mean,
                    "finite_mean_minus_population_mean_descriptive": float(finite["mean"] - population_mean),
                })
    if len(comparisons) != 16:
        raise AssertionError("finite/population descriptive comparison must contain 4 templates × 2 K brackets × 2 temperatures")
    return comparisons




def real_bridge(cal1_groups: dict[str, Any], old_results_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    folds: list[dict[str, Any]] = []
    real_root = REAL
    for record in ("4", "6"):
        for fold in (1, 2):
            path = real_root / f"record_{record}_outer_{fold}_summary.json"
            summary = load_json(path)
            pair = summary["paired_risk_differences"]
            nll = pair["state_composed_2h-minus-state_direct_2h:NLL"]
            es = pair["state_composed_2h-minus-state_direct_2h:ES"]
            if nll["status"] != "ok" or es["status"] != "ok":
                raise AssertionError(f"saved real fold comparison is not complete: {path}")
            nll_by_cycle = {str(c): float(v["value"]) for c, v in sorted(nll["cycles"].items(), key=lambda row: int(row[0]))}
            es_by_cycle = {str(c): float(v["value"]) for c, v in sorted(es["cycles"].items(), key=lambda row: int(row[0]))}
            nll_mean = float(np.mean(np.asarray(list(nll_by_cycle.values()), dtype=np.float64)))
            es_mean = float(np.mean(np.asarray(list(es_by_cycle.values()), dtype=np.float64)))
            close(nll_mean, float(nll["cycle_equal_mean"]), f"real record{record}/fold{fold} NLL cycle mean")
            close(es_mean, float(es["cycle_equal_mean"]), f"real record{record}/fold{fold} ES cycle mean")
            template = f"{record}_{fold}"
            envelopes = []
            for k_bracket in ("K_I", "K_AR095"):
                key = f"{template}|{k_bracket}"
                synthetic = cal1_groups[key]["delta_NLL_composed_minus_direct"]
                lo, hi = float(synthetic["q025"]), float(synthetic["q975"])
                envelopes.append({
                    "K_bracket": k_bracket,
                    "synthetic_CAL1_q025": lo,
                    "synthetic_CAL1_q975": hi,
                    "real_fold_cycle_equal_mean_inside_simulated_95pct_quantile_interval_descriptively": lo <= nll_mean <= hi,
                    "comparison_scope": "descriptive only; not a p-value, classifier, or closure test",
                })
            folds.append({
                "record_id": record,
                "outer_fold": fold,
                "primary_real_delta_NLL_composed_minus_direct": {
                    "cycle_values": nll_by_cycle,
                    "cycle_equal_mean": nll_mean,
                    "cycle_equal_median": float(nll["cycle_median"]),
                    "sign_counts": nll["sign_counts"],
                    "planned_cycle_count": int(nll["planned_cycle_count"]),
                },
                "real_delta_ES_composed_minus_direct_metadata_only": {
                    "cycle_values": es_by_cycle,
                    "cycle_equal_mean": es_mean,
                    "cycle_equal_median": float(es["cycle_median"]),
                    "sign_counts": es["sign_counts"],
                    "planned_cycle_count": int(es["planned_cycle_count"]),
                },
                "matched_CAL1_envelope_comparison": envelopes,
                "source_path": relative(path),
                "source_sha256": sha256_file(path),
            })
    history_key = "state_plus_Y_GMM_direct_2h-minus-fullY_GMM_direct_2h:NLL"
    history = {}
    for record in ("4", "6"):
        path = real_root / f"record_{record}_summary.json"
        summary = load_json(path)
        metric = summary["paired_risk_across_folds"][history_key]
        history[record] = {
            "definition": "state_plus_Y_GMM_direct_2h minus fullY_GMM_direct_2h; signed NLL difference, saved record-level cycle-equal mean",
            "cycle_equal_mean": float(metric["cycle_equal_mean"]),
            "cycle_median": float(metric["cycle_median"]),
            "cycle_values": {str(c): float(v) for c, v in sorted(metric["cycle_values"].items(), key=lambda row: int(row[0]))},
            "sign_counts": metric["sign_counts"],
            "status": metric["status"],
            "source_path": relative(path),
            "source_sha256": sha256_file(path),
        }
    evidence = {
        "scope": "READ-ONLY real-B1 bridge; saved summaries only; no real arrays, Y decode, refit, or score replay",
        "primary_delta_definition": "state_composed_2h minus state_direct_2h; per outer fold and cycle, not pooled across folds",
        "folds": folds,
        "saved_history_ablation": history,
        "history_ablation_direction_note": "The saved record means are positive for state_plus_Y minus fullY; this extraction does not claim history helps.",
        "fold_overlap_note": "Outer folds share training/calibration data; they are not independent animal replicates.",
        "old_results_document_path": relative(old_results_path),
        "old_results_document_sha256": sha256_file(old_results_path),
    }
    return evidence, folds


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"create-only output already exists: {relative(OUTPUT)}")
    protocol_path = DESIGN / "protocol.json"
    manifest_path = RUN / "manifest.json"
    progress_path = RUN / "progress.json"
    cal1_path = RUN / "B1-CAL-1_block_replicate_distributions.json"
    cal2_path = RUN / "B1-CAL-2_arm_replicate_distributions_and_g.json"
    population_path = VERIFY / "population_analysis.json"
    core_path = ROUND / "calibration_core.py"
    runner_path = ROUND / "runner.py"
    old_results_path = ROOT / "experiments/toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md"

    manifest = load_json(manifest_path)
    progress = load_json(progress_path)
    protocol_sha = sha256_file(protocol_path)
    core_sha = sha256_file(core_path)
    runner_sha = sha256_file(runner_path)
    if protocol_sha != PROTOCOL_SHA256 or manifest.get("design_protocol_sha256") != PROTOCOL_SHA256:
        raise AssertionError("frozen protocol SHA does not match the approved completed run")
    if core_sha != CORE_SHA256 or runner_sha != RUNNER_SHA256:
        raise AssertionError("current core/runner source does not match the approved run source SHA")
    if manifest.get("run_id") != "full_calibration_001" or manifest.get("status") != "completed":
        raise AssertionError("unexpected run identity/status")
    if progress.get("status") != "completed" or int(progress.get("planned_task_count", -1)) != 2400:
        raise AssertionError("run progress is not the expected completed 2400-task plan")
    if int(manifest.get("succeeded_task_count", -1)) != 2400 or int(manifest.get("failed_task_count", -1)) != 0:
        raise AssertionError("completed run manifest task counts do not reconcile")
    if manifest.get("neural_payload_decoded") is not False or manifest.get("stored_stimulus_values_loaded") is not True:
        raise AssertionError("run provenance does not match synthetic-only source handling")

    cal1_saved = load_json(cal1_path)
    cal2_saved = load_json(cal2_path)
    population_saved = load_json(population_path)
    if cal1_saved.get("R_per_block") != 100 or cal2_saved.get("R_per_arm") != 100:
        raise AssertionError("saved summaries do not contain the frozen R=100 plan")
    if population_saved.get("status") != "passed" or population_saved.get("neural_payload_decoded") is not False:
        raise AssertionError("saved deterministic population analysis provenance/status mismatch")

    inventory = hashlib.sha256()
    task_value_digest = hashlib.sha256()
    inventory_counts: Counter[str] = Counter()
    fit_acc: dict[str, dict[str, Any]] = {}
    for card, summary, label in (("B1-CAL-1", cal1_saved, "blocks"), ("B1-CAL-2", cal2_saved, "arms")):
        for key in summary[label]:
            pieces = key.split("|")
            group_key = f"{card}|{pieces[0]}|{pieces[1]}" + (f"|{pieces[2]}" if card == "B1-CAL-2" else "")
            fit_acc[group_key] = {"state_h": new_fit_accumulator(), "state_direct_2h": new_fit_accumulator()}

    cal1, cal1_raw, cal1_seen, cal1_failures = run_card1(
        protocol=load_json(protocol_path), saved_summary=cal1_saved, inventory=inventory,
        inventory_counts=inventory_counts, fit_acc=fit_acc, task_value_digest=task_value_digest,
    )
    cal2, cal2_raw, cal2_seen, cal2_failures = run_card2(
        protocol=load_json(protocol_path), saved_summary=cal2_saved, inventory=inventory,
        inventory_counts=inventory_counts, fit_acc=fit_acc, task_value_digest=task_value_digest,
    )
    task_count = cal1_seen + cal2_seen
    if task_count != 2400 or cal1_seen != 800 or cal2_seen != 1600:
        raise AssertionError(f"task plan mismatch: total={task_count}, CAL1={cal1_seen}, CAL2={cal2_seen}")
    if not (len(cal1) == 8 and len(cal2) == 16):
        raise AssertionError("distribution group counts do not match the frozen design")
    cal2_g, max_g_error, max_cal2_replicate_identity_error = cal2_contrasts(cal2_raw, cal2_saved)
    population_rows, population_checks = population_evidence(population_saved)
    finite_population_comparisons = finite_population_comparison(cal1, population_rows)
    old_results_path = ROOT / "experiments/toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md"
    real, _ = real_bridge(cal1, old_results_path)

    source_paths = [
        ("frozen_protocol", protocol_path),
        ("run_manifest", manifest_path),
        ("run_progress", progress_path),
        ("CAL1_saved_block_summaries", cal1_path),
        ("CAL2_saved_arm_and_g_summaries", cal2_path),
        ("deterministic_population_analysis", population_path),
        ("calibration_core_used_to_confirm_population_cycle_order", core_path),
        ("runner_source_bound_to_completed_run", runner_path),
        ("old_real_results_document", old_results_path),
    ]
    for record in ("4", "6"):
        source_paths.append((f"old_record_{record}_summary", REAL / f"record_{record}_summary.json"))
        for fold in (1, 2):
            source_paths.append((f"old_real_record_{record}_outer_{fold}_summary", REAL / f"record_{record}_outer_{fold}_summary.json"))
    sources = [{"role": role, "path": relative(path), "sha256": sha256_file(path)} for role, path in source_paths]
    source_by_role = {entry["role"]: entry["sha256"] for entry in sources}
    if source_by_role["frozen_protocol"] != PROTOCOL_SHA256:
        raise AssertionError("source catalog protocol hash mismatch")

    output = {
        "schema": "toyoshima_b1_calibration_numeric_evidence_v1",
        "scope": "Numerical evidence extraction only; no claim selection, refitting, rescoring, or new simulation.",
        "run": {
            "run_id": manifest["run_id"],
            "status": manifest["status"],
            "planned_tasks": int(progress["planned_task_count"]),
            "succeeded_tasks": int(manifest["succeeded_task_count"]),
            "failed_tasks": int(manifest["failed_task_count"]),
            "CAL1_tasks_streamed": cal1_seen,
            "CAL2_tasks_streamed": cal2_seen,
            "CAL1_groups": len(cal1),
            "CAL2_arms": len(cal2),
            "R_per_block_or_arm": 100,
            "frames_per_dataset": int(manifest["frames_per_dataset"]),
            "neural_payload_decoded": False,
            "stored_stimulus_values_loaded_by_original_run": True,
            "failed_task_ids": cal1_failures + cal2_failures,
        },
        "source_provenance": {
            "frozen_protocol_sha256": protocol_sha,
            "approved_calibration_core_sha256": core_sha,
            "approved_runner_sha256": runner_sha,
            "authorization_sha256": manifest["authorization_sha256"],
            "preflight_sha256": manifest["preflight_sha256"],
            "phase1_verification_sha256": manifest["phase1_verification_sha256"],
            "files": sources,
            "streamed_task_artifact_inventory": {
                "run_root": relative(RUN),
                "sha256_of_deterministically_streamed_read_path_and_file_sha256_pairs": inventory.hexdigest(),
                "status_json_count": int(inventory_counts["status.json"]),
                "diagnostic_json_count": int(inventory_counts["models_charts_and_diagnostics.json"]),
                "CAL2_score_npz_count": int(inventory_counts["per_origin_scores_and_batch_mc.npz"]),
                "score_npz_arrays_read": ["nll_oracle_composed", "nll_oracle_direct", "origin_cycle_ids"],
                "no_CAL1_npz_arrays_read": True,
                "no_real_npz_or_stimulus_npy_read": True,
            },
            "streamed_derived_task_values_sha256": task_value_digest.hexdigest(),
            "analysis_script_sha256": sha256_file(Path(__file__).resolve()),
            "analysis_output_path": relative(OUTPUT),
        },
        "CAL1": {
            "estimand": "Per-replicate cycle-equal delta NLL = fitted composed minus fitted direct; blocks remain separate by record/fold and K bracket.",
            "excess_definition": "excess_comp/excess_direct are saved per-replicate cycle-equal fitted-law NLL minus its true-DGM oracle NLL; values are not clipped.",
            "blocks": cal1,
            "interpretation_note": "Replicate SD/quantiles describe between-dataset spread; MCSE is SD/sqrt(R). Sign counts are descriptive, not classifier accuracy or significance tests.",
        },
        "CAL2": {
            "estimand": "Per-replicate cycle-equal delta NLL = fitted composed minus fitted direct; arms remain separate by record/fold, K bracket, and lambda.",
            "arms": cal2,
            "predeclared_g_contrasts": cal2_g,
            "score_identity": {
                "definitions": {
                    "O_R": "cycle-equal mean of projected-composition oracle NLL minus true direct-oracle NLL, derived from the three named saved arrays",
                    "E_C": "saved cycle-equal fitted-composed NLL minus true DGM NLL",
                    "B_C": "E_C - O_R; fitted composed minus projected oracle sampled-score gap, not a generic KL",
                    "E_D": "saved cycle-equal fitted-direct NLL minus true DGM NLL",
                    "identity": "delta_R = O_R + B_C - E_D",
                },
                "analytic_state_averaged_lambda0p5_minus_lambda0_oracle_gap": ANALYTIC_CAL2_STATE_GAP,
                "contrast_mcse": "independent-arm sqrt(s_lambda0p5^2/R + s_lambda0^2/R); no paired MCSE",
                "scope": "Exploratory descriptive score identity, not causal attribution or an additive bias-variance decomposition.",
                "max_abs_saved_g_or_mcse_reconciliation_error": max_g_error,
                "max_abs_CAL2_replicate_score_identity_error": max_cal2_replicate_identity_error,
            },
        },
        "deterministic_population_K1_eta005": {
            "template_count": population_checks["template_count"],
            "analyses": population_rows,
            "finite_vs_population_descriptive_comparison": finite_population_comparisons,
            "finite_vs_population_comparison_note": "Descriptive comparison only: finite CAL1 reselects K/eta/temperature over replicated data, whereas these exact population rows fix K1 eta=.05 at T=1 or expected native T; the difference is not an additive bias-variance decomposition.",
            "scope_note": "Four record-fold plug-in templates, once each per T analysis; fixed eta=.05 K1 population moments, not finite K1/K2 selection. No additive bias-variance interpretation.",
        },
        "fit_diagnostics_by_arm_and_head": {
            "groups": {
                key: {head: finish_fit_accumulator(acc) for head, acc in heads.items()}
                for key, heads in sorted(fit_acc.items())
            },
            "interpretation_note": "Counts are literal saved candidate/start/final-calibration statuses. Zero failed tasks does not imply every EM start converged or the fitted distribution is calibrated.",
        },
        "read_only_real_B1_bridge": real,
        "checks": {
            "run_manifest_progress_reconciled": True,
            "all_task_artifacts_streamed_one_task_at_a_time": True,
            "CAL1_saved_replicate_distributions_reconciled": True,
            "CAL1_delta_equals_excess_comp_minus_excess_direct_per_replicate": max(
                block["max_abs_delta_minus_excess_comp_minus_excess_direct"] for block in cal1.values()
            ) <= TOL,
            "max_abs_CAL1_delta_minus_excess_difference": max(
                block["max_abs_delta_minus_excess_comp_minus_excess_direct"] for block in cal1.values()
            ),
            "CAL2_saved_replicate_distributions_reconciled": True,
            "all_8_predeclared_g_and_independent_MCSE_reconciled": len(cal2_g) == 8 and max_g_error <= 5e-12,
            "CAL2_delta_equals_oracle_gap_plus_fitted_composed_gap_minus_direct_excess_per_replicate": max_cal2_replicate_identity_error <= TOL,
            "population_joint_6D_KL_decomposition_reconciled_per_cycle_and_cycle_equal": True,
            "finite_CAL1_vs_fixed_population_comparison_rows": len(finite_population_comparisons) == 16,
            "real_fold_cycle_means_reconciled_to_saved_summary": len(real["folds"]) == 4,
            "no_real_arrays_or_neural_Y_decoded": True,
            "max_population_joint_KL_identity_abs_error": population_checks["max_abs_joint_mean_plus_covariance_minus_true_excess"],
            "max_population_cycle_output_reconciliation_abs_error": population_checks["max_abs_derived_vs_saved_population_cycle_summary"],
        },
        "limits": [
            "Four record-fold parameter plug-ins are a conditional synthetic null family, not biological sample N=4; the noiseless rank-3 observer and fixed nominal input do not represent all real calcium observation uncertainty.",
            "Within-simulation empirical quantiles are descriptive envelopes, not formal null tests; inside does not establish closure and outside does not prove non-closure.",
            "Source-parameter uncertainty is not modeled. Real outer folds overlap in training/calibration and do not provide independent animals.",
            "No absolute NLLs are pooled across independently fitted stage charts; no frame/cycle-level p-values, bootstrap, post-hoc threshold, or cross-arm ES/ED comparison is produced.",
            "Finite excess values are retained even when negative; no failed replicate is hidden or deleted.",
        ],
    }
    encoded = json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUTPUT, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)
    print(json.dumps({
        "status": "passed",
        "output": relative(OUTPUT),
        "output_sha256": hashlib.sha256(encoded).hexdigest(),
        "tasks_streamed": task_count,
        "CAL1_blocks": len(cal1),
        "CAL2_arms": len(cal2),
        "g_contrasts_reconciled": len(cal2_g),
        "population_analyses": len(population_rows),
        "real_fold_summaries": len(real["folds"]),
        "task_artifact_hash_inventory": inventory.hexdigest(),
        "population_max_KL_identity_error": population_checks["max_abs_joint_mean_plus_covariance_minus_true_excess"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

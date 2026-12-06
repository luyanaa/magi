"""Bounded verifier and full sequential production runner for B1 synthetic calibration."""
from __future__ import annotations

# The preflight selected one dataset worker and one BLAS thread. Set these before
# importing NumPy/SciPy so the execution topology is effective, not descriptive.
import os
for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

import calibration_core as core


class RunnerFailure(RuntimeError):
    def __init__(self, message: str, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _strict_json(path: Path) -> Any:
    return core.load_json(path)


def _write_json(path: Path, value: Any, *, create_only: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    temporary = path.with_name(path.name + ".tmp")
    if create_only and (path.exists() or temporary.exists()):
        raise RunnerFailure(f"create-only artifact already exists: {path}", "artifact_collision")
    temporary.write_bytes(raw)
    temporary.replace(path)


def _write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RunnerFailure(f"create-only score archive already exists: {path}", "artifact_collision")
    temporary = path.with_name(path.name + ".tmp.npz")
    if temporary.exists():
        raise RunnerFailure(f"temporary score archive already exists: {temporary}", "artifact_collision")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _validate_run_id(run_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
        raise RunnerFailure("run_id must be 1-80 safe ASCII letters, digits, dot, underscore, or hyphen", "invalid_run_id")
    return run_id


def _runtime_versions() -> dict[str, str]:
    import scipy
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}


def _load_verified_context(
    authorization_sha256: str | None = None,
    preflight_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, core.Template], dict[str, np.ndarray]]:
    protocol = _strict_json(core.PROTOCOL_PATH)
    authorization = _strict_json(core.AUTHORIZATION_PATH)
    preflight = _strict_json(core.PREFLIGHT_PATH)
    sources = core.verify_pinned_sources(protocol, authorization, preflight, authorization_sha256, preflight_sha256)
    templates = core.load_templates(protocol)
    support = core.support_receipt(protocol)
    stimuli = core.load_stored_stimuli(sources)
    return protocol, {"sources": sources, "support": support}, templates, stimuli


def _verification_command() -> dict[str, Any]:
    protocol, receipts, templates, stimuli = _load_verified_context()
    oracle = core.oracle_receipt(protocol, templates)
    population = core.population_analysis(protocol, templates, stimuli)
    if oracle.get("status") != "passed" or population.get("status") != "passed":
        raise RunnerFailure("one or more deterministic mathematical gates failed", "verification_gate_failure")
    verification_dir = core.ROUND_ROOT / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_suffix = core.sha256_bytes(f"{now}|{os.getpid()}|{receipts['sources']['authorization_sha256']}".encode("utf-8"))[:10]
    verify_id = f"verify_{stamp}_{run_suffix}"
    artifact_dir = verification_dir / verify_id
    artifact_dir.mkdir(parents=False, exist_ok=False)
    population_path = artifact_dir / "population_analysis.json"
    _write_json(population_path, population, create_only=True)
    template_path = artifact_dir / "template_extraction.json"
    _write_json(template_path, {label: core.serialize_template(template) for label, template in templates.items()}, create_only=True)
    fixture_receipt = _run_verification_fixtures(verify_id, protocol, templates, stimuli)
    if fixture_receipt["status"] != "passed":
        raise RunnerFailure("one or more NONPRODUCTION INTEGRATION FIXTURE paths failed", "verification_fixture_failure")
    receipt = {
        "schema": "toyoshima_b1_calibration_phase1_verification_v1",
        "verification_id": verify_id,
        "status": "passed",
        "created_utc": now,
        "source_checks": receipts["sources"],
        "support_checks": receipts["support"],
        "data_boundary_evidence": {
            "status": "bounded",
            "numeric_external_payloads_loaded": [
                {record_id: {key: value for key, value in identity.items() if key in ("path", "sha256", "bytes")}}
                for record_id, identity in receipts["sources"]["stimulus_headers_and_identities"].items()
            ],
            "neural_payload_decoded": False,
            "population_analysis_materialized_synthetic_Y": False,
            "finite_fixture_materialized_synthetic_Y_in_memory": True,
            "finite_fixture_synthetic_Y_persisted": False,
            "only_production_Y_source": "newly generated latent state passed through the pinned noiseless synthetic observer",
            "no_old_readiness_or_real_array_loader_used": True,
        },
        "oracle_checks": oracle,
        "population_analysis": {
            "status": population["status"],
            "artifact": str(population_path.relative_to(core.ROOT)),
            "sha256": core.sha256_file(population_path),
            "template_count": population["template_count"],
            "uses_exact_expected_state_moments": True,
            "pca_fit_frame_span": "[cycle_edges[0], cycle_edges[final_fit_stop_cycle])",
        },
        "template_extraction_artifact": {
            "path": str(template_path.relative_to(core.ROOT)),
            "sha256": core.sha256_file(template_path),
        },
        "verification_fixtures": {
            "status": fixture_receipt["status"],
            "artifact": str(fixture_receipt["path"].relative_to(core.ROOT)),
            "sha256": fixture_receipt["sha256"],
            "fit_count": fixture_receipt["fixture_fit_count"],
            "production_task_count_unchanged": fixture_receipt["production_task_count_unchanged"],
        },
        "execution_boundary": {
            "production_training_started": False,
            "production_finite_dataset_fits_run": 0,
            "nonproduction_verification_fixture_fits_run": fixture_receipt["fixture_fit_count"],
            "full_grid_fits_run": 0,
            "synthetic_Y_materialized_in_memory_only_for_two_verification_fixtures": True,
            "synthetic_Y_persisted": False,
            "raw_forecast_draws_persisted": False,
            "stored_stimulus_values_loaded_for_deterministic_population_analysis": True,
            "neural_payload_decoded": False,
            "old_real_data_retraining_or_replay": False,
            "production_R_reduced": False,
        },
        "planned_production": {
            "B1-CAL-1_complete_datasets": 800,
            "B1-CAL-2_complete_datasets": 1600,
            "total_complete_datasets": 2400,
            "frames_per_dataset": core.N_FRAMES,
            "replicates_per_block_arm": core.R_REPLICATES,
            "fit_heads": ["state_h", "state_direct_2h"],
            "native_temperature_count": len(core.TEMPERATURES),
            "forecast_draws_per_origin_per_law": 128,
        },
        "implementation_source_sha256": {
            "calibration_core.py": core.sha256_file(core.ROUND_ROOT / "calibration_core.py"),
            "runner.py": core.sha256_file(Path(__file__).resolve()),
        },
        "runtime_versions": _runtime_versions(),
        "authorization_sha256": receipts["sources"]["authorization_sha256"],
        "preflight_sha256": receipts["sources"]["preflight_sha256"],
        "design_protocol_sha256": receipts["sources"]["design_protocol_sha256"],
        "preflight_snapshot_persisted": False,
        "full_resource_fingerprint_persisted": False,
    }
    receipt_path = artifact_dir / "verification.json"
    _write_json(receipt_path, receipt, create_only=True)
    receipt["receipt_path"] = str(receipt_path.relative_to(core.ROOT))
    receipt["receipt_sha256"] = core.sha256_file(receipt_path)
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))
    return receipt


def _verify_receipt_for_execution(path: Path, expected_sha256: str, sources: Mapping[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise RunnerFailure("phase-1 verification receipt is missing", "verification_receipt_missing")
    observed = core.sha256_file(path)
    if observed != expected_sha256:
        raise RunnerFailure("phase-1 verification receipt SHA differs from explicit CLI binding", "verification_hash_mismatch")
    payload = _strict_json(path)
    if payload.get("schema") != "toyoshima_b1_calibration_phase1_verification_v1" or payload.get("status") != "passed":
        raise RunnerFailure("phase-1 verification receipt is not a passed calibration proof", "verification_gate_failure")
    for key in ("authorization_sha256", "preflight_sha256", "design_protocol_sha256"):
        source_key = {"authorization_sha256": "authorization_sha256", "preflight_sha256": "preflight_sha256", "design_protocol_sha256": "design_protocol_sha256"}[key]
        if payload.get(key) != sources.get(source_key):
            raise RunnerFailure(f"phase-1 receipt source binding mismatch for {key}", "verification_binding_mismatch")
    expected_implementation = {
        "calibration_core.py": core.sha256_file(core.ROUND_ROOT / "calibration_core.py"),
        "runner.py": core.sha256_file(Path(__file__).resolve()),
    }
    if payload.get("implementation_source_sha256") != expected_implementation:
        raise RunnerFailure("phase-1 receipt implementation source hashes are stale", "verification_binding_mismatch")
    if (payload.get("oracle_checks", {}).get("status") != "passed"
            or payload.get("population_analysis", {}).get("status") != "passed"
            or payload.get("verification_fixtures", {}).get("status") != "passed"
            or payload.get("verification_fixtures", {}).get("fit_count") != 2
            or payload.get("execution_boundary", {}).get("production_training_started") is not False
            or payload.get("execution_boundary", {}).get("production_finite_dataset_fits_run") != 0
            or payload.get("execution_boundary", {}).get("nonproduction_verification_fixture_fits_run") != 2
            or payload.get("execution_boundary", {}).get("full_grid_fits_run") != 0
            or payload.get("planned_production", {}).get("total_complete_datasets") != 2400):
        raise RunnerFailure("phase-1 receipt does not demonstrate deterministic checks plus both full finite verification fixtures", "verification_gate_failure")
    for field, path_key in (
        ("population_analysis", "artifact"),
        ("template_extraction_artifact", "path"),
        ("verification_fixtures", "artifact"),
    ):
        artifact = payload.get(field, {})
        artifact_path = (core.ROOT / str(artifact.get(path_key, ""))).resolve()
        try:
            artifact_path.relative_to(core.ROOT.resolve())
        except ValueError as error:
            raise RunnerFailure(f"phase-1 {field} artifact escapes the project root", "verification_binding_mismatch") from error
        if (not artifact_path.is_file()
                or core.sha256_file(artifact_path) != artifact.get("sha256")):
            raise RunnerFailure(f"phase-1 {field} artifact hash mismatch", "verification_binding_mismatch")
    return payload


def _planned_tasks(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    template_order = [("6", 1), ("6", 2), ("4", 1), ("4", 2)]
    brackets = (("K_I", "I_29"), ("K_AR095", "AR095_29"))
    for record_id, fold in template_order:
        label = core.template_label(record_id, fold)
        for bracket, _bracket_label in brackets:
            arm_id = "closed_K_I" if bracket == "K_I" else "closed_K_AR095"
            for replicate in range(core.R_REPLICATES):
                task_id = f"CAL1__record{record_id}_fold{fold}__{bracket}__rep{replicate:03d}"
                tasks.append({
                    "task_id": task_id, "card_id": "B1-CAL-1", "template": label,
                    "record_id": record_id, "outer_fold": fold, "k_bracket": bracket,
                    "lambda": None, "arm_id": arm_id, "replicate": replicate,
                })
    for record_id, fold in template_order:
        label = core.template_label(record_id, fold)
        for bracket, _bracket_label in brackets:
            for lambda_value, arm_prefix in ((0.0, "lambda_0"), (0.5, "lambda_0p5")):
                arm_id = f"{arm_prefix}_{'K_I' if bracket == 'K_I' else 'K_AR095'}"
                for replicate in range(core.R_REPLICATES):
                    lambda_tag = "lambda0" if lambda_value == 0.0 else "lambda0p5"
                    task_id = f"CAL2__record{record_id}_fold{fold}__{bracket}__{lambda_tag}__rep{replicate:03d}"
                    tasks.append({
                        "task_id": task_id, "card_id": "B1-CAL-2", "template": label,
                        "record_id": record_id, "outer_fold": fold, "k_bracket": bracket,
                        "lambda": lambda_value, "arm_id": arm_id, "replicate": replicate,
                    })
    if len(tasks) != 2400 or sum(task["card_id"] == "B1-CAL-1" for task in tasks) != 800 or sum(task["card_id"] == "B1-CAL-2" for task in tasks) != 1600:
        raise RunnerFailure("frozen task plan cardinality is not exactly 800+1600", "task_plan_failure")
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise RunnerFailure("frozen task plan contains duplicate task IDs", "task_plan_failure")
    return tasks


def _task_dir(run_root: Path, task: Mapping[str, Any]) -> Path:
    card = str(task["card_id"])
    label = str(task["template"])
    return run_root / "tasks" / card / f"record_{task['record_id']}_fold_{task['outer_fold']}" / str(task["k_bracket"]) / str(task["arm_id"]) / f"replicate_{int(task['replicate']):03d}"




def _stage_pair(
    task: Mapping[str, Any],
    protocol: Mapping[str, Any],
    source_template: core.Template,
    latent: np.ndarray,
    u_nom: np.ndarray,
) -> tuple[Any, Any, np.ndarray]:
    record_full = core.record_spec(protocol, str(task["record_id"]))
    record = {
        "analysis_phase_first_frame_rounded": record_full["analysis_phase_first_frame_rounded"],
        "analysis_phase_half_period_frames_rounded": record_full["analysis_phase_half_period_frames_rounded"],
    }
    y_synthetic = source_template.observer(latent)
    edges = record_full["cycle_edges_frame"]
    inner = core.b1_pipeline._build_stage(y_synthetic, u_nom, record, edges, core.split_ranges(protocol, int(task["outer_fold"]), "inner"))
    final = core.b1_pipeline._build_stage(y_synthetic, u_nom, record, edges, core.split_ranges(protocol, int(task["outer_fold"]), "final"))
    expected = protocol["shared_design"]["split_geometry"]["expected_common_origin_counts"][str(task["record_id"])][f"outer_{task['outer_fold']}"]
    if list(inner.counts) != [int(expected["inner_fit"]), int(expected["inner_calibration"]), int(expected["inner_validation"])]:
        raise RunnerFailure("finite inner support differs from frozen common-origin counts", "support_mismatch", {"observed": list(inner.counts)})
    if list(final.counts) != [int(expected["final_fit"]), int(expected["final_calibration"]), int(expected["test"])]:
        raise RunnerFailure("finite final support differs from frozen common-origin counts", "support_mismatch", {"observed": list(final.counts)})
    chart_matrix = (source_template.observer_L / final.chart.scale[:, None]).T @ final.chart.components / np.sqrt(final.chart.eigenvalues)[None, :]
    chart_offset = ((source_template.source_mean - final.chart.mean) / final.chart.scale) @ final.chart.components / np.sqrt(final.chart.eigenvalues)
    if np.linalg.matrix_rank(chart_matrix) != 3:
        raise RunnerFailure("final stage observer-to-PCA map is not invertible", "observer_rank_failure")
    return inner, final, chart_matrix


def _score_oracle_arrays(
    task: Mapping[str, Any], protocol: Mapping[str, Any], template: core.Template,
    latent: np.ndarray, stage: Any, chart_matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    test_slice = stage.part_slices[2]
    origins = stage.origins[test_slice]
    target_stage = stage.target_2h[test_slice]
    logdet_adjust = 2.0 * float(np.linalg.slogdet(chart_matrix)[1])
    if task["card_id"] == "B1-CAL-1":
        oracle = core.cal1_oracle_arrays(
            template, origins, latent, stage.driver_first[test_slice], stage.driver_later[test_slice],
            chart_matrix, ((template.source_mean - stage.chart.mean) / stage.chart.scale) @ stage.chart.components / np.sqrt(stage.chart.eigenvalues),
        )
        if not np.allclose(oracle["target_stage"], target_stage, rtol=0.0, atol=2e-10):
            raise RunnerFailure("finite stage output differs from analytic latent-to-stage map", "observer_chart_mismatch")
        return oracle

    truth = core.make_cal2_oracle_values(
        protocol, str(task["record_id"]), float(task["lambda"]), origins, latent[origins - core.H],
    )
    offset = ((template.source_mean - stage.chart.mean) / stage.chart.scale) @ stage.chart.components / np.sqrt(stage.chart.eigenvalues)
    x1 = latent[origins + core.H]
    x2 = latent[origins + core.TWO_H]
    source_target = np.column_stack((x2, x1))
    target_matrix = np.kron(np.eye(2), chart_matrix.T)
    target_transformed = source_target.reshape(origins.size, 2, 3) @ chart_matrix
    target_transformed += offset[None, None, :]
    target_transformed = target_transformed.reshape(origins.size, 6)
    if not np.allclose(target_transformed, target_stage, rtol=0.0, atol=2e-10):
        raise RunnerFailure("CAL-2 stage target differs from analytic latent-to-stage map", "observer_chart_mismatch")
    direct_cov = target_matrix @ truth["direct_covariance"] @ target_matrix.T
    comp_cov = target_matrix @ truth["composed_covariance"] @ target_matrix.T
    direct_mean = truth["direct_mean"].reshape(origins.size, 2, 3) @ chart_matrix
    direct_mean += offset[None, None, :]
    direct_mean = direct_mean.reshape(origins.size, 6)
    comp_mean = truth["composed_mean"].reshape(origins.size, 2, 3) @ chart_matrix
    comp_mean += offset[None, None, :]
    comp_mean = comp_mean.reshape(origins.size, 6)
    direct_nll = np.asarray([
        -core.gaussian_logpdf(target_stage[i], direct_mean[i], direct_cov) for i in range(origins.size)
    ])
    comp_nll = np.asarray([
        -core.gaussian_logpdf(target_stage[i], comp_mean[i], comp_cov) for i in range(origins.size)
    ])
    return {
        "target_stage": target_stage,
        "mean_direct_stage": direct_mean,
        "mean_composed_stage": comp_mean,
        "covariance_direct_stage": direct_cov,
        "covariance_composed_stage": comp_cov,
        "direct_oracle_nll_stage": direct_nll,
        "composed_oracle_nll_stage": comp_nll,
        "oracle_delta_nll_stage": comp_nll - direct_nll,
        "oracle_excess_direct": np.zeros(origins.size, dtype=np.float64),
        "oracle_excess_composed": comp_nll - direct_nll,
        "conditional_oracle_kl_nats": truth["conditional_oracle_kl"],
        "logdet_adjustment_6d": logdet_adjust,
    }


def _replicate_summary(cycles: np.ndarray, values: np.ndarray, planned_cycles: Sequence[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_cycle: dict[str, Any] = {}
    cycle_means: list[float] = []
    for cycle in range(int(planned_cycles[0]), int(planned_cycles[1])):
        selected = np.asarray(values)[np.asarray(cycles) == cycle]
        if selected.size == 0:
            by_cycle[str(cycle)] = {"status": "unsupported_no_origins", "support": 0, "value": None}
            continue
        if not np.isfinite(selected).all():
            by_cycle[str(cycle)] = {"status": "nonfinite_score", "support": int(selected.size), "value": None}
            continue
        mean = float(np.mean(selected))
        by_cycle[str(cycle)] = {"status": "ok", "support": int(selected.size), "value": mean}
        cycle_means.append(mean)
    complete = len(cycle_means) == int(planned_cycles[1]) - int(planned_cycles[0])
    scalar = float(np.mean(cycle_means)) if complete else None
    return by_cycle, {"status": "ok" if complete else "comparison_not_estimable", "cycle_equal_mean": scalar, "valid_cycle_count": len(cycle_means), "planned_cycle_count": int(planned_cycles[1]) - int(planned_cycles[0])}


def _batch_cycle_mcse(batch_values: np.ndarray, cycle_ids: np.ndarray, cycle_range: Sequence[int]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    batch_count = int(batch_values.shape[1])
    for cycle in range(int(cycle_range[0]), int(cycle_range[1])):
        selected = np.asarray(cycle_ids) == cycle
        if not np.any(selected):
            result[str(cycle)] = {"status": "unsupported_no_origins", "support": 0, "batch_cycle_means": [], "mcse": None}
            continue
        per_batch = np.mean(batch_values[selected], axis=0)
        mcse = float(np.std(per_batch, ddof=1) / math.sqrt(batch_count))
        result[str(cycle)] = {"status": "ok", "support": int(np.count_nonzero(selected)), "batch_cycle_means": per_batch.tolist(), "mcse": mcse}
    return result


def _profile_audit(profile: Any) -> dict[str, Any]:
    components = tuple(int(value) for value in profile.gmm_components)
    return {
        "label": str(profile.label),
        "synthetic_only": bool(profile.synthetic_only),
        "components": list(components),
        "eta_grid": [float(value) for value in profile.eta_grid],
        "ridge_lambda_grid": [float(value) for value in profile.ridge_lambda_grid],
        "temperature_count": len(profile.temperature_grid),
        "temperature_grid": [float(value) for value in profile.temperature_grid],
        "batches": int(profile.batches),
        "samples_per_batch": int(profile.samples_per_batch),
        "forecast_draws_per_origin_per_law": int(profile.batches) * int(profile.samples_per_batch),
        "K2_fit_seeds": list(core.K2_SEEDS) if 2 in components else [],
        "K2_max_iterations": 500 if 2 in components else None,
        "K2_tolerance": 1e-8 if 2 in components else None,
    }


def _emit_native_fit_event(task: Mapping[str, Any], profile: Any, head: str, phase: str) -> None:
    event = {
        "event": "b1_native_fit",
        "task_id": str(task["task_id"]),
        "head": head,
        "phase": phase,
        "profile_label": str(profile.label),
        "synthetic_only": bool(profile.synthetic_only),
    }
    if profile.synthetic_only:
        event["execution_scope"] = "NONPRODUCTION INTEGRATION FIXTURE"
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def _run_finite_replicate(
    task: Mapping[str, Any], protocol: Mapping[str, Any], template: core.Template,
    stimulus: np.ndarray, profile: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    started = utc_now()
    K = core.correlation_matrix(str(task["k_bracket"]))
    rng = core.trajectory_rng(str(task["card_id"]), str(task["template"]), int(task["replicate"]), str(task["arm_id"]))
    if task["card_id"] == "B1-CAL-1":
        record = core.record_spec(protocol, str(task["record_id"]))
        latent = core.generate_cal1_latent(template, stimulus, record, K, rng)
    else:
        latent = core.generate_cal2_latent(protocol, str(task["record_id"]), float(task["lambda"]), K, rng)
    inner, final, chart_matrix = _stage_pair(task, protocol, template, latent, stimulus)
    profile_receipt = _profile_audit(profile)
    _emit_native_fit_event(task, profile, "state_h", "native_fit_started")
    inner_h_audit, _inner_h = core.b1_pipeline._fit_gmm_grid("state_h", inner, profile)
    _emit_native_fit_event(task, profile, "state_h", "native_fit_completed")
    _emit_native_fit_event(task, profile, "state_direct_2h", "native_fit_started")
    inner_direct_audit, _inner_direct = core.b1_pipeline._fit_gmm_grid("state_direct_2h", inner, profile)
    _emit_native_fit_event(task, profile, "state_direct_2h", "native_fit_completed")
    selected_h = inner_h_audit["selected"]
    selected_direct = inner_direct_audit["selected"]
    final_h, temp_h, cal_h = core.b1_pipeline._fit_final_model(
        "state_h", {"components": int(selected_h["components"]), "eta": float(selected_h["eta"]), "temperature_grid": profile.temperature_grid}, final,
    )
    final_direct, temp_direct, cal_direct = core.b1_pipeline._fit_final_model(
        "state_direct_2h", {"components": int(selected_direct["components"]), "eta": float(selected_direct["eta"]), "temperature_grid": profile.temperature_grid}, final,
    )
    if not isinstance(final_h, core.b1_core.ConditionalGMM) or not isinstance(final_direct, core.b1_core.ConditionalGMM):
        raise RunnerFailure("frozen state heads did not yield conditional GMM models", "selected_final_fit_failure")
    test_slice = final.part_slices[2]
    origins = final.origins[test_slice]
    cycle_ids = final.cycle_ids[test_slice]
    target = final.target_2h[test_slice]
    first = final.inputs["state_h"][test_slice]
    later = final.later_inputs["state_h"][test_slice]
    direct_input = final.inputs["state_direct_2h"][test_slice]
    nll_composed = -final_h.logpdf(first, final.x1[test_slice], temp_h) - final_h.logpdf(later, final.x2[test_slice], temp_h)
    nll_direct = -final_direct.logpdf(direct_input, target, temp_direct)
    oracle = _score_oracle_arrays(task, protocol, template, latent, final, chart_matrix)
    if not np.isfinite(nll_composed).all() or not np.isfinite(nll_direct).all():
        raise RunnerFailure("finite exact model score is nonfinite", "nonfinite_score")
    excess_composed = nll_composed - oracle["direct_oracle_nll_stage"]
    excess_direct = nll_direct - oracle["direct_oracle_nll_stage"]
    delta = nll_composed - nll_direct

    profile_batches = int(profile.batches)
    per_batch = int(profile.samples_per_batch)
    if profile_batches != 8 or per_batch != 16:
        raise RunnerFailure("frozen forecast Monte Carlo grid is not 8 batches x 16 draws", "protocol_contract_error")
    es_composed_batches = np.empty((origins.size, profile_batches), dtype=np.float64)
    es_direct_batches = np.empty((origins.size, profile_batches), dtype=np.float64)
    ed_batches = np.empty((origins.size, profile_batches), dtype=np.float64)
    test_cycles = final.cycle_ranges[2]
    for row, stage_row in enumerate(range(test_slice.start, test_slice.stop)):
        first_input = final.inputs["state_h"][stage_row:stage_row + 1]
        direct_row = final.inputs["state_direct_2h"][stage_row:stage_row + 1]
        later_driver = final.driver_later[stage_row]
        x0 = final.x0[stage_row]
        first_distribution = final_h.conditional(first_input, temp_h)
        direct_distribution = final_direct.conditional(direct_row, temp_direct)
        for batch in range(profile_batches):
            direct_ns = core.forecast_namespace(
                str(task["card_id"]), str(task["template"]), int(task["replicate"]), str(task["arm_id"]),
                "state_direct_2h", str(task["record_id"]), int(task["outer_fold"]), int(origins[row]), batch,
            )
            composed_ns = core.forecast_namespace(
                str(task["card_id"]), str(task["template"]), int(task["replicate"]), str(task["arm_id"]),
                "state_composed_2h", str(task["record_id"]), int(task["outer_fold"]), int(origins[row]), batch,
            )
            direct_rng = core.namespaced_rng(direct_ns)
            composed_rng = core.namespaced_rng(composed_ns)
            direct_draws = np.empty((per_batch, 6), dtype=np.float64)
            composed_draws = np.empty((per_batch, 6), dtype=np.float64)
            for sample_index in range(per_batch):
                direct_draws[sample_index] = direct_distribution.sample_one(0, direct_rng)
                composed_draws[sample_index] = core.b1_pipeline.sample_composed_one(
                    final_h, first_input, final_h, x0, later_driver, False, composed_rng,
                    temp_h, temp_h, first_distribution,
                )
            es_direct_batches[row, batch] = core.b1_pipeline._energy_score_batch(direct_draws, target[row])
            es_composed_batches[row, batch] = core.b1_pipeline._energy_score_batch(composed_draws, target[row])
            ed_batches[row, batch] = core.b1_pipeline._energy_distance_batch(composed_draws, direct_draws)
            # Samples are intentionally discarded after their same-batch ES/ED use.
            del direct_draws, composed_draws

    es_composed = np.mean(es_composed_batches, axis=1)
    es_direct = np.mean(es_direct_batches, axis=1)
    ed = np.mean(ed_batches, axis=1)
    cycles = {
        "state_composed_2h": _replicate_summary(cycle_ids, nll_composed, test_cycles),
        "state_direct_2h": _replicate_summary(cycle_ids, nll_direct, test_cycles),
        "delta_NLL_comp_minus_direct": _replicate_summary(cycle_ids, delta, test_cycles),
        "excess_oracle_log_score_comp": _replicate_summary(cycle_ids, excess_composed, test_cycles),
        "excess_oracle_log_score_direct": _replicate_summary(cycle_ids, excess_direct, test_cycles),
        "ES_composed": _replicate_summary(cycle_ids, es_composed, test_cycles),
        "ES_direct": _replicate_summary(cycle_ids, es_direct, test_cycles),
        "ED": _replicate_summary(cycle_ids, ed, test_cycles),
    }
    scores = {
        "origins": origins,
        "origin_cycle_ids": cycle_ids,
        "nll_composed": nll_composed,
        "nll_direct": nll_direct,
        "nll_oracle_composed": oracle["composed_oracle_nll_stage"],
        "nll_oracle_direct": oracle["direct_oracle_nll_stage"],
        "delta_nll_comp_minus_direct": delta,
        "excess_oracle_composed": excess_composed,
        "excess_oracle_direct": excess_direct,
        "es_composed": es_composed,
        "es_direct": es_direct,
        "ed": ed,
        "es_composed_batches": es_composed_batches,
        "es_direct_batches": es_direct_batches,
        "ed_batches": ed_batches,
        "oracle_conditional_kl": np.asarray(oracle.get("conditional_oracle_kl_nats", np.zeros(origins.size))),
    }
    chart_det = float(np.linalg.slogdet(chart_matrix)[1])
    audit = {
        "status": "completed",
        "task": dict(task),
        "frames_per_dataset": core.N_FRAMES,
        "started_utc": started,
        "completed_utc": utc_now(),
        "split_support": {
            "inner": list(inner.counts), "final": list(final.counts),
            "test_cycles": list(test_cycles), "test_origin_count": int(origins.size),
        },
        "stage_chart": final.chart.to_json_dict(),
        "latent_to_stage_matrix": chart_matrix.tolist(),
        "latent_to_stage_log_abs_det": chart_det,
        "native_temperature_state_h": float(temp_h),
        "native_temperature_state_direct_2h": float(temp_direct),
        "inner_selection_state_h": inner_h_audit,
        "inner_selection_state_direct_2h": inner_direct_audit,
        "final_calibration_state_h": cal_h,
        "final_calibration_state_direct_2h": cal_direct,
        "model_state_h": final_h.to_json_dict(),
        "model_state_direct_2h": final_direct.to_json_dict(),
        "dgm_seed_namespace": core.rng_namespace(str(task["card_id"]), str(task["template"]), int(task["replicate"]), str(task["arm_id"]), "trajectory"),
        "dgm_seed": core.derive_seed(core.rng_namespace(str(task["card_id"]), str(task["template"]), int(task["replicate"]), str(task["arm_id"]), "trajectory")),
        "forecast_streams": {
            "direct": "card|template|replicate|arm|forecast_id=state_direct_2h|record|fold|stage=final_test|origin|batch",
            "composed": "card|template|replicate|arm|forecast_id=state_composed_2h|record|fold|stage=final_test|origin|batch",
            "sha256_first_8_bytes_unsigned_big_endian": True,
        },
        "frozen_K2_fit_seeds": profile_receipt["K2_fit_seeds"],
        "fit_grid": profile_receipt,
        "cycle_summaries": {key: value[1] for key, value in cycles.items()},
        "cycle_detail": {key: value[0] for key, value in cycles.items()},
        "ES_MCSE_by_cycle": {
            "composed": _batch_cycle_mcse(es_composed_batches, cycle_ids, test_cycles),
            "direct": _batch_cycle_mcse(es_direct_batches, cycle_ids, test_cycles),
        },
        "ED_MCSE_by_cycle": _batch_cycle_mcse(ed_batches, cycle_ids, test_cycles),
        "finite_excess_nonnegative_gate": False,
        "absolute_NLL_cross_chart_pooling": False,
        "ES_ED_cross_arm_pooling": False,
        "synthetic_y_persisted": False,
        "raw_forecast_draws_persisted": False,
    }
    return audit, scores, cycles["delta_NLL_comp_minus_direct"][1]

def _verification_fixture_progress(
    verification_id: str, terminal: int, succeeded: int, failed: int, current: str | None,
    status: str = "running",
) -> dict[str, Any]:
    return {
        "schema": "toyoshima_b1_calibration_verification_fixture_progress_v1",
        "verification_id": verification_id,
        "fixture_type": "NONPRODUCTION INTEGRATION FIXTURE",
        "status": status,
        "planned_fixture_count": 2,
        "terminal_fixture_count": terminal,
        "succeeded_fixture_count": succeeded,
        "failed_fixture_count": failed,
        "remaining_fixture_count": 2 - terminal,
        "current_fixture_task_id": current,
        "updated_utc": utc_now(),
    }


def _run_verification_fixtures(
    verification_id: str,
    protocol: Mapping[str, Any],
    templates: Mapping[str, core.Template],
    stimuli: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    model_protocol_path = core.FROZEN_ROOT / "../toyoshima_state_kernel_b1_design" / "model_protocol.json"
    normative = core.b1_pipeline.production_profile(_strict_json(model_protocol_path))
    profile = replace(
        normative,
        gmm_components=(1,),
        eta_grid=(0.05,),
        ridge_lambda_grid=(),
        label="NONPRODUCTION INTEGRATION FIXTURE: K1 eta=.05; normative T81; 8x16",
        synthetic_only=True,
    )
    profile_receipt = _profile_audit(profile)
    if (profile_receipt["components"] != [1] or profile_receipt["eta_grid"] != [0.05]
            or profile_receipt["temperature_grid"] != list(core.TEMPERATURES)
            or profile_receipt["batches"] != 8 or profile_receipt["samples_per_batch"] != 16
            or profile_receipt["forecast_draws_per_origin_per_law"] != 128
            or profile_receipt["synthetic_only"] is not True):
        raise RunnerFailure("verification fixture profile differs from its explicit K1-only/full-T81/8x16 contract", "protocol_contract_error")

    tasks = [
        {
            "task_id": "NONPRODUCTION_FIXTURE__CAL1__record6_fold1__K_I__rep10000",
            "card_id": "B1-CAL-1", "template": "6_1", "record_id": "6", "outer_fold": 1,
            "k_bracket": "K_I", "lambda": None, "arm_id": "closed_K_I", "replicate": 10000,
        },
        {
            "task_id": "NONPRODUCTION_FIXTURE__CAL2__record6_fold1__K_AR095__lambda0p5__rep10000",
            "card_id": "B1-CAL-2", "template": "6_1", "record_id": "6", "outer_fold": 1,
            "k_bracket": "K_AR095", "lambda": 0.5, "arm_id": "lambda_0p5_K_AR095", "replicate": 10000,
        },
    ]
    fixture_root = core.ROUND_ROOT / "verification_fixtures" / verification_id
    fixture_root.mkdir(parents=True, exist_ok=False)
    progress_path = fixture_root / "progress.json"
    _write_json(progress_path, _verification_fixture_progress(verification_id, 0, 0, 0, None), create_only=True)
    rows: list[dict[str, Any]] = []
    succeeded = failed = terminal = 0
    expected_test_count = int(
        protocol["shared_design"]["split_geometry"]["expected_common_origin_counts"]["6"]["outer_1"]["test"]
    )
    vector_fields = (
        "nll_composed", "nll_direct", "nll_oracle_composed", "nll_oracle_direct",
        "delta_nll_comp_minus_direct", "excess_oracle_composed", "excess_oracle_direct",
        "es_composed", "es_direct", "ed", "oracle_conditional_kl",
    )
    batch_fields = ("es_composed_batches", "es_direct_batches", "ed_batches")

    for task in tasks:
        task_dir = fixture_root / str(task["task_id"])
        task_dir.mkdir(parents=False, exist_ok=False)
        status_path = task_dir / "status.json"
        started = utc_now()
        status_doc = {
            "schema": "toyoshima_b1_calibration_verification_fixture_status_v1",
            "fixture_type": "NONPRODUCTION INTEGRATION FIXTURE",
            "task_id": task["task_id"],
            "task": dict(task),
            "status": "running",
            "started_utc": started,
            "failure_status": None,
            "no_retry": True,
        }
        _write_json(status_path, status_doc, create_only=True)
        _write_json(progress_path, _verification_fixture_progress(verification_id, terminal, succeeded, failed, str(task["task_id"])))
        try:
            audit, scores, summary = _run_finite_replicate(
                task, protocol, templates[str(task["template"])], stimuli[str(task["record_id"])], profile,
            )
            origins = np.asarray(scores["origins"])
            if origins.shape != (expected_test_count,):
                raise RunnerFailure("finite fixture test support differs from the frozen complete 6,000-frame geometry", "support_mismatch", {"observed": int(origins.size), "expected": expected_test_count})
            for name in vector_fields:
                values = np.asarray(scores[name])
                if values.shape != (expected_test_count,) or not np.isfinite(values).all():
                    raise RunnerFailure(f"finite fixture per-origin score is invalid: {name}", "nonfinite_score", {"shape": list(values.shape)})
            for name in batch_fields:
                values = np.asarray(scores[name])
                if values.shape != (expected_test_count, 8) or not np.isfinite(values).all():
                    raise RunnerFailure(f"finite fixture batch score is invalid: {name}", "nonfinite_score", {"shape": list(values.shape)})
            if (not np.allclose(
                    scores["excess_oracle_composed"],
                    scores["nll_composed"] - scores["nll_oracle_direct"], rtol=0.0, atol=1e-12,
            ) or not np.allclose(
                    scores["excess_oracle_direct"],
                    scores["nll_direct"] - scores["nll_oracle_direct"], rtol=0.0, atol=1e-12,
            )):
                raise RunnerFailure("finite fitted-law excesses are not measured against the true direct p2 law", "oracle_excess_mismatch")
            if (summary.get("status") != "ok"
                    or any(value.get("status") != "ok" for value in audit["cycle_summaries"].values())
                    or audit["fit_grid"] != profile_receipt
                    or audit["fit_grid"]["synthetic_only"] is not True
                    or audit["split_support"]["test_origin_count"] != expected_test_count):
                raise RunnerFailure("finite fixture did not preserve complete support, cycle summaries, or explicit profile", "verification_fixture_failure")
            audit["verification_fixture"] = {
                "fixture_type": "NONPRODUCTION INTEGRATION FIXTURE",
                "synthetic_only": True,
                "production_R_denominator_member": False,
                "replicate_namespace_id": 10000,
                "full_6000_frame_DGM_and_stage_path": True,
                "full_common_origin_geometry": True,
                "synthetic_Y_persisted": False,
                "raw_forecast_draws_persisted": False,
            }
            score_path = task_dir / "per_origin_scores_and_batch_mc.npz"
            _write_npz(score_path, scores)
            audit_path = task_dir / "models_charts_and_diagnostics.json"
            _write_json(audit_path, audit, create_only=True)
            terminal_status = {
                **status_doc,
                "status": "completed",
                "completed_utc": audit["completed_utc"],
                "score_archive": score_path.name,
                "score_archive_sha256": core.sha256_file(score_path),
                "diagnostics": audit_path.name,
                "diagnostics_sha256": core.sha256_file(audit_path),
                "per_origin_count": expected_test_count,
                "forecast_draws_per_origin_per_law": 128,
                "cycle_summaries": audit["cycle_summaries"],
                "delta_cycle_equal_mean": summary["cycle_equal_mean"],
            }
            _write_json(status_path, terminal_status)
            rows.append({
                "task_id": task["task_id"],
                "card_id": task["card_id"],
                "status": "completed",
                "profile": profile_receipt,
                "frames_per_dataset": core.N_FRAMES,
                "test_origin_count": expected_test_count,
                "forecast_draws_per_origin_per_law": 128,
                "score_archive": str(score_path.relative_to(fixture_root)),
                "score_archive_sha256": terminal_status["score_archive_sha256"],
                "diagnostics": str(audit_path.relative_to(fixture_root)),
                "diagnostics_sha256": terminal_status["diagnostics_sha256"],
                "status_file": str(status_path.relative_to(fixture_root)),
                "cycle_summaries": audit["cycle_summaries"],
                "delta_cycle_equal_mean": summary["cycle_equal_mean"],
            })
            succeeded += 1
        except Exception as error:
            failure_status, _terminal = _failure_status(error)
            failed_status = {
                **status_doc,
                "status": "failed",
                "failure_status": failure_status,
                "completed_utc": utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
                "context": dict(getattr(error, "context", {})),
                "traceback": traceback.format_exc(),
            }
            _write_json(status_path, failed_status)
            rows.append({
                "task_id": task["task_id"], "card_id": task["card_id"],
                "status": "failed", "failure_status": failure_status,
                "status_file": str(status_path.relative_to(fixture_root)),
            })
            failed += 1
        terminal += 1
        _write_json(progress_path, _verification_fixture_progress(verification_id, terminal, succeeded, failed, None))

    fixture_status = "passed" if succeeded == len(tasks) and failed == 0 else "failed"
    _write_json(
        progress_path,
        _verification_fixture_progress(
            verification_id, terminal, succeeded, failed, None,
            status="completed" if fixture_status == "passed" else "completed_with_failures",
        ),
    )
    fixture_receipt = {
        "schema": "toyoshima_b1_calibration_verification_fixtures_v1",
        "fixture_type": "NONPRODUCTION INTEGRATION FIXTURE",
        "status": fixture_status,
        "verification_id": verification_id,
        "created_utc": utc_now(),
        "production_training_started": False,
        "fixture_fit_count": succeeded,
        "planned_fixture_count": len(tasks),
        "failed_fixture_count": failed,
        "profile": profile_receipt,
        "production_task_count_unchanged": len(_planned_tasks(protocol)) == 2400,
        "production_plan": {"B1-CAL-1": 800, "B1-CAL-2": 1600, "total": 2400, "R_per_block_arm": 100},
        "fixtures": rows,
        "synthetic_Y_persisted": False,
        "raw_forecast_draws_persisted": False,
        "progress_file": str(progress_path.relative_to(fixture_root)),
    }
    if not fixture_receipt["production_task_count_unchanged"]:
        raise RunnerFailure("verification fixture altered the normative production task cardinality", "task_plan_failure")
    receipt_path = fixture_root / "receipt.json"
    _write_json(receipt_path, fixture_receipt, create_only=True)
    return {
        **fixture_receipt,
        "path": receipt_path,
        "sha256": core.sha256_file(receipt_path),
    }



def _failure_status(error: Exception) -> tuple[str, str]:
    status = getattr(error, "status", "unexpected_exception")
    if status in ("no_valid_candidate", "gmm_no_valid_start", "selected_final_fit_failure", "cholesky_failure", "pca_rank_failure", "unsupported_no_origins", "observer_rank_failure", "nonfinite_score", "nonfinite_prediction", "source_identity_mismatch", "support_mismatch"):
        return status, "failed"
    return str(status), "failed"


def _distribution(values: Sequence[float | None]) -> dict[str, Any]:
    planned = len(values)
    valid = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    failed = planned - int(valid.size)
    if not valid.size:
        return {"status": "not_estimable", "planned_denominator": planned, "valid_denominator": 0, "failed_or_nonfinite": failed, "valid_subset_descriptive_only": None}
    descriptive = {
        "mean": float(np.mean(valid)),
        "sd": float(np.std(valid, ddof=1)) if valid.size > 1 else None,
        "median": float(np.median(valid)),
        "iqr": float(np.quantile(valid, 0.75) - np.quantile(valid, 0.25)),
        "empirical_q025": float(np.quantile(valid, 0.025)),
        "empirical_q975": float(np.quantile(valid, 0.975)),
    }
    return {
        "status": "complete" if failed == 0 else "incomplete_descriptive_only",
        "planned_denominator": planned,
        "valid_denominator": int(valid.size),
        "failed_or_nonfinite": failed,
        "valid_subset_descriptive_only": descriptive,
    }


def _block_key(task: Mapping[str, Any], include_lambda: bool) -> tuple[Any, ...]:
    base = (str(task["template"]), str(task["k_bracket"]))
    return base + ((float(task["lambda"]),) if include_lambda else ())


def _aggregate_card1(tasks: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    blocks: dict[str, Any] = {}
    for task in tasks:
        if task["card_id"] != "B1-CAL-1":
            continue
        key = f"{task['template']}|{task['k_bracket']}"
        blocks.setdefault(key, {"task_ids": [], "replicate_deltas": [None] * core.R_REPLICATES, "failures": []})
        row = results[str(task["task_id"])]
        block = blocks[key]
        block["task_ids"].append(str(task["task_id"]))
        scalar = row.get("delta_cycle_equal_mean")
        block["replicate_deltas"][int(task["replicate"])] = scalar
        if row.get("status") != "completed":
            block["failures"].append({"replicate": int(task["replicate"]), "status": row.get("failure_status"), "task_id": task["task_id"]})
    for block in blocks.values():
        block["replicate_distribution"] = _distribution(block["replicate_deltas"])
        block["complete_R100"] = len(block["task_ids"]) == core.R_REPLICATES and block["replicate_distribution"]["failed_or_nonfinite"] == 0
    return {"schema": "toyoshima_b1_calibration_cal1_blocks_v1", "status": "completed", "R_per_block": core.R_REPLICATES, "blocks": blocks}


def _aggregate_card2(tasks: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for task in tasks:
        if task["card_id"] != "B1-CAL-2":
            continue
        key = f"{task['template']}|{task['k_bracket']}|lambda={float(task['lambda']):g}"
        arms.setdefault(key, {"task_ids": [], "replicate_deltas": [None] * core.R_REPLICATES, "failures": []})
        row = results[str(task["task_id"])]
        arm = arms[key]
        arm["task_ids"].append(str(task["task_id"]))
        arm["replicate_deltas"][int(task["replicate"])] = row.get("delta_cycle_equal_mean")
        if row.get("status") != "completed":
            arm["failures"].append({"replicate": int(task["replicate"]), "status": row.get("failure_status"), "task_id": task["task_id"]})
    for arm in arms.values():
        arm["replicate_distribution"] = _distribution(arm["replicate_deltas"])
        arm["complete_R100"] = len(arm["task_ids"]) == core.R_REPLICATES and arm["replicate_distribution"]["failed_or_nonfinite"] == 0

    contrasts: dict[str, Any] = {}
    template_brackets = sorted({(str(task["template"]), str(task["k_bracket"])) for task in tasks if task["card_id"] == "B1-CAL-2"})
    for template, bracket in template_brackets:
        key0 = f"{template}|{bracket}|lambda=0"
        key5 = f"{template}|{bracket}|lambda=0.5"
        arm0 = arms[key0]
        arm5 = arms[key5]
        values0 = arm0["replicate_deltas"]
        values5 = arm5["replicate_deltas"]
        complete = arm0["complete_R100"] and arm5["complete_R100"]
        if complete:
            x0 = np.asarray(values0, dtype=np.float64)
            x5 = np.asarray(values5, dtype=np.float64)
            g = float(np.mean(x5) - np.mean(x0))
            mcse = float(math.sqrt(np.var(x5, ddof=1) / core.R_REPLICATES + np.var(x0, ddof=1) / core.R_REPLICATES))
            contrasts[f"{template}|{bracket}"] = {
                "status": "estimable",
                "g": g,
                "independent_arm_mcse": mcse,
                "R_each_arm": core.R_REPLICATES,
                "paired_mcse_used": False,
                "lambda_0_distribution": arm0["replicate_distribution"],
                "lambda_0p5_distribution": arm5["replicate_distribution"],
            }
        else:
            contrasts[f"{template}|{bracket}"] = {
                "status": "not_estimable",
                "g": None,
                "independent_arm_mcse": None,
                "R_each_arm": core.R_REPLICATES,
                "paired_mcse_used": False,
                "lambda_0_distribution": arm0["replicate_distribution"],
                "lambda_0p5_distribution": arm5["replicate_distribution"],
                "partial_valid_subsets_descriptive_only": True,
            }
    return {
        "schema": "toyoshima_b1_calibration_cal2_blocks_v1",
        "status": "completed",
        "R_per_arm": core.R_REPLICATES,
        "arms": arms,
        "predeclared_g_contrasts": contrasts,
        "no_science_threshold": True,
    }


def _progress_payload(
    run_id: str, planned: int, completed: int, succeeded: int, failed: int,
    current_task: str | None, card_id: str, *, status: str = "running",
) -> dict[str, Any]:
    return {
        "schema": "toyoshima_b1_calibration_progress_v1",
        "run_id": run_id,
        "status": status,
        "card_order": ["B1-CAL-1", "B1-CAL-2"],
        "current_card": card_id,
        "current_task_id": current_task,
        "planned_task_count": planned,
        "terminal_task_count": completed,
        "succeeded_task_count": succeeded,
        "failed_task_count": failed,
        "remaining_task_count": planned - completed,
        "updated_utc": utc_now(),
    }


def _execute_production(args: argparse.Namespace) -> int:
    run_id = _validate_run_id(args.run_id)
    protocol = _strict_json(core.PROTOCOL_PATH)
    authorization = _strict_json(core.AUTHORIZATION_PATH)
    preflight = _strict_json(core.PREFLIGHT_PATH)
    source_receipt = core.verify_pinned_sources(
        protocol, authorization, preflight,
        authorization_sha256=args.authorization_sha256,
        preflight_sha256=args.preflight_sha256,
    )
    verification_path = (core.ROOT / args.verification_receipt).resolve()
    try:
        verification_path.relative_to(core.ROOT.resolve())
    except ValueError as error:
        raise RunnerFailure("verification receipt must reside inside the project root", "verification_binding_mismatch") from error
    verification = _verify_receipt_for_execution(verification_path, args.verification_sha256, source_receipt)
    oracle_gate = verification.get("oracle_checks", {}).get("status")
    if oracle_gate != "passed":
        raise RunnerFailure("CAL-1/CAL-2 deterministic oracle gates did not pass; production is blocked", "oracle_gate_failure")
    templates = core.load_templates(protocol)
    support = core.support_receipt(protocol)
    stimuli = core.load_stored_stimuli(source_receipt)
    profile = core.b1_pipeline.production_profile(_strict_json(core.FROZEN_ROOT / "../toyoshima_state_kernel_b1_design" / "model_protocol.json"))
    if (tuple(profile.gmm_components) != (1, 2) or tuple(profile.eta_grid) != core.ETA_GRID
            or tuple(profile.temperature_grid) != core.TEMPERATURES or profile.batches != 8 or profile.samples_per_batch != 16):
        raise RunnerFailure("frozen production profile differs from the declared B1 calibration grid", "protocol_contract_error")
    tasks = _planned_tasks(protocol)
    if len(tasks) != 2400:
        raise RunnerFailure("production scheduler is not the complete frozen 2400-task plan", "task_plan_failure")

    runs_root = core.ROUND_ROOT / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_root = runs_root / run_id
    run_root.mkdir(parents=False, exist_ok=False)
    task_results: dict[str, dict[str, Any]] = {}
    source_template_path = run_root / "template_extraction.json"
    _write_json(source_template_path, {label: core.serialize_template(template) for label, template in templates.items()}, create_only=True)
    manifest = {
        "schema": "toyoshima_b1_calibration_run_manifest_v1",
        "run_id": run_id,
        "status": "running",
        "started_utc": utc_now(),
        "card_order": ["B1-CAL-1", "B1-CAL-2"],
        "planned_dataset_count": 2400,
        "cal1_dataset_count": 800,
        "cal2_dataset_count": 1600,
        "frames_per_dataset": core.N_FRAMES,
        "replicates_per_block_arm": core.R_REPLICATES,
        "fit_heads_only": ["state_h", "state_direct_2h"],
        "grid": {"K": [1, 2], "eta": list(core.ETA_GRID), "temperature_count": 81, "K2_seeds": list(core.K2_SEEDS), "K2_max_iterations": 500, "K2_tolerance": 1e-8, "forecast_draws": 128, "batches": 8, "draws_per_batch": 16},
        "execution_configuration": {"dataset_workers": 1, "blas_threads_per_worker": 1, "cards_sequential": True},
        "authorization_sha256": source_receipt["authorization_sha256"],
        "preflight_sha256": source_receipt["preflight_sha256"],
        "design_protocol_sha256": source_receipt["design_protocol_sha256"],
        "phase1_verification_receipt": str(verification_path.relative_to(core.ROOT)),
        "phase1_verification_sha256": args.verification_sha256,
        "source_checks": source_receipt,
        "support_checks": support,
        "stored_stimulus_values_loaded": True,
        "neural_payload_decoded": False,
        "historical_design_flags_rewritten": False,
        "old_roots_or_readiness_modified": False,
        "preflight_snapshot_persisted": False,
        "full_resource_fingerprint_persisted": False,
    }
    _write_json(run_root / "manifest.json", manifest, create_only=True)
    progress_path = run_root / "progress.json"
    _write_json(progress_path, _progress_payload(run_id, len(tasks), 0, 0, 0, None, "B1-CAL-1"), create_only=True)
    completed = succeeded = failed = 0
    cal1_tasks = [task for task in tasks if task["card_id"] == "B1-CAL-1"]
    cal2_tasks = [task for task in tasks if task["card_id"] == "B1-CAL-2"]

    for card_tasks in (cal1_tasks, cal2_tasks):
        card_id = str(card_tasks[0]["card_id"])
        if card_id == "B1-CAL-2" and verification.get("oracle_checks", {}).get("status") != "passed":
            raise RunnerFailure("CAL-2 is blocked until the CAL-1 oracle gate is passed", "oracle_gate_failure")
        for task in card_tasks:
            task_id = str(task["task_id"])
            directory = _task_dir(run_root, task)
            directory.mkdir(parents=True, exist_ok=False)
            status_doc = {
                "schema": "toyoshima_b1_calibration_task_status_v1",
                "task_id": task_id,
                "status": "running",
                "task": dict(task),
                "started_utc": utc_now(),
                "failure_status": None,
                "error": None,
            }
            _write_json(directory / "status.json", status_doc, create_only=True)
            _write_json(progress_path, _progress_payload(run_id, len(tasks), completed, succeeded, failed, task_id, card_id))
            try:
                result, scores, summary = _run_finite_replicate(task, protocol, templates[str(task["template"])], stimuli[str(task["record_id"])], profile)
                _write_npz(directory / "per_origin_scores_and_batch_mc.npz", scores)
                result["score_archive"] = "per_origin_scores_and_batch_mc.npz"
                result["score_archive_sha256"] = core.sha256_file(directory / "per_origin_scores_and_batch_mc.npz")
                _write_json(directory / "models_charts_and_diagnostics.json", result, create_only=True)
                terminal = {
                    "schema": "toyoshima_b1_calibration_task_status_v1",
                    "task_id": task_id,
                    "status": "completed",
                    "failure_status": None,
                    "task": dict(task),
                    "started_utc": result["started_utc"],
                    "completed_utc": result["completed_utc"],
                    "delta_cycle_equal_mean": summary.get("cycle_equal_mean"),
                    "score_archive": "per_origin_scores_and_batch_mc.npz",
                    "diagnostics": "models_charts_and_diagnostics.json",
                }
                _write_json(directory / "status.json", terminal)
                row = {"status": "completed", "delta_cycle_equal_mean": summary.get("cycle_equal_mean"), "failure_status": None}
                succeeded += 1
            except Exception as error:
                failure_status, terminal_status = _failure_status(error)
                failure = {
                    "schema": "toyoshima_b1_calibration_task_status_v1",
                    "task_id": task_id,
                    "status": terminal_status,
                    "failure_status": failure_status,
                    "task": dict(task),
                    "started_utc": status_doc["started_utc"],
                    "completed_utc": utc_now(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "context": dict(getattr(error, "context", {})),
                    "traceback": traceback.format_exc(),
                    "no_retry": True,
                }
                _write_json(directory / "status.json", failure)
                row = {"status": "failed", "delta_cycle_equal_mean": None, "failure_status": failure_status}
                failed += 1
            task_results[task_id] = row
            completed += 1
            _write_json(progress_path, _progress_payload(run_id, len(tasks), completed, succeeded, failed, None, card_id))
        if card_id == "B1-CAL-1":
            summary = _aggregate_card1(tasks, task_results)
            _write_json(run_root / "B1-CAL-1_block_replicate_distributions.json", summary, create_only=True)
            _write_json(progress_path, _progress_payload(run_id, len(tasks), completed, succeeded, failed, None, "B1-CAL-2"))

    cal2_summary = _aggregate_card2(tasks, task_results)
    _write_json(run_root / "B1-CAL-2_arm_replicate_distributions_and_g.json", cal2_summary, create_only=True)
    final_status = "completed" if failed == 0 else "completed_with_failures"
    manifest["status"] = final_status
    manifest["completed_utc"] = utc_now()
    manifest["terminal_task_count"] = completed
    manifest["succeeded_task_count"] = succeeded
    manifest["failed_task_count"] = failed
    manifest["CAL-1_oracle_gate_status"] = verification["oracle_checks"]["status"]
    _write_json(run_root / "manifest.json", manifest)
    _write_json(progress_path, _progress_payload(run_id, len(tasks), completed, succeeded, failed, None, "complete", status=final_status))
    print(json.dumps({
        "run_id": run_id, "status": final_status, "run_root": str(run_root.relative_to(core.ROOT)),
        "planned_tasks": len(tasks), "completed_tasks": completed, "succeeded_tasks": succeeded, "failed_tasks": failed,
        "card1_complete": sum(task["card_id"] == "B1-CAL-1" for task in tasks),
        "card2_complete": sum(task["card_id"] == "B1-CAL-2" for task in tasks),
        "production_start_utc": manifest["started_utc"],
    }, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if failed == 0 else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen, synthetic-only B1 calibration verifier and production runner")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify", help="run deterministic source, support, oracle, rank, and population-moment checks; no finite fits")
    run = subparsers.add_parser("run", help="execute the complete 2400-dataset production plan")
    run.add_argument("--execute", action="store_true", help="explicitly authorize starting the full production plan")
    run.add_argument("--run-id", required=True, help="new create-only run directory name")
    run.add_argument("--authorization-sha256", required=True, help="explicit hash of the new execution_authorization.json")
    run.add_argument("--preflight-sha256", required=True, help="explicit hash of the new preflight.json")
    run.add_argument("--verification-receipt", required=True, help="project-relative phase-1 verification receipt JSON")
    run.add_argument("--verification-sha256", required=True, help="explicit SHA-256 of the phase-1 receipt")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            receipt = _verification_command()
            return 0 if receipt["status"] == "passed" else 1
        if args.command == "run":
            if not args.execute:
                parser.error("production requires the explicit --execute flag")
            return _execute_production(args)
        parser.error("unknown command")
    except Exception as error:
        print(json.dumps({
            "status": "failed",
            "failure_status": getattr(error, "status", "unexpected_exception"),
            "error_type": type(error).__name__,
            "error": str(error),
            "context": dict(getattr(error, "context", {})),
            "traceback": traceback.format_exc(),
        }, ensure_ascii=False, indent=2, allow_nan=False), file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the independently reviewed P5-A-v2 N4SID pilot after explicit authorization.

Imports, review/hash validation, and --help do not generate experimental paths.
The frozen P5-A runner is used only for pinned generator/scoring/inference
helpers. Its run_pilot, fitting, progress writer, and artifact writer are never
called or patched.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "results/blocker_b/p5_a_v2_protocol.json"
RELEASE_PATH = ROOT / "results/blocker_b/p5_a_v2_release.json"
OUTPUT_PATH = ROOT / "results/blocker_b/p5_a_v2_pilot_result.json"
ARRAYS_PATH = ROOT / "results/blocker_b/p5_a_v2_pilot_arrays.npz"
PROGRESS_PATH = ROOT / "results/blocker_b/p5_a_v2_pilot_progress.json"
RESULT_SCHEMA = "magi_p5a_v2_n4sid_pilot_result_v1"
FROZEN_PROTOCOL_SHA256 = "a86534fe7038140f6d9fbb8aaeb6511318eb36df994f386f0f043c63aa10ef13"
FROZEN_ESTIMATOR_SHA256 = "3e4654c1fdb75638ff15d624c2e78bfdc8fa35ee09306904cce005b5b2f191fe"
FROZEN_RUNNER_SHA256 = "084afdd94dc71b1ccba2e3360f72c77fcdd7f72d5eb694c4035e1e6c0d8c2e6c"
_RUN_STARTED: float | None = None
_RUN_STARTED_UTC: str | None = None
_LAST_PROGRESS: dict[str, Any] = {}


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_hash(path: Path, expected: str) -> str:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"reviewed artifact hash mismatch: {path}")
    return actual


def validate_release() -> tuple[dict[str, Any], dict[str, str]]:
    """Verify the review and exact code package without importing numerical tools."""
    release = json.loads(RELEASE_PATH.read_text(encoding="utf-8"))
    if release.get("schema") != "magi_p5a_v2_release_v1":
        raise ValueError("unexpected P5-A-v2 release schema")
    if release.get("status") != "frozen_before_execution":
        raise ValueError("P5-A-v2 release has not been frozen")
    review = release.get("independent_review", {})
    if review.get("verdict") != "APPROVE" or review.get("open_findings") != 0:
        raise ValueError("P5-A-v2 independent review has not approved the release")
    pins = release["artifacts"]
    required_paths = (
        "results/blocker_b/p5_a_v2_protocol.json",
        "tools/p5_a_v2_observer.py",
        "tools/p5_a_v2_pilot.py",
        "tests/test_p5_a_v2_observer.py",
        "docs/p5_a_v2_comparator_contract.md",
    )
    hashes = {path: _verify_hash(ROOT / path, pins[path]) for path in required_paths}
    frozen = {
        "results/blocker_b/p5_a_protocol.json": FROZEN_PROTOCOL_SHA256,
        "tools/p5_a_estimator.py": FROZEN_ESTIMATOR_SHA256,
        "tools/p5_a_pilot.py": FROZEN_RUNNER_SHA256,
    }
    hashes.update({path: _verify_hash(ROOT / path, digest) for path, digest in frozen.items()})
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("schema") != "magi_p5a_v2_n4sid_observer_protocol_v1":
        raise ValueError("unexpected P5-A-v2 protocol schema")
    if protocol.get("status") != "frozen_before_execution":
        raise ValueError("P5-A-v2 protocol has not been frozen")
    if protocol.get("execution_authorized") is not False:
        raise ValueError("global protocol authorization must remain false")
    scope = protocol["scope"]
    for key in ("synthetic_only", "no_p2_p4_changes", "no_frozen_p5_a_changes",
                "no_biological_data", "no_p5_b_or_p5_c_execution", "no_g4_192d_or_magi_execution"):
        if scope.get(key) is not True:
            raise ValueError(f"P5-A-v2 scope prohibition missing: {key}")
    if scope.get("confirmatory_execution_authorized") is not False:
        raise ValueError("P5-A-v2 has no confirmatory execution mode")
    return protocol, hashes


def _load_tools() -> tuple[Any, Any, Any]:
    # Frozen script helpers use sibling top-level imports, including lazy P4-B
    # imports. Keep their directory importable for those existing conventions.
    tools_path = str(ROOT / "tools")
    if tools_path not in sys.path:
        sys.path.insert(0, tools_path)
    reference = importlib.import_module("p5_a_pilot")
    observer = importlib.import_module("p5_a_v2_observer")
    np = importlib.import_module("numpy")
    for module, expected in (
        (reference, FROZEN_RUNNER_SHA256),
        (reference.estimator, FROZEN_ESTIMATOR_SHA256),
    ):
        _verify_hash(Path(module.__file__).resolve(), expected)
    return reference, observer, np


def _write_progress(update: dict[str, Any]) -> None:
    global _RUN_STARTED, _RUN_STARTED_UTC, _LAST_PROGRESS
    if _RUN_STARTED is None:
        _RUN_STARTED = time.perf_counter()
        _RUN_STARTED_UTC = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _LAST_PROGRESS = dict(update)
    payload = {
        "schema": "magi_p5a_v2_progress_v1",
        "status": update.get("status", "running"),
        "run_started_at": _RUN_STARTED_UTC,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": time.perf_counter() - _RUN_STARTED,
        **update,
    }
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = PROGRESS_PATH.with_name(PROGRESS_PATH.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, PROGRESS_PATH)
    print(json.dumps({"p5_a_v2_progress": payload}, sort_keys=True), flush=True)


def _artifact_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _pending_artifacts_path(result_path: Path) -> Path:
    return result_path.with_name(f".{result_path.name}.pending")



def _recover_artifacts(
    *,
    result_path: Path = OUTPUT_PATH,
    arrays_path: Path = ARRAYS_PATH,
    expected_release_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Complete a staged publication without recomputing or replacing artifacts."""
    if result_path.parent != arrays_path.parent:
        raise ValueError("v2 result and sidecar must share a directory")
    pending = _pending_artifacts_path(result_path)
    if not pending.exists():
        return None
    staged_result = pending / result_path.name
    staged_arrays = pending / arrays_path.name
    allowed_names = {result_path.name, arrays_path.name}
    if any(path.name not in allowed_names for path in pending.iterdir()):
        raise ValueError("unexpected file in pending P5-A-v2 publication")
    if not staged_result.exists() and not result_path.exists():
        raise ValueError("pending publication is missing its result manifest")
    if not staged_arrays.exists() and not arrays_path.exists():
        raise ValueError("pending publication is missing its array sidecar")
    manifest = staged_result if staged_result.exists() else result_path
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("schema") != RESULT_SCHEMA:
        raise ValueError("pending publication is not a v2 result")
    json.dumps(payload, allow_nan=False)
    if (expected_release_sha256 is not None
            and payload.get("release_manifest_sha256") != expected_release_sha256):
        raise ValueError("pending publication belongs to a different v2 release")
    metadata = payload["artifacts"]
    if (metadata.get("result_json") != _artifact_path(result_path)
            or metadata.get("array_sidecar") != _artifact_path(arrays_path)):
        raise ValueError("pending publication has unexpected artifact paths")
    expected_arrays_hash = metadata["array_sidecar_sha256"]
    available_arrays = staged_arrays if staged_arrays.exists() else arrays_path
    _verify_hash(available_arrays, expected_arrays_hash)
    if arrays_path.exists():
        _verify_hash(arrays_path, expected_arrays_hash)
    if result_path.exists():
        _verify_hash(result_path, _sha256_file(manifest))
    published_arrays = False
    try:
        if not arrays_path.exists():
            os.link(staged_arrays, arrays_path)
            published_arrays = True
        if not result_path.exists():
            os.link(staged_result, result_path)
    except BaseException:
        if published_arrays:
            arrays_path.unlink(missing_ok=True)
        raise
    staged_arrays.unlink(missing_ok=True)
    staged_result.unlink(missing_ok=True)
    pending.rmdir()
    return payload


def _write_artifacts(
    result: dict[str, Any],
    arrays: dict[str, Any],
    *,
    result_path: Path = OUTPUT_PATH,
    arrays_path: Path = ARRAYS_PATH,
) -> None:
    """Stage a complete pair, then publish NPZ and commit JSON without replacement."""
    if result.get("schema") != RESULT_SCHEMA:
        raise ValueError("refusing to write a non-v2 result")
    if result_path.parent != arrays_path.parent:
        raise ValueError("v2 result and sidecar must share a directory")
    pending = _pending_artifacts_path(result_path)
    if result_path.exists() or arrays_path.exists() or pending.exists():
        raise FileExistsError("refusing to overwrite P5-A-v2 artifacts or a pending publication")
    json.dumps(result, allow_nan=False)
    np = importlib.import_module("numpy")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="p5a_v2_artifacts_", dir=result_path.parent))
    staged = False
    try:
        temporary_arrays = temporary / arrays_path.name
        temporary_result = temporary / result_path.name
        with temporary_arrays.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        metadata = {
            "result_json": _artifact_path(result_path),
            "array_sidecar": _artifact_path(arrays_path),
            "array_sidecar_sha256": _sha256_file(temporary_arrays),
        }
        payload = json.dumps({**result, "artifacts": metadata}, indent=2,
                             sort_keys=True, allow_nan=False) + "\n"
        temporary_result.write_text(payload, encoding="utf-8")
        # Rename a complete directory before publishing either final file. A
        # terminated process leaves both inputs available for verified recovery.
        os.rename(temporary, pending)
        temporary = pending
        staged = True
        _recover_artifacts(result_path=result_path, arrays_path=arrays_path)
        result["artifacts"] = metadata
    finally:
        if not staged and temporary.exists():
            for staged_file in temporary.iterdir():
                staged_file.unlink()
            temporary.rmdir()


def _result_base(protocol: dict[str, Any], hashes: dict[str, str], reference: Any) -> dict[str, Any]:
    return {
        "schema": RESULT_SCHEMA,
        "phase": "P5-A-v2",
        "status": "running",
        "estimator": "N4SID_only",
        "authorization": {
            "pilot_authorized_by_user": True,
            "scope": "lambda=0.1 N4SID pilot and predeclared precision planning only",
            "confirmatory_execution_authorized": False,
            "protocol_global_execution_authorized_field_unchanged": protocol["execution_authorized"],
        },
        "protocol": {
            "path": str(PROTOCOL_PATH.relative_to(ROOT)),
            "sha256": hashes[str(PROTOCOL_PATH.relative_to(ROOT))],
            "status": protocol["status"],
            "independent_review": protocol["independent_review"],
        },
        "release_manifest_sha256": _sha256_file(RELEASE_PATH),
        "source_hashes": hashes,
        "execution_environment": {
            "numpy_version": reference.np.__version__,
            "scipy_version": reference.scipy.__version__,
            "blas_thread_limit": reference.BLAS_THREAD_LIMIT,
            "optimizer_calls": 0,
            "progress_file": str(PROGRESS_PATH.relative_to(ROOT)),
        },
        "pilot_design": {
            **protocol["training_design"],
            "lambda": reference.LAMBDA,
            "horizons": list(reference.HORIZONS),
            "origins_relative_to_transition_10000": list(reference.ORIGINS),
            "forecast_draws": reference.FORECAST_DRAWS,
            "forecast_score_batches": reference.BATCHES,
            "test_paths_crossed_with_training_bundles": True,
        },
        "seed_manifest": {
            "generator": "NumPy PCG64",
            "seed_formulae": protocol["seed_manifest"],
            "optimizer_seed_values_generated": False,
            "precision_planning_seed_values_used": False,
            "precision_planning_seed_value_count_used": 0,
            "confirmatory_seeds_generated": False,
        },
        "confirmatory": {
            "status": "not_run",
            "training_fits_run": 0,
            "confirmatory_seed_namespace_generated": False,
            "user_authorization_required": True,
        },
    }


def _v2_metric_name(name: str) -> str:
    return (name.replace("learned", "n4sid")
            .replace("remaining_history_gap_N", "remaining_history_gap_n4sid_N")
            .replace("gap_reduction_4_to_32/", "gap_reduction_4_to_32_n4sid/"))


def _score_model(
    reference: Any,
    observer: Any,
    model: dict[str, Any],
    observations: Any,
    controls: Any,
    prehistory: Any,
    origins: tuple[int, ...],
    horizons: tuple[int, ...],
    normals: Any,
    *,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Evaluate both conditioning sets on the same observations and fixed draws."""
    np = reference.np
    means, covariance_sequence, origin_covariances, deterministic = observer.filter_paths(
        model, observations, controls, prehistory, origins,
        progress_callback=progress_callback,
    )
    current_cov, cross_cov, gamma0, inverse, rank = observer.stationary_output_conditionals(
        model, horizons,
    )
    full_cov = observer.forecast_covariances(model, origin_covariances, origins, horizons)
    deterministic_output = deterministic[:-1] @ model["C"].T + controls @ model["D"].T
    n_paths, _, output_dimension = observations.shape
    scores = np.empty((2, n_paths, len(origins), len(horizons), reference.BATCHES))
    coverage = np.zeros((2, 2, n_paths, len(horizons), output_dimension))
    for path_id in range(n_paths):
        for origin_index, origin in enumerate(origins):
            observed = observations[path_id, origin - 1]
            current_means = observer.forecast_means_current(
                inverse, cross_cov, deterministic_output, observed, origin, horizons,
            )
            history_means = observer.forecast_means_history(
                model, means[path_id, origin], origin, controls, horizons,
            )
            for horizon_index, horizon in enumerate(horizons):
                target = observations[path_id, origin + horizon - 1]
                for condition, forecast_mean, forecast_covariance in (
                    (0, current_means[horizon], current_cov[horizon_index]),
                    (1, history_means[horizon], full_cov[origin_index, horizon_index]),
                ):
                    scores[condition, path_id, origin_index, horizon_index] = reference._energy_score_batches(
                        forecast_mean, forecast_covariance, target,
                        normals[path_id, origin_index, horizon_index],
                    )
                    sd = np.sqrt(np.diag(forecast_covariance))
                    error = np.abs(target - forecast_mean)
                    for coverage_index, z in enumerate(reference.COVERAGE_Z.values()):
                        coverage[coverage_index, condition, path_id, horizon_index] += error <= z * sd
        if progress_callback is not None and (path_id + 1) % 4 == 0:
            progress_callback({"event": "scoring_progress", "paths_completed": path_id + 1,
                               "paths_total": n_paths})
    if not np.all(np.isfinite(scores)):
        raise FloatingPointError("non-finite observable-Y Energy Score")
    return {
        "scores": scores,
        "coverage50": coverage[0] / len(origins),
        "coverage90": coverage[1] / len(origins),
        "current_covariance": current_cov,
        "full_history_covariance": full_cov,
        "stationary_output_support_rank": rank,
        "stationary_output_covariance": gamma0,
        "state_means": means,
        "state_covariances": covariance_sequence,
        "deterministic_states": deterministic,
    }


def run_pilot(*, authorized_pilot: bool = False) -> dict[str, Any]:
    if not authorized_pilot:
        raise PermissionError("explicit P5-A-v2 pilot authorization is required")
    protocol, hashes = validate_release()
    recovered = _recover_artifacts(expected_release_sha256=_sha256_file(RELEASE_PATH))
    if recovered is not None:
        _write_progress({"status": recovered["status"], "phase": "artifact_writing",
                         "event": "pilot_artifacts_recovered", "training_fits_rerun": False})
        return recovered
    if OUTPUT_PATH.exists() or ARRAYS_PATH.exists():
        raise FileExistsError("refusing to rerun or overwrite the P5-A-v2 pilot")
    _write_progress({"phase": "input_validation", "event": "reviewed_package_verified"})
    reference, observer, np = _load_tools()
    _, p2c, systems, dependency_hashes = reference._load_inputs()
    hashes.update(dependency_hashes)
    result = _result_base(protocol, hashes, reference)
    truth, sigma_z_squared, prior_r = reference._truth_model(p2c, systems)
    global_controls = reference._control_schedule()
    prehistory = global_controls[:10_000]
    controls = global_controls[10_000:10_000 + reference.TRANSITIONS]
    deterministic_h = reference.p4b._deterministic_means(systems)
    deterministic_y = deterministic_h[1:] @ systems["projection"].T
    truth_autocovariance = reference._output_autocovariances(truth, 64)
    truth_deterministic_state = deterministic_h[:, :reference.STATE_DIMENSION]
    train_process, train_measurement, test_process, test_measurement = reference._generate_seed_lists()
    path_seeds = train_process + train_measurement + test_process + test_measurement
    if len(path_seeds) != len(set(path_seeds)) or any(not 0 <= seed <= 0xFFFFFFFF for seed in path_seeds):
        raise RuntimeError("P5-A-v2 path seed namespaces are invalid")
    result["seed_manifest"]["path_seed_values"] = {
        "training_process": train_process, "training_measurement": train_measurement,
        "test_process": test_process, "test_measurement": test_measurement,
    }
    fit_records: list[list[dict[str, Any]]] = []
    models: list[list[dict[str, Any] | None]] = []
    similarity_maps = np.full((reference.TRAINING_BUNDLES, 3, 21, 21), np.nan)
    covariance_differences = np.full((reference.TRAINING_BUNDLES, 3, 65, 14, 14), np.nan)
    failures: list[dict[str, Any]] = []
    numeric_errors = (FloatingPointError, np.linalg.LinAlgError, ValueError)
    for bundle_id in range(reference.TRAINING_BUNDLES):
        lo, hi = bundle_id * 32, (bundle_id + 1) * 32
        training_y, _, digest = reference._generate_paths(
            systems, deterministic_h, train_process[lo:hi], train_measurement[lo:hi],
            sigma_z_squared, include_true_state=False,
            progress_callback=lambda event: _write_progress({**event, "bundle_id": bundle_id}),
        )
        # These oracle states are evaluator-only; never passed to the learner.
        oracle_train, _, _, _ = observer.filter_paths(truth, training_y, controls, prehistory)
        records, bundle_models = [], []
        for size_index, size in enumerate(reference.TRAINING_SIZES):
            def progress(event: dict[str, Any]) -> None:
                _write_progress({**event, "bundle_id": bundle_id, "training_size": size})
            model, record = observer.fit_n4sid_observer(training_y[:size], controls, progress_callback=progress)
            record.update({"bundle_id": bundle_id, "training_size": size,
                           "training_size_index": size_index,
                           "training_observation_sha256": hashlib.sha256(
                               np.ascontiguousarray(training_y[:size]).view(np.uint8)).hexdigest()})
            if model is not None:
                try:
                    learned_train, _, _, deterministic = observer.filter_paths(
                        model, training_y[:size], controls, prehistory, progress_callback=progress,
                    )
                    # All forecast covariances are validated before test generation.
                    observer.stationary_output_conditionals(model, reference.HORIZONS)
                except numeric_errors as error:
                    record.update({"fit_succeeded": False,
                                   "failure": f"training_observer: {type(error).__name__}: {error}"})
                    model = None
            if model is None:
                failures.append({"bundle_id": bundle_id, "training_size": size,
                                 "stage": "training", "failure": record["failure"]})
            else:
                transform, alignment = reference._fit_similarity(
                    learned_train, deterministic, oracle_train[:size], truth_deterministic_state,
                )
                record["representation_alignment"] = alignment
                if transform is not None:
                    similarity_maps[bundle_id, size_index] = transform
                observable_fit, difference = reference._observable_fit(
                    model, truth, deterministic_y, prehistory, controls, truth_autocovariance,
                )
                record["observable_fit"] = observable_fit
                covariance_differences[bundle_id, size_index] = difference
                del learned_train
            records.append(record)
            bundle_models.append(model)
        fit_records.append(records)
        models.append(bundle_models)
        result.setdefault("training_bundle_observation_sha256", []).append(digest)
        _write_progress({"phase": "training", "event": "training_bundle_complete",
                         "bundle_id": bundle_id, "fits_completed": (bundle_id + 1) * 3})
        del training_y, oracle_train
    result["training_fits"] = fit_records
    result["observable_fit_error"] = reference._observable_bundle_summary(
        fit_records, covariance_differences, truth_autocovariance,
    )
    shapes = {"A": (21, 21), "B": (21, 2), "C": (14, 21), "D": (14, 2),
              "Q": (21, 21), "N": (21, 14), "R": (14, 14), "Omega": (35, 35)}
    arrays = {f"fitted_{key}": np.full((reference.TRAINING_BUNDLES, 3, *shape), np.nan)
              for key, shape in shapes.items()}
    for bundle_id, bundle_models in enumerate(models):
        for size_index, model in enumerate(bundle_models):
            if model is not None:
                for key in shapes:
                    arrays[f"fitted_{key}"][bundle_id, size_index] = model[key]
    arrays.update({"representation_maps": similarity_maps,
                   "observable_autocovariance_difference": covariance_differences})
    if failures:
        return _finish_failure(result, arrays, failures, test_paths_generated=False)
    test_y, test_r, digest = reference._generate_paths(
        systems, deterministic_h, test_process, test_measurement, sigma_z_squared,
        include_true_state=True,
        progress_callback=lambda event: _write_progress({**event, "phase": "test_path_generation"}),
    )
    origins, horizons = reference.ORIGINS, reference.HORIZONS
    normals = np.empty((reference.TEST_PATHS, len(origins), len(horizons), reference.FORECAST_DRAWS, 14))
    for path_id in range(reference.TEST_PATHS):
        for origin_index in range(len(origins)):
            for horizon_index in range(len(horizons)):
                normals[path_id, origin_index, horizon_index] = reference._common_forecast_normals(
                    path_id, origin_index, horizon_index,
                )
    oracle = _score_model(reference, observer, truth, test_y, controls, prehistory,
                          origins, horizons, normals, progress_callback=_write_progress)
    scores = np.full((8, reference.TRAINING_BUNDLES, reference.TEST_PATHS,
                      len(origins), len(horizons), reference.BATCHES), np.nan)
    coverage50 = np.full((8, reference.TRAINING_BUNDLES, reference.TEST_PATHS, len(horizons), 14), np.nan)
    coverage90 = np.full_like(coverage50, np.nan)
    for condition in (0, 1):
        scores[condition] = oracle["scores"][condition][None]
        coverage50[condition] = oracle["coverage50"][condition][None]
        coverage90[condition] = oracle["coverage90"][condition][None]
    current_covariances = np.full((reference.TRAINING_BUNDLES, 3, len(horizons), 14, 14), np.nan)
    full_covariances = np.full((reference.TRAINING_BUNDLES, 3, len(origins), len(horizons), 14, 14), np.nan)
    learned_rmse = np.full((reference.TRAINING_BUNDLES, 3, reference.TEST_PATHS, 21), np.nan)
    scale = np.sqrt(np.diag(prior_r))
    oracle_rmse = np.sqrt(np.mean(((oracle["state_means"][:, 1:] - test_r[:, 1:]) / scale) ** 2, axis=1))
    bayes_sd = np.sqrt(np.mean(np.diagonal(oracle["state_covariances"], axis1=1, axis2=2)[1:]
                               / np.diag(prior_r), axis=0))
    for bundle_id, bundle_models in enumerate(models):
        for size_index, model in enumerate(bundle_models):
            def progress(event: dict[str, Any]) -> None:
                _write_progress({**event, "phase": "n4sid_scoring", "bundle_id": bundle_id,
                                 "training_size": reference.TRAINING_SIZES[size_index]})
            try:
                scored = _score_model(reference, observer, model, test_y, controls, prehistory,
                                      origins, horizons, normals, progress_callback=progress)
            except numeric_errors as error:
                failures.append({"bundle_id": bundle_id, "training_size": reference.TRAINING_SIZES[size_index],
                                 "stage": "evaluation", "failure": f"{type(error).__name__}: {error}"})
                continue
            current_index, history_index = 2 + size_index, 5 + size_index
            for condition, index in ((0, current_index), (1, history_index)):
                scores[index, bundle_id] = scored["scores"][condition]
                coverage50[index, bundle_id] = scored["coverage50"][condition]
                coverage90[index, bundle_id] = scored["coverage90"][condition]
            current_covariances[bundle_id, size_index] = scored["current_covariance"]
            full_covariances[bundle_id, size_index] = scored["full_history_covariance"]
            transform = similarity_maps[bundle_id, size_index]
            if np.all(np.isfinite(transform)):
                centered = scored["state_means"][:, 1:] - scored["deterministic_states"][None, 1:]
                mapped = truth_deterministic_state[None, 1:] + centered @ transform.T
                learned_rmse[bundle_id, size_index] = np.sqrt(
                    np.mean(((mapped - test_r[:, 1:]) / scale) ** 2, axis=1))
            del scored
    arrays.update({"held_out_test_observations": test_y, "energy_score_batches": scores,
                   "forecast_current_covariance": current_covariances,
                   "forecast_full_history_covariance": full_covariances,
                   "oracle_current_covariance": oracle["current_covariance"],
                   "oracle_full_history_covariance": oracle["full_history_covariance"],
                   "marginal_coverage50_by_path": coverage50, "marginal_coverage90_by_path": coverage90})
    result["test_observation_sha256"] = digest
    if failures:
        return _finish_failure(result, arrays, failures, test_paths_generated=True)
    summaries, bootstrap_arrays, oracle_gate = reference._bootstrap_metrics(scores, progress_callback=_write_progress)
    summaries = {_v2_metric_name(name): value for name, value in summaries.items()}
    energy_summary, coverage_summary = reference._score_summary(scores, coverage50, coverage90)
    primary_names = ("delta_history_oracle/h1", "delta_history_n4sid_N32/h1",
                     "gap_reduction_4_to_32_n4sid/h1")
    primary = {name: summaries[name] for name in primary_names}
    crossed_outcomes = np.stack(((scores[4, :, :, :, 0] - scores[7, :, :, :, 0]).mean(axis=2),
                                (scores[5, :, :, :, 0] - scores[7, :, :, :, 0]).mean(axis=2)), axis=-1)
    precision = {"status": "skipped_oracle_gate_failed"}
    if oracle_gate["lower_95_percentile_bound"] > 0.0:
        precision = reference._precision_planning(crossed_outcomes, oracle_gate["lower_95_percentile_bound"],
                                                  progress_callback=_write_progress)
        for item in precision.get("grid_results", []):
            item["null_coverage"] = {_v2_metric_name(name): value for name, value in item["null_coverage"].items()}
    planning_complete = precision.get("status") == "completed"
    result["seed_manifest"].update({"precision_planning_seed_values_used": planning_complete,
                                    "precision_planning_seed_value_count_used": reference.PLANNING_REPLICATES if planning_complete else 0})
    no_go = oracle_gate["lower_95_percentile_bound"] <= 0.0 or not precision.get("meets_precision_rule", False)
    result.update({
        "status": "complete", "test_paths_generated": True, "fit_failure_count": 0, "fit_failures": [],
        "reference_variance_sigma_Z_squared": sigma_z_squared,
        "oracle_gate": {**oracle_gate, "passed": oracle_gate["lower_95_percentile_bound"] > 0.0},
        "energy_score_summary": {_v2_metric_name(name): value for name, value in energy_summary.items()},
        "paired_contrast_summary": summaries,
        "forecast_marginal_coverage": {_v2_metric_name(name): value for name, value in coverage_summary.items()},
        "forecast_covariance_support": {"oracle_stationary_output_support_rank": oracle["stationary_output_support_rank"],
                                        "positive_lambda_expected_rank": 14, "no_covariance_jitter": True},
        "representation_alignment": reference._state_diagnostic_summary(
            learned_rmse,
            np.broadcast_to(oracle_rmse[None, None], learned_rmse.shape),
            np.broadcast_to(bayes_sd[None, None, None], learned_rmse.shape),
        ),
        "precision_planning": precision,
        "pilot_primary_gate": {"metrics": primary, "joint_pass": all(
            item["two_sided_95_crossed_bootstrap_interval"][0] > 0.0 for item in primary.values())},
        "pilot_go_no_go": "NO_GO_ORACLE_OR_PRECISION_RULE_NOT_MET" if no_go else "ORACLE_AND_PRECISION_GATES_PASS_CONFIRMATION_REQUIRES_SEPARATE_AUTHORIZATION",
        "primary_claim": "pilot-only descriptive intervals; no confirmatory inference; pilot paths excluded from confirmation",
    })
    arrays.update({"n4sid_mapped_state_rmse_by_coordinate": learned_rmse,
                   "oracle_state_rmse_by_coordinate": oracle_rmse,
                   "oracle_bayes_state_sd_by_coordinate": bayes_sd})
    arrays.update({f"paired_metric_bootstrap_{_v2_metric_name(name).replace('/', '_')}": value
                   for name, value in bootstrap_arrays.items()})
    _write_artifacts(result, arrays)
    _write_progress({"status": "complete", "phase": "artifact_writing", "event": "pilot_complete"})
    return result


def _finish_failure(result: dict[str, Any], arrays: dict[str, Any], failures: list[dict[str, Any]],
                    *, test_paths_generated: bool) -> dict[str, Any]:
    result.update({"status": "protocol_failure", "test_paths_generated": test_paths_generated,
                   "fit_failure_count": len(failures), "fit_failures": failures,
                   "oracle_gate": {"status": "not_run_due_observer_failure"},
                   "precision_planning": {"status": "not_run_due_observer_failure"},
                   "pilot_go_no_go": "NO_GO_PROTOCOL_FAILURE",
                   "primary_claim": "not estimable; observer or forecast validation failed; no replacement fits"})
    _write_artifacts(result, arrays)
    _write_progress({"status": "protocol_failure", "event": "pilot_artifacts_written"})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-release", action="store_true",
                      help="verify frozen review and source hashes only; no paths or fitting")
    mode.add_argument("--authorized-pilot", action="store_true",
                      help="acknowledge separate explicit user authorization for the v2 pilot only")
    args = parser.parse_args()
    if args.check_release:
        _, hashes = validate_release()
        print(json.dumps({"status": "release_verified", "execution_started": False,
                          "reviewed_artifact_count": len(hashes)}, sort_keys=True))
        return
    try:
        result = run_pilot(authorized_pilot=args.authorized_pilot)
    except (Exception, KeyboardInterrupt) as error:
        if _RUN_STARTED is not None:
            _write_progress({**_LAST_PROGRESS, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                             "event": "pilot_failed", "error_type": type(error).__name__, "error": str(error)})
        raise
    print(json.dumps({"status": result["status"], "pilot_go_no_go": result["pilot_go_no_go"],
                      "confirmatory_execution_authorized": False, "result": result["artifacts"]["result_json"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()

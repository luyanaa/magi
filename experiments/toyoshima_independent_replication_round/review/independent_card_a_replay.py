"""Independent bounded one-step replay for the released record-4 Card A run.

This reader is intentionally separate from the producer and sealed scorer. It
verifies the frozen source/input contract before loading the calcium payload,
then uses only saved model arrays, record-4 observations, and stored u_nom.
"""
from __future__ import annotations

import os

# Set native thread limits before importing NumPy/SciPy.
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _name in _THREAD_VARS:
    os.environ[_name] = "1"

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments" / "toyoshima_independent_replication_round"
OLD = ROOT / "experiments" / "toyoshima_closure_pilot_round"
DATA = ROOT.parent / "data_ladder" / "c_elegans_salt"
RUN_ID = "record4_cardA_20261112"
RUN_DIR = ROUND / "runs" / RUN_ID
OUTPUT = ROUND / "review" / "independent_replay_record4_cardA.json"

PINNED = {
    "protocol_sha256": "dc68ad31d080115ed2f8dba9ac6e33ca237d00559411cb01213e25b262b2fdf9",
    "source_bundle_sha256": "84f8bf21ea2cf81a02a74dee10dc5a0b3a719eea8a2c49685ba2155116fd1b42",
    "preflight_sha256": "c0015ce0b3b716245a77ec8105410a0189ec43b75131493072063c51a47707c7",
    "runner_sha256": "12c879a8a3812904e32f30cd97986a6d7c686daa40a1a27c630e914d725cebaf",
    "engine_sha256": "e119304a44716b8847e46c932b5bc129cb516c67485d54c260ac455e568772fd",
    "serializer_sha256": "dd6fef4e4708b3433adc73c8fa1c004587e9800cfab459948cb8fea960237ec6",
    "card_A_sha256": "a19e945ba226b4fdaaea8098d89d8397ced3ce76cb6449fc881af54db4eab3b7",
    "frozen_models_json_sha256": "0d508e8637fe4c4cd220b63622b583867341b4ef350a298e52815452e0fe8bce",
    "frozen_models_npz_sha256": "5c78c0cef57bf5f99781aa6f40dc65a0327cc83734eabdf165e3f6cb6953e33d",
}
MODEL_ORDER = ("phase_only", "current_phase", "history_arx")
MODEL_INDEX = {name: index for index, name in enumerate(MODEL_ORDER)}
ALPHAS = (0.01, 0.1, 1.0)
BASE_SEED = 20261112
ENERGY_DRAWS = 32
SCORE_ATOL = 1e-8


class ReplayError(RuntimeError):
    """A pinned input/artifact contract or independent replay check failed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_fingerprint(path: Path) -> dict[str, Any]:
    return {"sha256": _sha256(path), "bytes": int(path.stat().st_size)}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReplayError(message)


def _close(a: float, b: float, *, atol: float = SCORE_ATOL) -> bool:
    return bool(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=atol))


def _numeric_sha256(values: np.ndarray, dtype: str = "<f8") -> str:
    canonical = np.asarray(values, dtype=np.dtype(dtype), order="C")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _source_and_input_receipts(protocol: dict[str, Any], preflight: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    protocol_path = ROUND / "protocol.json"
    preflight_path = ROUND / "preflight_record4.json"
    protocol_sha = _sha256(protocol_path)
    preflight_sha = _sha256(preflight_path)
    _require(protocol_sha == PINNED["protocol_sha256"], "frozen protocol SHA mismatch")
    _require(preflight_sha == PINNED["preflight_sha256"], "frozen preflight SHA mismatch")

    components = preflight["source_identity"]["components"]
    component_paths = {
        "independent_runner": ROUND / "independent_replication.py",
        "card_a_engine": OLD / "pilot_core.py",
        "model_serializer": OLD / "run_pilot.py",
    }
    expected_components = {
        "independent_runner": PINNED["runner_sha256"],
        "card_a_engine": PINNED["engine_sha256"],
        "model_serializer": PINNED["serializer_sha256"],
    }
    for name, path in component_paths.items():
        current = _sha256(path)
        _require(current == expected_components[name], f"pinned source component changed: {name}")
        _require(components[name]["sha256"] == current, f"preflight source component mismatch: {name}")

    canonical_components = json.dumps(components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    source_bundle_sha = hashlib.sha256(canonical_components).hexdigest()
    _require(source_bundle_sha == PINNED["source_bundle_sha256"], "source bundle SHA mismatch")
    _require(preflight["source_identity"]["source_bundle_sha256"] == source_bundle_sha, "preflight source bundle receipt mismatch")

    input_paths = {name: DATA / relative for name, relative in protocol["source"]["paths"].items()}
    actual_inputs = {name: _file_fingerprint(path) for name, path in input_paths.items()}
    expected_inputs = protocol["source"]["input_hashes"]
    _require(actual_inputs == expected_inputs, "current source inputs differ from frozen protocol hashes/byte counts")
    _require(actual_inputs == preflight["full_file_sha256_and_bytes"], "current source inputs differ from preflight hashes/byte counts")
    _require(preflight["real_target_payload_evaluated"] is False, "metadata preflight claims target evaluation")
    _require(preflight["neural_numeric_payload_decoded"] is False, "metadata preflight crossed the neural-payload boundary")
    return {
        "protocol_sha256": protocol_sha,
        "source_bundle_sha256": source_bundle_sha,
        "preflight_sha256": preflight_sha,
        "source_components": {name: actual for name, actual in expected_components.items()},
    }, actual_inputs


def _cycle_edges(n_frames: int, first_frame: float, half_period_frames: float) -> np.ndarray:
    full_period = 2.0 * float(half_period_frames)
    count = int(math.floor((float(n_frames) - float(first_frame)) / full_period))
    return np.asarray(
        [math.floor(float(first_frame) + k * full_period) for k in range(count + 1)],
        dtype=np.int64,
    )


def _one_step_origins(edges: np.ndarray, cycle_start: int, cycle_stop: int, buffer_length: int) -> np.ndarray:
    target_start = int(edges[cycle_start])
    target_stop = int(edges[cycle_stop])
    start = max(int(buffer_length) - 1, target_start - 1)
    stop = min(target_stop - 1, target_stop - 1)
    if stop <= start:
        return np.empty(0, dtype=np.int64)
    return np.arange(start, stop, dtype=np.int64)


def _phase_features(
    target_frames: np.ndarray,
    stimulus: np.ndarray,
    first_frame: float,
    half_period_frames: float,
) -> np.ndarray:
    frames = np.asarray(target_frames, dtype=np.int64).reshape(-1)
    phase = 2.0 * np.pi * (frames.astype(np.float64) - float(first_frame)) / (2.0 * float(half_period_frames))
    columns: list[np.ndarray] = [np.asarray(stimulus[frames], dtype=np.float64)]
    for harmonic in range(1, 5):
        columns.append(np.sin(harmonic * phase))
        columns.append(np.cos(harmonic * phase))
    return np.column_stack(columns)


def _raw_features(
    y: np.ndarray,
    origins: np.ndarray,
    model_name: str,
    lags: np.ndarray,
    stimulus: np.ndarray,
    first_frame: float,
    half_period_frames: float,
    buffer_length: int,
) -> np.ndarray:
    origins = np.asarray(origins, dtype=np.int64)
    target_frames = origins + 1
    _require(np.all(origins >= buffer_length - 1), f"{model_name}: origin lacks complete native buffer")
    if model_name == "phase_only":
        state = np.empty((origins.size, 0), dtype=np.float64)
    elif model_name == "current_phase":
        state = np.asarray(y[origins, :], dtype=np.float64)
    elif model_name == "history_arx":
        indices = origins[:, None] - lags[None, :]
        _require(np.all(indices >= 0), "history tap reaches before the stored record")
        state = np.asarray(y[indices, :], dtype=np.float64).reshape(origins.size, -1)
    else:
        raise ReplayError(f"unexpected one-step model family: {model_name}")
    return np.column_stack((state, _phase_features(target_frames, stimulus, first_frame, half_period_frames)))


def _predict_mean(raw_features: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    standardized = (np.asarray(raw_features, dtype=np.float64) - model["x_mean"]) / model["x_scale"]
    return model["beta"][0] + standardized @ model["beta"][1:]


def _joint_log_score(target: np.ndarray, mean: np.ndarray, lower: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    residual = np.asarray(target, dtype=np.float64) - np.asarray(mean, dtype=np.float64)
    whitened = solve_triangular(lower, residual.T, lower=True, check_finite=True)
    mahalanobis2 = np.sum(whitened * whitened, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(lower)))
    dimension = residual.shape[1]
    log_score = -0.5 * (dimension * np.log(2.0 * np.pi) + logdet + mahalanobis2)
    return log_score, mahalanobis2


def _energy_scores(
    target: np.ndarray,
    mean: np.ndarray,
    lower: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Compute the fixed 32-draw Gaussian energy score with an unbiased U term."""
    target = np.asarray(target, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    dimension = target.shape[1]
    normal = np.random.default_rng(seed).standard_normal((ENERGY_DRAWS, dimension))
    draws = normal @ lower.T

    left, right = np.triu_indices(ENERGY_DRAWS, k=1)
    draw_differences = draws[left] - draws[right]
    pair_mean = float(np.mean(np.sqrt(np.sum(draw_differences * draw_differences, axis=1))))

    scores = np.empty(target.shape[0], dtype=np.float64)
    for start in range(0, target.shape[0], 64):
        stop = min(start + 64, target.shape[0])
        differences = mean[start:stop, None, :] + draws[None, :, :] - target[start:stop, None, :]
        distances = np.sqrt(np.sum(differences * differences, axis=2))
        scores[start:stop] = np.mean(distances, axis=1) - 0.5 * pair_mean
    return scores, pair_mean


def _score_fold_model(
    *,
    y: np.ndarray,
    stimulus: np.ndarray,
    edges: np.ndarray,
    fold_index: int,
    fold_spec: dict[str, Any],
    model_name: str,
    model: dict[str, np.ndarray],
    first_frame: float,
    half_period_frames: float,
    buffer_length: int,
) -> dict[str, Any]:
    held_start, held_stop = (int(value) for value in fold_spec["heldout_cycles"])
    origins = _one_step_origins(edges, held_start, held_stop, buffer_length)
    frames = origins + 1
    expected_origin_count = int(edges[held_stop]) - int(edges[held_start])
    _require(origins.size == expected_origin_count, f"{model_name}: one-step support count is not complete")
    _require(np.all(frames >= edges[held_start]) and np.all(frames < edges[held_stop]), f"{model_name}: target escaped held-out interval")
    _require(np.all(origins + 1 < edges[held_stop]), f"{model_name}: target crossed strict cutoff")

    target = np.asarray(y[frames, :], dtype=np.float64)
    features = _raw_features(y, origins, model_name, model["lags"], stimulus, first_frame, half_period_frames, buffer_length)
    mean = _predict_mean(features, model)
    finite_mean_rows = np.isfinite(mean).all(axis=1)
    finite_target_rows = np.isfinite(target).all(axis=1)
    _require(bool(np.all(finite_mean_rows)), f"{model_name}: nonfinite forecast row; no survivor result accepted")
    _require(bool(np.all(finite_target_rows)), f"{model_name}: nonfinite held-out target row")
    _require(bool(np.isfinite(features).all()), f"{model_name}: nonfinite feature row")

    lower = np.linalg.cholesky(model["covariance"])
    log_score, mahalanobis2 = _joint_log_score(target, mean, lower)
    energy, pair_mean = _energy_scores(
        target,
        mean,
        lower,
        BASE_SEED + 10_000 + fold_index * 100 + MODEL_INDEX[model_name],
    )
    _require(bool(np.isfinite(log_score).all() and np.isfinite(energy).all() and np.isfinite(mahalanobis2).all()), f"{model_name}: nonfinite score row")

    cycle_ids = np.searchsorted(edges, frames, side="right") - 1
    cycle_scores: dict[str, Any] = {}
    for cycle in np.unique(cycle_ids):
        mask = cycle_ids == cycle
        cycle_scores[str(int(cycle))] = {
            "n_forecasts": int(np.count_nonzero(mask)),
            "mean_joint_log_score": float(np.mean(log_score[mask])),
            "mean_joint_nll_nats_per_vector": float(-np.mean(log_score[mask])),
            "mean_nll_nats_per_new_coordinate": float(-np.mean(log_score[mask]) / target.shape[1]),
            "mean_energy_score_nats_over_full_vector": float(np.mean(energy[mask])),
        }

    coverage = {
        str(level): float(np.mean(mahalanobis2 <= chi2.ppf(level, target.shape[1])))
        for level in (0.5, 0.8, 0.9)
    }
    return {
        "n_forecasts": int(frames.size),
        "heldout_target_frame_range_half_open": [int(frames[0]), int(frames[-1]) + 1],
        "target_frame_sha256_int64": _numeric_sha256(frames, "<i8"),
        "full_vector_predictive_mean_sha256_float64": _numeric_sha256(mean),
        "joint_log_score_sha256_float64": _numeric_sha256(log_score),
        "energy_score_sha256_float64": _numeric_sha256(energy),
        "energy_seed": BASE_SEED + 10_000 + fold_index * 100 + MODEL_INDEX[model_name],
        "energy_normal_draw_count": ENERGY_DRAWS,
        "energy_pair_mean_u_term": pair_mean,
        "finite_rows": {
            "features": int(np.count_nonzero(np.isfinite(features).all(axis=1))),
            "means": int(np.count_nonzero(finite_mean_rows)),
            "targets": int(np.count_nonzero(finite_target_rows)),
            "joint_log_scores": int(np.count_nonzero(np.isfinite(log_score))),
            "energy_scores": int(np.count_nonzero(np.isfinite(energy))),
        },
        "mean_joint_log_score": float(np.mean(log_score)),
        "mean_joint_nll_nats_per_vector": float(-np.mean(log_score)),
        "mean_nll_nats_per_new_coordinate": float(-np.mean(log_score) / target.shape[1]),
        "mean_energy_score_nats_over_full_vector": float(np.mean(energy)),
        "joint_mahalanobis_ellipsoid_coverage_50_80_90": coverage,
        "per_cycle": cycle_scores,
    }


def _compare_one_step(independent: dict[str, Any], producer: dict[str, Any]) -> dict[str, Any]:
    differences: dict[str, float] = {}
    passed = True

    def compare(name: str, ours: float, theirs: Any) -> None:
        nonlocal passed
        if theirs is None:
            passed = False
            differences[name] = math.inf
            return
        delta = abs(float(ours) - float(theirs))
        differences[name] = delta
        if not _close(ours, float(theirs)):
            passed = False

    if int(independent["n_forecasts"]) != int(producer["n_forecasts"]):
        passed = False
        differences["n_forecasts_mismatch"] = float(abs(int(independent["n_forecasts"]) - int(producer["n_forecasts"])))
    compare("mean_joint_log_score", independent["mean_joint_log_score"], producer["mean_joint_log_score"])
    compare("mean_nll_nats_per_new_coordinate", independent["mean_nll_nats_per_new_coordinate"], producer["mean_nll_per_new_coordinate"])
    compare("mean_energy_score", independent["mean_energy_score_nats_over_full_vector"], producer["mean_energy_score"])

    for cycle, values in independent["per_cycle"].items():
        source = producer["per_cycle"].get(cycle)
        if source is None:
            passed = False
            differences[f"cycle_{cycle}_missing"] = math.inf
            continue
        if int(values["n_forecasts"]) != int(source["n_forecasts"]):
            passed = False
            differences[f"cycle_{cycle}_n_mismatch"] = float(abs(int(values["n_forecasts"]) - int(source["n_forecasts"])))
        compare(f"cycle_{cycle}_mean_joint_log_score", values["mean_joint_log_score"], source["mean_joint_log_score"])
        compare(f"cycle_{cycle}_mean_energy_score", values["mean_energy_score_nats_over_full_vector"], source["mean_energy_score"])

    source_coverage = producer["joint_coverage_ellipsoid"]
    for level, value in independent["joint_mahalanobis_ellipsoid_coverage_50_80_90"].items():
        compare(f"joint_coverage_{level}", value, source_coverage.get(level))
    return {
        "matches_within_tolerance": passed,
        "absolute_differences": differences,
        "comparison_tolerance": {"relative": 1e-10, "absolute": SCORE_ATOL},
    }


def _paired_effects(independent_folds: list[dict[str, Any]], producer_result: dict[str, Any]) -> dict[str, Any]:
    scores: dict[str, dict[str, dict[str, float]]] = {}
    for fold in independent_folds:
        for model_name in MODEL_ORDER:
            for cycle, values in fold["models"][model_name]["per_cycle"].items():
                scores.setdefault(cycle, {})[model_name] = values

    result: dict[str, Any] = {}
    producer_paired = producer_result["cycle_wise_paired_effects"]
    for comparator in ("phase_only", "current_phase"):
        rows = []
        for cycle in sorted(scores, key=int):
            values = scores[cycle]
            if "history_arx" not in values or comparator not in values:
                continue
            rows.append({
                "cycle": int(cycle),
                "history_minus_comparator_nll_nats_per_vector": values["history_arx"]["mean_joint_nll_nats_per_vector"] - values[comparator]["mean_joint_nll_nats_per_vector"],
                "history_minus_comparator_energy_score": values["history_arx"]["mean_energy_score_nats_over_full_vector"] - values[comparator]["mean_energy_score_nats_over_full_vector"],
            })
        source = producer_paired[comparator]
        source_rows = source["cycle_differences"]
        passed = len(rows) == len(source_rows)
        diffs: dict[str, float] = {}
        for ours, theirs in zip(rows, source_rows):
            if int(ours["cycle"]) != int(theirs["cycle"]):
                passed = False
                continue
            nll_delta = abs(ours["history_minus_comparator_nll_nats_per_vector"] - float(theirs["history_minus_comparator_nll"]))
            energy_delta = abs(ours["history_minus_comparator_energy_score"] - float(theirs["history_minus_comparator_energy"]))
            diffs[f"cycle_{ours['cycle']}_nll"] = nll_delta
            diffs[f"cycle_{ours['cycle']}_energy"] = energy_delta
            passed = passed and _close(ours["history_minus_comparator_nll_nats_per_vector"], theirs["history_minus_comparator_nll"])
            passed = passed and _close(ours["history_minus_comparator_energy_score"], theirs["history_minus_comparator_energy"])
        median_nll = float(np.median([row["history_minus_comparator_nll_nats_per_vector"] for row in rows])) if rows else math.nan
        median_energy = float(np.median([row["history_minus_comparator_energy_score"] for row in rows])) if rows else math.nan
        if source.get("median_history_minus_comparator_nll") is None or source.get("median_history_minus_comparator_energy") is None:
            passed = False
        else:
            diffs["median_nll"] = abs(median_nll - float(source["median_history_minus_comparator_nll"]))
            diffs["median_energy"] = abs(median_energy - float(source["median_history_minus_comparator_energy"]))
            passed = passed and _close(median_nll, source["median_history_minus_comparator_nll"])
            passed = passed and _close(median_energy, source["median_history_minus_comparator_energy"])
        result[comparator] = {
            "unit": "held-out cycle; descriptive paired effects only",
            "cycle_differences": rows,
            "median_history_minus_comparator_nll_nats_per_vector": median_nll,
            "median_history_minus_comparator_energy_score": median_energy,
            "matches_producer": passed,
            "absolute_differences_from_producer": diffs,
        }
    return result


def _audit_saved_support(
    *,
    fold_result: dict[str, Any],
    edges: np.ndarray,
    fold_index: int,
    buffer_length: int,
    fps: float,
) -> dict[str, Any]:
    held_start, held_stop = (int(value) for value in fold_result["heldout_cycles"])
    block_stop = int(edges[held_stop])
    horizons = tuple(dict.fromkeys((
        1,
        max(1, int(math.ceil(fps))),
        int(math.ceil(fps * 5.0)),
        int(math.ceil(fps * 10.0)),
        int(round(fps * 30.0)),
        int(round(fps * 60.0)),
    )))
    support_origins = [int(edges[cycle]) - 1 for cycle in range(held_start, held_stop)]
    support_origins = [origin for origin in support_origins if origin >= 0 and origin + 1 < block_stop]
    saved = fold_result["multi_horizon_free_run"]
    _require(saved["horizons_frames"] == list(horizons), f"fold {fold_index}: free-run horizon grid differs from frozen exact-fps rule")
    _require(saved["origins"] == support_origins, f"fold {fold_index}: free-run origin list differs from nominal-cycle support")
    _require(int(saved["n_origins"]) == len(support_origins), f"fold {fold_index}: free-run origin count mismatch")

    expected_counts = {
        str(horizon): sum(origin + horizon < block_stop for origin in support_origins)
        for horizon in horizons
    }
    models = saved["models"]
    expected_names = ("phase_only", "current_phase", "history_arx", "persistence")
    count_checks: dict[str, dict[str, Any]] = {}
    all_support_matched = True
    for name in expected_names:
        model = models[name]
        per_horizon = model["per_horizon"]
        for horizon in horizons:
            key = str(horizon)
            actual = int(per_horizon[key]["n_origin_scores"])
            expected = int(expected_counts[key])
            matched = actual == expected
            all_support_matched = all_support_matched and matched
            count_checks.setdefault(key, {})[name] = {"actual": actual, "expected": expected, "matches": matched}
            if expected and per_horizon[key].get("mean_energy_score") is None:
                all_support_matched = False

    history_diagnostics = models["history_arx"].get("path_diagnostics", [])
    history_status_counts: dict[str, int] = {}
    for diagnostic in history_diagnostics:
        status = str(diagnostic.get("status", "missing"))
        history_status_counts[status] = history_status_counts.get(status, 0) + 1
    expected_rollouts = len(support_origins)
    history_paths_complete = len(history_diagnostics) == expected_rollouts and history_status_counts == {"complete": expected_rollouts}
    q2 = fold_result["direct_vs_composed_two_frame"]
    q2_support: dict[str, Any] = {"status": q2.get("status"), "numerically_replayed": False}
    if q2.get("status") == "complete_full_joint_law":
        start = max(buffer_length - 1, int(edges[held_start]) - 1)
        stop = min(int(edges[held_stop]) - 2, int(edges[held_stop]) - 2)
        expected_q2_count = max(0, stop - start)
        q2_support.update({
            "new_target_dimension": int(q2["new_target_dimension"]),
            "saved_common_origin_count": int(q2["common_heldout_origin_count"]),
            "expected_common_origin_count": int(expected_q2_count),
            "support_matches": int(q2["common_heldout_origin_count"]) == expected_q2_count,
        })
    return {
        "horizons_frames": list(horizons),
        "origins": support_origins,
        "expected_origin_scores_by_horizon": expected_counts,
        "saved_support_counts": count_checks,
        "all_saved_model_support_counts_match": all_support_matched,
        "history_path_diagnostic_count": len(history_diagnostics),
        "history_path_status_counts": history_status_counts,
        "all_history_paths_report_complete": history_paths_complete,
        "free_run_scores_independently_replayed": False,
        "q2_support_audit": q2_support,
    }


def _load_saved_models(models_json_path: Path, models_npz_path: Path, result: dict[str, Any], protocol: dict[str, Any]) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    metadata = _read_json(models_json_path)
    _require(metadata.get("schema") == "toyoshima_closure_pilot_frozen_models_v1", "unexpected frozen model metadata schema")
    loaded: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    expected_lags = np.asarray(protocol["state_and_features"]["record6_lags_frames_from_current"], dtype=np.int64)
    with np.load(models_npz_path, allow_pickle=False) as archive:
        for fold_index in range(2):
            fold_key = str(fold_index)
            _require(fold_key in metadata["folds"], f"missing frozen model fold {fold_key}")
            specs = metadata["folds"][fold_key]
            loaded[fold_index] = {}
            result_fold = result["folds"][fold_index]
            for model_name in MODEL_ORDER:
                _require(model_name in specs, f"missing saved one-step model {model_name} in fold {fold_key}")
                spec = specs[model_name]
                _require(spec["kind"] == model_name and int(spec["width"]) == 1, f"saved model identity mismatch: {fold_key}/{model_name}")
                _require(int(spec["buffer_length"]) == int(protocol["state_and_features"]["buffer_length_frames"]), f"saved buffer length mismatch: {fold_key}/{model_name}")
                arrays = {field: np.asarray(archive[key]).copy() for field, key in spec["array_keys"].items()}
                required = {"x_mean", "x_scale", "beta", "covariance", "cholesky", "lags"}
                _require(required.issubset(arrays), f"saved model arrays incomplete: {fold_key}/{model_name}")
                arrays["lags"] = arrays["lags"].astype(np.int64, copy=False)
                _require(np.array_equal(arrays["lags"], expected_lags), f"frozen lag taps mismatch: {fold_key}/{model_name}")
                _require(arrays["covariance"].shape == (58, 58), f"covariance dimension mismatch: {fold_key}/{model_name}")
                _require(arrays["cholesky"].shape == (58, 58), f"saved Cholesky dimension mismatch: {fold_key}/{model_name}")
                _require(arrays["beta"].shape[1] == 58 and arrays["beta"].shape[0] == arrays["x_mean"].size + 1, f"coefficient shape mismatch: {fold_key}/{model_name}")
                _require(arrays["x_scale"].shape == arrays["x_mean"].shape, f"standardizer shape mismatch: {fold_key}/{model_name}")
                _require(np.all(arrays["x_scale"] > 0), f"nonpositive saved predictor scale: {fold_key}/{model_name}")
                _require(np.isfinite(arrays["x_mean"]).all() and np.isfinite(arrays["x_scale"]).all() and np.isfinite(arrays["beta"]).all() and np.isfinite(arrays["covariance"]).all(), f"nonfinite saved model parameter: {fold_key}/{model_name}")
                _require(float(spec["alpha"]) in ALPHAS, f"unexpected alpha outside frozen grid: {fold_key}/{model_name}")
                parameter_spec = result_fold["model_parameters"][model_name]
                _require(float(parameter_spec["alpha"]) == float(spec["alpha"]), f"model alpha receipt mismatch: {fold_key}/{model_name}")
                _require(parameter_spec["lags"] == expected_lags.tolist(), f"result lag receipt mismatch: {fold_key}/{model_name}")
                lower = np.linalg.cholesky(arrays["covariance"])
                _require(np.allclose(lower, arrays["cholesky"], rtol=1e-10, atol=1e-10), f"stored Cholesky does not factor saved covariance: {fold_key}/{model_name}")
                arrays["independent_cholesky_max_abs_diff"] = np.asarray(np.max(np.abs(lower - arrays["cholesky"])))
                loaded[fold_index][model_name] = arrays
    return loaded


def _run_replay() -> dict[str, Any]:
    protocol_path = ROUND / "protocol.json"
    preflight_path = ROUND / "preflight_record4.json"
    protocol = _read_json(protocol_path)
    preflight = _read_json(preflight_path)
    source_identity, actual_inputs = _source_and_input_receipts(protocol, preflight)

    run_started_path = RUN_DIR / "run_started.json"
    card_path = RUN_DIR / "card_A.json"
    models_json_path = RUN_DIR / "frozen_models.json"
    models_npz_path = RUN_DIR / "frozen_models.npz"
    _require(RUN_DIR.is_dir(), "released run directory is absent; wait for Parent completion handoff")
    for path in (run_started_path, card_path, models_json_path, models_npz_path):
        _require(path.is_file(), f"required complete-run artifact is absent: {path.name}")

    # Hash the immutable run receipt/bundle before loading saved model arrays or Y.
    artifact_hashes = {
        "run_started": _file_fingerprint(run_started_path),
        "card_A": _file_fingerprint(card_path),
        "frozen_models_json": _file_fingerprint(models_json_path),
        "frozen_models_npz": _file_fingerprint(models_npz_path),
    }
    _require(artifact_hashes["card_A"]["sha256"] == PINNED["card_A_sha256"], "Card A artifact SHA mismatch")
    _require(artifact_hashes["frozen_models_json"]["sha256"] == PINNED["frozen_models_json_sha256"], "frozen model metadata SHA mismatch")
    _require(artifact_hashes["frozen_models_npz"]["sha256"] == PINNED["frozen_models_npz_sha256"], "frozen model array SHA mismatch")
    run_started = _read_json(run_started_path)
    card = _read_json(card_path)
    _require(card.get("schema") == "toyoshima_independent_replication_card_a_receipt_v1", "unexpected Card A receipt schema")
    _require(card.get("status") == "complete" and card.get("target_evaluation") is True, "Card A receipt is not complete target evaluation")
    _require(card.get("run_id") == RUN_ID, "Card A run id differs from the released immutable run id")
    _require(card.get("protocol_sha256") == source_identity["protocol_sha256"], "Card A protocol receipt mismatch")
    _require(card.get("source_identity") == preflight["source_identity"], "Card A source identity differs from preflight")
    _require(card.get("preflight_sha256") == source_identity["preflight_sha256"], "Card A preflight receipt mismatch")
    _require(card.get("input_full_file_sha256_and_bytes") == actual_inputs, "Card A input hashes differ from verified local inputs")
    _require(card.get("literal_channel_count") == 58 and card.get("one_step_new_vector_dimension") == 58, "Card A does not report the full 58-coordinate panel")
    _require(card.get("direct_two_frame_new_vector_dimension") == 116, "Card A two-frame dimension receipt differs from 116")
    _require(card.get("all_literal_channels_retained") is True and card.get("cross_animal_parameter_or_channel_transfer") is False, "Card A panel/transfer receipt is inconsistent")
    _require(run_started.get("run_id") == RUN_ID, "run-start receipt run id mismatch")
    _require(run_started.get("protocol_sha256") == source_identity["protocol_sha256"], "run-start protocol receipt mismatch")
    _require(run_started.get("source_identity") == preflight["source_identity"], "run-start source identity mismatch")
    _require(run_started.get("preflight_sha256") == source_identity["preflight_sha256"], "run-start preflight receipt mismatch")
    _require(run_started.get("input_full_file_sha256_and_bytes") == actual_inputs, "run-start input hashes differ from verified inputs")

    result = card["result"]
    _require(result.get("status") == "complete" and result.get("target_evaluation") is True, "nested Card A result is not complete")
    _require(result.get("cycle_boundaries_frames") == protocol["chronology"]["cycle_boundaries_frames"], "nested result cycle edges mismatch protocol")
    expected_shapes = protocol["source"]["expected_signal_shape"]
    dimension = int(expected_shapes[0])
    n_frames = int(expected_shapes[1])
    source = protocol["source"]
    fps = float(source["rate_hz"])
    first_frame = float(source["analysis_phase_clock"]["first_frame_manifest_rounded"])
    half_period_frames = float(source["analysis_phase_clock"]["half_period_frames_manifest_rounded"])
    buffer_length = int(math.ceil(fps * 60.0)) + 1
    edges = _cycle_edges(n_frames, first_frame, half_period_frames)
    _require(dimension == 58 and buffer_length == 344, "frozen panel dimension or native buffer length changed")
    _require(edges.tolist() == protocol["chronology"]["cycle_boundaries_frames"], "independent analysis-phase cycle edges differ from frozen protocol")
    _require(len(edges) - 1 == 17, "analysis-phase clock no longer supports 17 complete cycles")
    labels_path = DATA / source["paths"]["labels"]
    labels = labels_path.read_text(encoding="utf-8").splitlines()
    _require(labels == source["expected_label_order"], "literal label order differs from frozen 58-channel contract")
    _require(len(labels) == dimension and len(set(labels)) == dimension, "literal label count or uniqueness differs from panel dimension")

    # Only after all five source hashes and run identities match may saved parameters and Y be loaded.
    frozen_models = _load_saved_models(models_json_path, models_npz_path, result, protocol)
    signal_path = DATA / source["paths"]["signal"]
    stimulus_path = DATA / source["paths"]["stimulus"]
    signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
    _require(list(signal.shape) == expected_shapes and str(signal.dtype) == source["expected_signal_dtype"], "verified calcium payload shape/dtype differs from protocol")
    y = signal.T
    _require(y.shape == (n_frames, dimension), "time-major replay array shape mismatch")
    stimulus_array = np.load(stimulus_path, allow_pickle=False)
    _require(list(stimulus_array.shape) == source["expected_stimulus_shape"] and str(stimulus_array.dtype) == source["expected_stimulus_dtype"], "verified stored nominal schedule shape/dtype differs from protocol")
    stimulus = np.asarray(stimulus_array[0], dtype=np.float64)
    _require(stimulus.shape == (n_frames,), "stored nominal input length mismatch")

    replay_folds: list[dict[str, Any]] = []
    comparison_checks: dict[str, Any] = {}
    support_checks: list[dict[str, Any]] = []
    for fold_index, fold_result in enumerate(result["folds"]):
        fold_spec = protocol["chronology"]["outer_folds"][fold_index]
        _require(fold_result["id"] == fold_spec["id"], f"outer fold order mismatch at {fold_index}")
        model_rows: dict[str, Any] = {}
        for model_name in MODEL_ORDER:
            independent = _score_fold_model(
                y=y,
                stimulus=stimulus,
                edges=edges,
                fold_index=fold_index,
                fold_spec=fold_result,
                model_name=model_name,
                model=frozen_models[fold_index][model_name],
                first_frame=first_frame,
                half_period_frames=half_period_frames,
                buffer_length=buffer_length,
            )
            producer_summary = fold_result["one_step"][model_name]
            comparison = _compare_one_step(independent, producer_summary)
            comparison_checks[f"fold_{fold_index}_{model_name}"] = comparison
            model_rows[model_name] = {**independent, "comparison_to_producer": comparison}
        replay_folds.append({
            "fold_index": fold_index,
            "fold_id": fold_result["id"],
            "heldout_cycles": fold_result["heldout_cycles"],
            "models": model_rows,
        })
        support_checks.append(_audit_saved_support(
            fold_result=fold_result,
            edges=edges,
            fold_index=fold_index,
            buffer_length=buffer_length,
            fps=fps,
        ))

    paired = _paired_effects(replay_folds, result)
    all_metric_matches = all(item["matches_within_tolerance"] for item in comparison_checks.values())
    all_paired_matches = all(item["matches_producer"] for item in paired.values())
    all_finite = all(
        model["finite_rows"][key] == model["n_forecasts"]
        for fold in replay_folds
        for model in fold["models"].values()
        for key in ("features", "means", "targets", "joint_log_scores", "energy_scores")
    )
    support_complete = all(
        item["all_saved_model_support_counts_match"] and item["all_history_paths_report_complete"]
        for item in support_checks
    )
    return {
        "schema": "toyoshima_independent_card_a_replay_v1",
        "status": "technical_replay_complete" if all_metric_matches and all_paired_matches and all_finite and support_complete else "technical_replay_mismatch_or_nonfinite_or_support_gap",
        "run_id": RUN_ID,
        "target_evaluation": True,
        "scientific_acceptance": "not_assessed",
        "independent_method": {
            "production_runner_or_scorer_imported": False,
            "production_fit_or_selection_imported_or_repeated": False,
            "old_record6_payload_or_model_loaded": False,
            "input_hashes_verified_before_calcium_decode": True,
            "analysis_phase_clock": {
                "fps": fps,
                "first_frame": first_frame,
                "half_period_frames": half_period_frames,
                "stored_u_nom_used_as_is": True,
            },
            "panel_dimension": dimension,
            "time_major_shape": [n_frames, dimension],
            "cycle_boundaries_frames": edges.tolist(),
            "outer_folds": protocol["chronology"]["outer_folds"],
            "history_lags": protocol["state_and_features"]["record6_lags_frames_from_current"],
            "gaussian_logpdf": "independent Cholesky-whitened residual quadratic plus log determinant",
            "gaussian_energy": "own Euclidean distances; 32 default_rng(seed) normal draws and the mean upper-triangle U-statistic pair distance; no helper offset",
            "energy_seed_formula": "20261112 + 10000 + fold_index*100 + model_index (model order phase_only,current_phase,history_arx)",
            "joint_coverage_recomputed": [0.5, 0.8, 0.9],
        },
        "pinned_hashes_and_run_artifacts": {
            "protocol_sha256": source_identity["protocol_sha256"],
            "source_bundle_sha256": source_identity["source_bundle_sha256"],
            "preflight_sha256": source_identity["preflight_sha256"],
            "source_components": source_identity["source_components"],
            "five_verified_input_hashes_and_bytes": actual_inputs,
            "run_artifact_hashes_and_bytes": artifact_hashes,
        },
        "replay_comparison": {
            "all_one_step_summaries_and_cycle_scores_match": all_metric_matches,
            "all_paired_cycle_effects_match": all_paired_matches,
            "all_prediction_and_score_rows_finite": all_finite,
            "tolerance": {"relative": 1e-10, "absolute": SCORE_ATOL},
            "folds": replay_folds,
            "history_minus_comparator_cycle_effects": paired,
        },
        "saved_diagnostic_support_audit": {
            "all_per_horizon_support_and_history_path_diagnostics_complete": support_complete,
            "folds": support_checks,
            "free_run_stochastic_paths_regenerated": False,
            "free_run_scores_independently_replayed": False,
            "direct_q2_or_composed_q2_numerically_replayed": False,
        },
        "independent_coverage_limits": [
            "One-step all-row full-vector means, 58D Gaussian joint log scores, 32-draw Gaussian energy scores, per-cycle summaries, paired effects, and 50/80/90% joint ellipsoid coverage are independently recomputed.",
            "CRPS, PIT, phase-bin coverage, randomized-rank coverage, free-run stochastic forecasts/scores, direct/composed 116D q2 numeric composition, and the stability solver are not independently replayed.",
            "Saved free-run horizon support and history path completion statuses are mechanically checked only; no 16-path rollout is regenerated.",
            "This is a technical numeric replay, not a unified scientific PASS or population-level inference.",
        ],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> int:
    if OUTPUT.exists():
        raise ReplayError("independent replay receipt already exists; refusing overwrite/re-run")
    try:
        payload = _run_replay()
    except Exception as error:
        failure = {
            "schema": "toyoshima_independent_card_a_replay_failure_v1",
            "status": "independent_replay_failed_no_retry",
            "run_id": RUN_ID,
            "error_type": type(error).__name__,
            "error": str(error),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "target_payload_may_have_been_decoded": True,
        }
        _write_exclusive(OUTPUT, failure)
        raise
    _write_exclusive(OUTPUT, payload)
    print(json.dumps({"status": payload["status"], "run_id": RUN_ID, "receipt": OUTPUT.relative_to(ROUND).as_posix()}, ensure_ascii=False))
    return 0 if payload["status"] == "technical_replay_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

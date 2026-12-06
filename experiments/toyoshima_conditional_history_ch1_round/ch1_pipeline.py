from __future__ import annotations

from dataclasses import dataclass
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[2]
B1_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_round"
CAL_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_calibration_round"
for _root in (str(B1_ROOT), str(CAL_ROOT)):
    if _root not in sys.path:
        sys.path.insert(0, _root)
import calibration_core as cal_core  # type: ignore[import-not-found]
import kernel_core as b1_core  # type: ignore[import-not-found]
import pipeline as b1_pipeline  # type: ignore[import-not-found]

H = 29
TWO_H = 58
N_FRAMES = 6000
HEADS = ("CH1_baseline_3d", "CH1_history_3d")
ETA_GRID = (0.05, 0.1, 0.25, 0.5, 1.0)
COMPONENTS = (1, 2)
TEMPERATURES = tuple(10.0 ** (-1.0 + 0.025 * index) for index in range(81))


class CH1Failure(RuntimeError):
    def __init__(self, message: str, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


@dataclass(frozen=True)
class Stage:
    chart: Any
    origins: np.ndarray
    cycle_ids: np.ndarray
    baseline_inputs: np.ndarray
    history_inputs: np.ndarray
    target: np.ndarray
    counts: tuple[int, ...]
    slices: tuple[slice, ...]
    cycle_ranges: tuple[tuple[int, int], ...]

    def inputs(self, head_id: str) -> np.ndarray:
        if head_id == HEADS[0]:
            return self.baseline_inputs
        if head_id == HEADS[1]:
            return self.history_inputs
        raise ValueError(f"unsupported CH1 head {head_id!r}")


def origin_cycle_ids(origins: Any, edges: Any) -> np.ndarray:
    rows = np.asarray(origins, dtype=np.int64)
    edge_array = np.asarray(edges, dtype=np.int64)
    if edge_array.ndim != 1 or edge_array.size < 2 or np.any(np.diff(edge_array) <= 0):
        raise CH1Failure("cycle edges must be strictly increasing", "support_failure")
    if rows.ndim != 1 or (rows.size and (int(rows.min()) < int(edge_array[0]) or int(rows.max()) >= int(edge_array[-1]))):
        raise CH1Failure("origin lies outside complete cycle support", "support_failure")
    return np.searchsorted(edge_array, rows, side="right").astype(np.int64) - 1


def origins_for_cycle_range(edges: Any, cycle_range: Sequence[int]) -> np.ndarray:
    edge_array = np.asarray(edges, dtype=np.int64)
    if edge_array.ndim != 1 or edge_array.size < 2 or np.any(np.diff(edge_array) <= 0):
        raise CH1Failure("cycle edges must be strictly increasing", "support_failure")
    if len(cycle_range) != 2:
        raise CH1Failure("cycle range must contain [start, stop)", "support_failure")
    start, stop = int(cycle_range[0]), int(cycle_range[1])
    if start < 0 or stop > edge_array.size - 1 or stop <= start:
        raise CH1Failure("cycle range is invalid", "support_failure", {"cycle_range": [start, stop]})
    frame_start = max(int(edge_array[start]), TWO_H)
    frame_stop = int(edge_array[stop]) - H
    if frame_start >= frame_stop:
        return np.empty(0, dtype=np.int64)
    return np.arange(frame_start, frame_stop, dtype=np.int64)


def cycle_balanced_weights(cycle_ids: Any, cycle_range: Sequence[int]) -> np.ndarray:
    return b1_pipeline.cycle_balanced_weights(cycle_ids, cycle_range)


def cycle_equal_mean(values: Any, cycle_ids: Any, cycle_range: Sequence[int]) -> float:
    return b1_pipeline._cycle_equal_mean(values, cycle_ids, cycle_range)


def temperature_grid() -> tuple[float, ...]:
    return TEMPERATURES



def build_stage(
    y: Any,
    u_nom: Any,
    record: Mapping[str, Any],
    edges: Any,
    cycle_ranges: Sequence[Sequence[int]],
) -> Stage:
    signal = np.asarray(y, dtype=np.float64)
    driver = np.asarray(u_nom, dtype=np.float64)
    edge_array = np.asarray(edges, dtype=np.int64)
    ranges = tuple((int(item[0]), int(item[1])) for item in cycle_ranges)
    if signal.ndim != 2 or signal.shape[0] != N_FRAMES or signal.shape[1] < 3 or not np.isfinite(signal).all():
        raise CH1Failure("processed/synthetic Y must be finite 6000-frame channel-first-transposed data", "invalid_signal")
    if driver.shape != (N_FRAMES,) or not np.isfinite(driver).all():
        raise CH1Failure("stored nominal input must be a finite 6000-frame vector", "invalid_input")
    if edge_array.ndim != 1 or edge_array.size < 2 or np.any(np.diff(edge_array) <= 0) or int(edge_array[-1]) > N_FRAMES:
        raise CH1Failure("cycle edges are invalid for this record", "support_failure")
    pieces = [origins_for_cycle_range(edge_array, item) for item in ranges]
    counts = tuple(int(piece.size) for piece in pieces)
    if not ranges or any(count == 0 for count in counts):
        raise CH1Failure("a stage partition has no legal CH1 origins", "unsupported_no_origins", {"counts": list(counts)})

    fit_stop_cycle = ranges[0][1]
    fit_frame_start = int(edge_array[0])
    fit_frame_stop = int(edge_array[fit_stop_cycle])
    if fit_frame_stop > signal.shape[0] or fit_frame_stop <= fit_frame_start:
        raise CH1Failure("fit-only PCA frame span is invalid", "pca_rank_failure")
    chart = b1_core.PCAChart.fit(signal[fit_frame_start:fit_frame_stop])
    x_all = chart.transform(signal)

    origins = np.concatenate(pieces)
    cycles = origin_cycle_ids(origins, edge_array)
    if np.any(origins < TWO_H) or np.any(origins + H >= edge_array[-1]):
        raise CH1Failure("origin support violates the CH1 history/target boundaries", "support_failure")
    x_previous = x_all[origins - H]
    x_older = x_all[origins - TWO_H]
    target = x_all[origins + H]
    driver_rows = b1_pipeline.driver_features(
        driver,
        origins,
        H,
        float(record["analysis_phase_first_frame_rounded"]),
        float(record["analysis_phase_half_period_frames_rounded"]),
    )
    baseline = np.column_stack((signal[origins], x_previous, driver_rows))
    history = np.column_stack((baseline, x_older))
    if baseline.shape[1] != signal.shape[1] + 40 or history.shape[1] != baseline.shape[1] + 3:
        raise CH1Failure("CH1 feature dimensions violate the frozen full-Y/history contract", "feature_contract_failure")
    if target.shape != (origins.size, 3) or not np.isfinite(target).all():
        raise CH1Failure("CH1 stage target is nonfinite or has invalid dimensions", "nonfinite_data")

    offsets = np.cumsum((0,) + counts)
    slices = tuple(slice(int(offsets[index]), int(offsets[index + 1])) for index in range(len(counts)))
    return Stage(chart, origins, cycles, baseline, history, target, counts, slices, ranges)


def _candidate_failure(error: b1_core.NumericalFailure) -> dict[str, Any]:
    return {
        "status": str(error.status),
        "error_type": type(error).__name__,
        "error": str(error),
        "context": dict(error.context),
    }


def fit_inner_candidate_grid(
    head_id: str,
    stage: Stage,
    *,
    task_id: str,
    synthetic_only: bool,
) -> tuple[dict[str, Any], Any]:
    if head_id not in HEADS:
        raise ValueError(f"unsupported CH1 head {head_id!r}")
    fit_slice, calibration_slice, validation_slice = stage.slices
    fit_range, calibration_range, validation_range = stage.cycle_ranges
    x = stage.inputs(head_id)
    weights = cycle_balanced_weights(stage.cycle_ids[fit_slice], fit_range)
    candidate_audits: list[dict[str, Any]] = []
    best: tuple[tuple[float, int, float], dict[str, Any], Any] | None = None
    for components in COMPONENTS:
        for eta in ETA_GRID:
            audit: dict[str, Any] = {"components": components, "eta": eta, "status": "started"}
            try:
                model = b1_core.fit_conditional_gmm(
                    x[fit_slice], stage.target[fit_slice], weights, components=components, eta=eta
                )
                selected_temperature, calibration = b1_pipeline._select_temperature(
                    model,
                    x[calibration_slice],
                    stage.target[calibration_slice],
                    stage.cycle_ids[calibration_slice],
                    calibration_range,
                    TEMPERATURES,
                )
                validation_losses = -model.logpdf(
                    x[validation_slice], stage.target[validation_slice], selected_temperature
                )
                validation_nll = cycle_equal_mean(
                    validation_losses, stage.cycle_ids[validation_slice], validation_range
                )
                audit.update({
                    "status": "ok",
                    "source_weighted_joint_loglikelihood": float(model.source_weighted_joint_loglikelihood),
                    "chosen_seed": model.chosen_seed,
                    "start_diagnostics": [dict(item) for item in model.start_diagnostics],
                    "selected_temperature": float(selected_temperature),
                    "temperature_boundary": bool(calibration["temperature_at_grid_boundary"]),
                    "calibration_cycle_equal_mean_nll": float(calibration["calibration_cycle_equal_mean_nll"]),
                    "validation_cycle_equal_mean_nll": float(validation_nll),
                })
                config = {
                    "components": components,
                    "eta": eta,
                    "temperature": float(selected_temperature),
                    "validation_nll": float(validation_nll),
                    "calibration": calibration,
                }
                key = (float(validation_nll), components, -eta)
                if best is None or key < best[0]:
                    best = (key, config, model)
            except b1_core.NumericalFailure as error:
                audit.update(_candidate_failure(error))
                if error.context.get("starts") is not None:
                    audit["start_diagnostics"] = error.context["starts"]
            candidate_audits.append(audit)

    if best is None:
        raise CH1Failure(
            f"no candidate remains valid for {head_id}",
            "gmm_no_valid_start",
            {"head_id": head_id, "candidate_audits": candidate_audits},
        )
    _, selected, model = best
    return {
        "status": "selected",
        "head_id": head_id,
        "selected": {key: value for key, value in selected.items() if key != "calibration"},
        "calibration_selection": selected["calibration"],
        "candidate_audits": candidate_audits,
        "profile": "normative_ch1",
        "synthetic_only": bool(synthetic_only),
    }, model


def fit_final_model(head_id: str, selected: Mapping[str, Any], stage: Stage) -> tuple[Any, float, dict[str, Any]]:
    if head_id not in HEADS:
        raise ValueError(f"unsupported CH1 head {head_id!r}")
    fit_slice, calibration_slice, _test_slice = stage.slices
    fit_range, calibration_range, _test_range = stage.cycle_ranges
    x = stage.inputs(head_id)
    weights = cycle_balanced_weights(stage.cycle_ids[fit_slice], fit_range)
    model = b1_core.fit_conditional_gmm(
        x[fit_slice],
        stage.target[fit_slice],
        weights,
        components=int(selected["components"]),
        eta=float(selected["eta"]),
    )
    temperature, calibration = b1_pipeline._select_temperature(
        model,
        x[calibration_slice],
        stage.target[calibration_slice],
        stage.cycle_ids[calibration_slice],
        calibration_range,
        TEMPERATURES,
    )
    return model, float(temperature), calibration


def _failure_payload(error: Exception, *, status_override: str | None = None) -> dict[str, Any]:
    if status_override is not None:
        status = status_override
    elif isinstance(error, (CH1Failure, b1_core.NumericalFailure)):
        status = str(error.status)
    else:
        status = "unexpected_exception"
    return {
        "status": status,
        "error_type": type(error).__name__,
        "error": str(error),
        "context": dict(getattr(error, "context", {})),
        "traceback": traceback.format_exc(),
    }


def _emit_event(task_id: str, head_id: str, phase: str, synthetic_only: bool) -> None:
    print(
        __import__("json").dumps(
            {
                "event": "ch1_native_fit",
                "task_id": task_id,
                "head_id": head_id,
                "phase": phase,
                "profile": "normative_ch1",
                "synthetic_only": bool(synthetic_only),
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )


def cycle_summary(values: Any, cycle_ids: Any, cycle_range: Sequence[int]) -> dict[str, Any]:
    scores = np.asarray(values, dtype=np.float64)
    cycles = np.asarray(cycle_ids, dtype=np.int64)
    per_cycle: dict[str, float] = {}
    for cycle in range(int(cycle_range[0]), int(cycle_range[1])):
        selected = scores[cycles == cycle]
        if selected.size == 0:
            raise CH1Failure("planned test cycle has no supported origins", "unsupported_no_origins", {"cycle": cycle})
        if not np.isfinite(selected).all():
            raise CH1Failure("cycle scores contain a nonfinite value", "nonfinite_score", {"cycle": cycle})
        per_cycle[str(cycle)] = float(np.mean(selected))
    cycle_means = np.asarray(list(per_cycle.values()), dtype=np.float64)
    signs = {
        "negative": int(np.count_nonzero(cycle_means < 0.0)),
        "zero": int(np.count_nonzero(cycle_means == 0.0)),
        "positive": int(np.count_nonzero(cycle_means > 0.0)),
    }
    return {
        "status": "ok",
        "planned_cycle_count": len(per_cycle),
        "valid_cycle_count": len(per_cycle),
        "cycle_equal_mean": float(np.mean(cycle_means)),
        "cycle_means": per_cycle,
        "cycle_sign_counts": signs,
        "origin_count": int(scores.size),
        "origin_median": float(np.median(scores)),
        "origin_min": float(np.min(scores)),
        "origin_max": float(np.max(scores)),
    }


def run_fold(
    y: Any,
    u_nom: Any,
    protocol: Mapping[str, Any],
    record_id: str,
    outer_fold: int,
    *,
    task_id: str,
    synthetic_only: bool,
    production_authorized: bool = False,
    observer_template: Any | None = None,
    latent: Any | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if bool(synthetic_only) == bool(production_authorized):
        raise CH1Failure(
            "CH1 fold scope must be synthetic-only or explicitly production-authorized",
            "execution_scope_mismatch",
        )
    record = protocol["data_contract"]["record_metadata"][str(record_id)]
    signal = np.asarray(y)
    expected_channels = int(record["channels"])
    if signal.shape != (N_FRAMES, expected_channels):
        raise CH1Failure(
            "CH1 record input must retain every full-Y channel",
            "feature_contract_failure",
            {"record_id": str(record_id), "expected_shape": [N_FRAMES, expected_channels], "observed_shape": list(signal.shape)},
        )
    record_chart = {
        "analysis_phase_first_frame_rounded": float(record["phase_first_frame_rounded"]),
        "analysis_phase_half_period_frames_rounded": float(record["phase_half_period_frames_rounded"]),
    }
    edges = np.asarray(record["cycle_edges_frame"], dtype=np.int64)
    fold = protocol["folds"][f"outer_{int(outer_fold)}"]
    inner_ranges = (
        fold["inner_fit_cycles"],
        fold["inner_calibration_cycles"],
        fold["inner_validation_cycles"],
    )
    final_ranges = (fold["final_fit_cycles"], fold["final_calibration_cycles"], fold["test_cycles"])
    inner_stage = build_stage(y, u_nom, record_chart, edges, inner_ranges)
    final_stage = build_stage(y, u_nom, record_chart, edges, final_ranges)
    if (observer_template is None) != (latent is None):
        raise CH1Failure("synthetic observer verification requires both template and latent path", "observer_chart_mismatch")
    observer_chart_checks: dict[str, Any] = {}
    if observer_template is not None:
        latent_values = np.asarray(latent, dtype=np.float64)
        signal_values = np.asarray(y, dtype=np.float64)
        if latent_values.shape != (N_FRAMES, 3) or not np.isfinite(latent_values).all():
            raise CH1Failure("synthetic observer latent path has invalid shape or values", "observer_chart_mismatch")
        for stage_name, stage in (("inner", inner_stage), ("final", final_stage)):
            matrix, offset = observer_affine(observer_template, stage.chart)
            chart_values = stage.chart.transform(signal_values)
            latent_values_in_stage = offset + latent_values @ matrix
            maximum_error = float(np.max(np.abs(chart_values - latent_values_in_stage)))
            if not math.isfinite(maximum_error) or maximum_error > 2e-10:
                raise CH1Failure(
                    f"synthetic observer does not match the fit-prefix {stage_name} chart",
                    "observer_chart_mismatch",
                    {"maximum_absolute_error": maximum_error},
                )
            observer_chart_checks[stage_name] = {
                "latent_to_stage_matrix": matrix.tolist(),
                "latent_to_stage_offset": offset.tolist(),
                "maximum_absolute_error": maximum_error,
            }

    expected = protocol["support"]["expected_origin_counts_by_stage"][str(record_id)][f"outer_{int(outer_fold)}"]
    observed_inner = dict(zip(("inner_fit", "inner_calibration", "inner_validation"), inner_stage.counts, strict=True))
    observed_final = dict(zip(("final_fit", "final_calibration", "test"), final_stage.counts, strict=True))
    if observed_inner != {key: int(value) for key, value in expected.items() if key in observed_inner}:
        raise CH1Failure("inner origin counts differ from the frozen CH1 protocol", "support_mismatch", {"observed": observed_inner, "expected": expected})
    if observed_final != {key: int(value) for key, value in expected.items() if key in observed_final}:
        raise CH1Failure("final origin counts differ from the frozen CH1 protocol", "support_mismatch", {"observed": observed_final, "expected": expected})
    if not np.array_equal(inner_stage.origins, np.concatenate([origins_for_cycle_range(edges, row) for row in inner_ranges])):
        raise CH1Failure("inner origins are not the protocol's directly enumerated CH1 support", "support_mismatch")
    if not np.array_equal(final_stage.origins, np.concatenate([origins_for_cycle_range(edges, row) for row in final_ranges])):
        raise CH1Failure("final origins are not the protocol's directly enumerated CH1 support", "support_mismatch")

    selections: dict[str, dict[str, Any]] = {}
    inner_models: dict[str, Any] = {}
    head_states: dict[str, dict[str, Any]] = {}
    for head_id in HEADS:
        _emit_event(task_id, head_id, "inner_native_fit_started", synthetic_only)
        try:
            audit, model = fit_inner_candidate_grid(
                head_id, inner_stage, task_id=task_id, synthetic_only=synthetic_only
            )
            selections[head_id] = audit
            inner_models[head_id] = model
            head_states[head_id] = {"status": "selected"}
            _emit_event(task_id, head_id, "inner_native_fit_completed", synthetic_only)
        except Exception as error:
            status = str(error.status) if isinstance(error, (CH1Failure, b1_core.NumericalFailure)) else "unexpected_exception"
            selections[head_id] = _failure_payload(error, status_override=status)
            head_states[head_id] = {"status": "failed", "failure": selections[head_id]}

    final_models: dict[str, Any] = {}
    final_temperatures: dict[str, float] = {}
    final_calibration: dict[str, Any] = {}
    for head_id in HEADS:
        if head_id not in inner_models:
            continue
        selected = selections[head_id]["selected"]
        try:
            final_model, temperature, calibration = fit_final_model(head_id, selected, final_stage)
            final_models[head_id] = final_model
            final_temperatures[head_id] = temperature
            final_calibration[head_id] = calibration
            head_states[head_id] = {"status": "fitted"}
        except Exception as error:
            if isinstance(error, b1_core.NumericalFailure):
                failure = _failure_payload(error, status_override="selected_final_fit_or_calibration_failure")
            elif isinstance(error, CH1Failure):
                failure = _failure_payload(error, status_override=str(error.status))
            else:
                failure = _failure_payload(error, status_override="unexpected_exception")
            head_states[head_id] = {"status": "failed", "failure": failure}

    test_slice = final_stage.slices[2]
    test_x = final_stage.origins[test_slice]
    test_cycles = final_stage.cycle_ids[test_slice]
    target = final_stage.target[test_slice]
    score_arrays: dict[str, np.ndarray] = {
        "origins": test_x.copy(),
        "origin_cycle_ids": test_cycles.copy(),
    }
    score_summaries: dict[str, Any] = {}
    for head_id in HEADS:
        if head_id not in final_models:
            continue
        try:
            losses = -final_models[head_id].logpdf(
                final_stage.inputs(head_id)[test_slice], target, final_temperatures[head_id]
            )
            if not np.isfinite(losses).all():
                raise b1_core.NumericalFailure("test NLL contains nonfinite values", "nonfinite_score")
            short = "baseline" if head_id == HEADS[0] else "history"
            score_arrays[f"nll_{short}"] = losses
            score_summaries[head_id] = cycle_summary(losses, test_cycles, final_stage.cycle_ranges[2])
            head_states[head_id] = {"status": "scored"}
        except Exception as error:
            if isinstance(error, b1_core.NumericalFailure):
                status = "selected_final_score_failure"
            elif isinstance(error, CH1Failure):
                status = str(error.status)
            else:
                status = "unexpected_exception"
            head_states[head_id] = {"status": "failed", "failure": _failure_payload(error, status_override=status)}

    delta_summary: dict[str, Any] | None = None
    if "nll_baseline" in score_arrays and "nll_history" in score_arrays:
        delta = score_arrays["nll_history"] - score_arrays["nll_baseline"]
        if not np.isfinite(delta).all():
            raise CH1Failure("paired CH1 score difference is nonfinite", "nonfinite_score")
        score_arrays["delta_ch"] = delta
        delta_summary = cycle_summary(delta, test_cycles, final_stage.cycle_ranges[2])
    complete_pair = delta_summary is not None and all(head_states[head]["status"] == "scored" for head in HEADS)

    audit = {
        "schema": "omp.toyoshima.conditional_history_ch1_task_v1",
        "task_id": task_id,
        "record": str(record_id),
        "synthetic_only": bool(synthetic_only),
        "outer_fold": int(outer_fold),
        "production_authorized": bool(production_authorized),
        "status": "completed" if complete_pair else "failed",
        "comparison_status": "estimable" if complete_pair else "not_estimable",
        "head_status": head_states,
        "inner_selection": selections,
        "final_calibration": final_calibration,
        "selected_final_temperature": final_temperatures,
        "final_models": {head: model.to_json_dict() for head, model in final_models.items()},
        "inner_chart": inner_stage.chart.to_json_dict(),
        "final_chart": final_stage.chart.to_json_dict(),
        "synthetic_observer_chart_checks": observer_chart_checks,
        "support": {
            "inner": observed_inner,
            "final": observed_final,
            "test_cycle_origin_counts": {
                str(cycle): int(np.count_nonzero(test_cycles == cycle))
                for cycle in range(*final_stage.cycle_ranges[2])
            },
            "inner_origins": int(inner_stage.origins.size),
            "final_origins": int(final_stage.origins.size),
            "test_origins": int(test_x.size),
            "support_rule": "max(edge[start],58) <= u < edge[stop]-29",
        },
        "score_summaries": score_summaries,
        "delta_ch_summary": delta_summary,
        "score_semantics": {
            "target_dimension": 3,
            "nll": "exact native conditional 3D NLL in this stage's shared chart",
            "delta_ch": "NLL_history - NLL_baseline; negative favors the fitted history arm",
            "finite_score_direction_is_not_an_engineering_gate": True,
            "no_es_ed_or_forecast_sampling": True,
        },
        "synthetic_y_persisted": False,
        "production_authorized": False,
    }
    return audit, score_arrays


def gaussian_logpdf(value: Any, mean: Any, covariance: Any) -> float:
    y = np.asarray(value, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    if y.ndim != 1 or mu.shape != y.shape or cov.shape != (y.size, y.size) or not all(np.isfinite(item).all() for item in (y, mu, cov)):
        raise CH1Failure("Gaussian oracle arguments have invalid dimensions or nonfinite values", "oracle_invalid_shape")
    try:
        lower = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise CH1Failure("Gaussian oracle covariance is not SPD", "oracle_cholesky_failure") from error
    whitened = solve_triangular(lower, y - mu, lower=True, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(lower))))
    return -0.5 * (y.size * math.log(2.0 * math.pi) + logdet + float(whitened @ whitened))


def observer_affine(template: Any, chart: Any) -> tuple[np.ndarray, np.ndarray]:
    matrix = (template.observer_L / chart.scale[:, None]).T @ chart.components
    matrix = matrix / np.sqrt(chart.eigenvalues)[None, :]
    offset = ((template.source_mean - chart.mean) / chart.scale) @ chart.components
    offset = offset / np.sqrt(chart.eigenvalues)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.isfinite(offset).all() or np.linalg.matrix_rank(matrix) != 3:
        raise CH1Failure("latent-to-stage observer map is not an invertible finite 3D affine chart", "observer_rank_failure")
    return matrix, offset


def push_gaussian_to_stage(mean_source: Any, covariance_source: Any, matrix: Any, offset: Any) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(mean_source, dtype=np.float64)
    covariance = np.asarray(covariance_source, dtype=np.float64)
    transform = np.asarray(matrix, dtype=np.float64)
    shift = np.asarray(offset, dtype=np.float64)
    if mean.shape != (3,) or covariance.shape != (3, 3) or transform.shape != (3, 3) or shift.shape != (3,):
        raise CH1Failure("source-to-stage Gaussian transform has invalid dimensions", "oracle_invalid_shape")
    mean_stage = shift + mean @ transform
    covariance_stage = transform.T @ covariance @ transform
    if not np.isfinite(mean_stage).all() or not np.isfinite(covariance_stage).all():
        raise CH1Failure("source-to-stage Gaussian transform is nonfinite", "oracle_nonfinite")
    return mean_stage, covariance_stage


def source_var2_law(template: Any, x_current: Any, x_previous: Any, driver: Any) -> tuple[np.ndarray, np.ndarray]:
    x0 = np.asarray(x_current, dtype=np.float64)
    xm = np.asarray(x_previous, dtype=np.float64)
    d = np.asarray(driver, dtype=np.float64)
    if x0.shape != (3,) or xm.shape != (3,) or d.shape != (37,):
        raise CH1Failure("sourceVAR2 oracle inputs have invalid dimensions", "oracle_invalid_shape")
    mean = template.b + template.A @ x0 + template.B @ xm + template.G @ d
    return mean, template.Q


def matched_lag_laws(mean_target: Any, rho: Any, lambda_value: float) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    m = np.asarray(mean_target, dtype=np.float64)
    residual = np.asarray(rho, dtype=np.float64)
    if m.shape != (3,) or residual.shape != (3,) or lambda_value not in (0.0, 0.5):
        raise CH1Failure("matched residual oracle inputs are invalid", "oracle_invalid_shape")
    baseline = (m, np.eye(3, dtype=np.float64))
    history = (m + lambda_value * residual, (1.0 - lambda_value * lambda_value) * np.eye(3, dtype=np.float64))
    return baseline, history


def matched_lag_expected_delta(lambda_value: float) -> float:
    if lambda_value not in (0.0, 0.5):
        raise CH1Failure("matched residual lambda is outside the frozen arms", "oracle_invalid_configuration")
    return 1.5 * math.log(1.0 - lambda_value * lambda_value)


def gaussian_kl(mean_p: Any, covariance_p: Any, mean_q: Any, covariance_q: Any) -> float:
    mu_p = np.asarray(mean_p, dtype=np.float64)
    cov_p = np.asarray(covariance_p, dtype=np.float64)
    mu_q = np.asarray(mean_q, dtype=np.float64)
    cov_q = np.asarray(covariance_q, dtype=np.float64)
    dimension = mu_p.size
    if mu_p.shape != (dimension,) or mu_q.shape != (dimension,) or cov_p.shape != (dimension, dimension) or cov_q.shape != (dimension, dimension):
        raise CH1Failure("Gaussian KL inputs have invalid dimensions", "oracle_invalid_shape")
    try:
        lower_q = np.linalg.cholesky(cov_q)
        lower_p = np.linalg.cholesky(cov_p)
    except np.linalg.LinAlgError as error:
        raise CH1Failure("Gaussian KL covariance is not SPD", "oracle_cholesky_failure") from error
    solved_covariance = solve_triangular(
        lower_q.T,
        solve_triangular(lower_q, cov_p, lower=True, check_finite=False),
        lower=False,
        check_finite=False,
    )
    solved_delta = solve_triangular(
        lower_q.T,
        solve_triangular(lower_q, mu_q - mu_p, lower=True, check_finite=False),
        lower=False,
        check_finite=False,
    )
    logdet_p = 2.0 * float(np.sum(np.log(np.diag(lower_p))))
    logdet_q = 2.0 * float(np.sum(np.log(np.diag(lower_q))))
    return 0.5 * (
        float(np.trace(solved_covariance))
        + float((mu_q - mu_p) @ solved_delta)
        - dimension
        + logdet_q
        - logdet_p
    )


def deterministic_oracle_checks(protocol: Mapping[str, Any], templates: Mapping[str, Any]) -> dict[str, Any]:
    expected_labels = {"6_1", "6_2", "4_1", "4_2"}
    if set(templates) != expected_labels:
        raise CH1Failure("exactly four matched templates are required for oracle checks", "template_contract_error")
    checks: dict[str, Any] = {}
    reference_matrix = np.asarray([[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float64)
    reference_covariance = np.asarray([[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.0]], dtype=np.float64)
    expected_transformed_covariance = np.asarray(
        [[9.4, 4.9, 2.0], [4.9, 4.1, 2.1], [2.0, 2.1, 2.9]], dtype=np.float64
    )
    expected_gram = np.asarray([[5.0, 2.0, 1.0], [2.0, 2.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float64)
    transformed_covariance = reference_matrix.T @ reference_covariance @ reference_matrix
    gram = reference_matrix.T @ reference_matrix
    if (
        int(round(float(np.linalg.det(reference_matrix)))) != 3
        or not np.allclose(transformed_covariance, expected_transformed_covariance, rtol=0.0, atol=1e-12)
        or not np.array_equal(gram, expected_gram)
    ):
        raise CH1Failure("fixed non-orthogonal reference matrix products differ", "oracle_chart_transform_failure")
    reference_offset = np.asarray([0.15, -0.3, 0.4], dtype=np.float64)
    source_probe = np.asarray([0.37, -0.21, 0.44], dtype=np.float64)
    reference_mean = np.asarray([-0.18, 0.26, 0.51], dtype=np.float64)
    reference_stage_mean, reference_stage_cov = push_gaussian_to_stage(
        reference_mean, reference_covariance, reference_matrix, reference_offset
    )
    reference_stage_probe = reference_offset + source_probe @ reference_matrix
    reference_logpdf_source = gaussian_logpdf(source_probe, reference_mean, reference_covariance)
    reference_logpdf_stage = gaussian_logpdf(reference_stage_probe, reference_stage_mean, reference_stage_cov)
    reference_logpdf_expected = reference_logpdf_source - math.log(3.0)
    if abs(reference_logpdf_stage - reference_logpdf_expected) > 2e-12:
        raise CH1Failure("fixed non-orthogonal Gaussian log-density Jacobian differs", "oracle_chart_transform_failure")

    for label, template in templates.items():
        if np.linalg.matrix_rank(template.observer_L) != 3:
            raise CH1Failure(f"source observer {label} is not full column rank", "observer_rank_failure")
        row: dict[str, Any] = {"observer_rank": int(np.linalg.matrix_rank(template.observer_L))}
        x0 = np.asarray([0.25, -0.5, 0.75], dtype=np.float64)
        xminus = np.asarray([-0.4, 0.2, 0.1], dtype=np.float64)
        driver = np.linspace(-0.6, 0.7, 37, dtype=np.float64)
        base_mean, base_cov = source_var2_law(template, x0, xminus, driver)
        history_mean, history_cov = source_var2_law(template, x0, xminus, driver)
        source_base_lp = gaussian_logpdf(source_probe, base_mean, base_cov)
        source_hist_lp = gaussian_logpdf(source_probe, history_mean, history_cov)
        if abs(source_base_lp - source_hist_lp) > 1e-12:
            raise CH1Failure(f"sourceVAR2 oracle differs by history for template {label}", "oracle_identity_failure")
        stage_base_mean, stage_base_cov = push_gaussian_to_stage(
            base_mean, base_cov, reference_matrix, reference_offset
        )
        stage_history_mean, stage_history_cov = push_gaussian_to_stage(
            history_mean, history_cov, reference_matrix, reference_offset
        )
        stage_sourcevar2_base_lp = gaussian_logpdf(reference_stage_probe, stage_base_mean, stage_base_cov)
        stage_sourcevar2_history_lp = gaussian_logpdf(reference_stage_probe, stage_history_mean, stage_history_cov)
        if abs(stage_sourcevar2_base_lp - stage_sourcevar2_history_lp) > 1e-12:
            raise CH1Failure(f"stage-chart sourceVAR2 oracle differs by history for {label}", "oracle_identity_failure")

        source_rho = np.asarray([0.31, -0.28, 0.17], dtype=np.float64)
        stage_rho = source_rho @ reference_matrix
        solved_stage_rho = np.linalg.solve(gram, stage_rho)
        source_rho_norm_sq = float(source_rho @ source_rho)
        recovered_source_rho_norm_sq = float(stage_rho @ solved_stage_rho)
        if abs(source_rho_norm_sq - recovered_source_rho_norm_sq) > 1e-13:
            raise CH1Failure(f"stage residual quadratic form differs for {label}", "oracle_chart_transform_failure")
        matched_rows: dict[str, Any] = {}
        matched_mean = np.asarray([0.1, -0.2, 0.3], dtype=np.float64)
        for lambda_value in (0.0, 0.5):
            matched_base, matched_history = matched_lag_laws(matched_mean, source_rho, lambda_value)
            target = np.asarray([0.22, 0.15, -0.36], dtype=np.float64)
            score_delta_source = gaussian_logpdf(target, *matched_history) - gaussian_logpdf(target, *matched_base)
            stage_matched_base = push_gaussian_to_stage(*matched_base, reference_matrix, reference_offset)
            stage_matched_history = push_gaussian_to_stage(*matched_history, reference_matrix, reference_offset)
            stage_target = reference_offset + target @ reference_matrix
            score_delta_stage = (
                gaussian_logpdf(stage_target, *stage_matched_history)
                - gaussian_logpdf(stage_target, *stage_matched_base)
            )
            if abs(score_delta_source - score_delta_stage) > 2e-11:
                raise CH1Failure(f"matched pointwise score delta is not chart-invariant for {label}/lambda={lambda_value}", "oracle_chart_transform_failure")

            conditional_expected = 0.5 * (
                3.0 * math.log(1.0 - lambda_value * lambda_value)
                + 3.0 * lambda_value * lambda_value
                - lambda_value * lambda_value * source_rho_norm_sq
            )
            conditional_expected_stage = 0.5 * (
                3.0 * math.log(1.0 - lambda_value * lambda_value)
                + 3.0 * lambda_value * lambda_value
                - lambda_value * lambda_value * recovered_source_rho_norm_sq
            )
            kl_stage = gaussian_kl(
                stage_matched_history[0],
                stage_matched_history[1],
                stage_matched_base[0],
                stage_matched_base[1],
            )
            expected_score_delta_from_kl = -kl_stage
            if abs(conditional_expected - conditional_expected_stage) > 1e-13 or abs(conditional_expected_stage - expected_score_delta_from_kl) > 2e-11:
                raise CH1Failure(f"matched conditional expected score identity differs for {label}/lambda={lambda_value}", "oracle_identity_failure")
            expected_delta = matched_lag_expected_delta(lambda_value)
            if abs(expected_delta - (0.0 if lambda_value == 0.0 else -0.43152310867767135)) > 1e-14:
                raise CH1Failure("matched residual state-averaged oracle differs from frozen value", "oracle_identity_failure")
            matched_rows[str(lambda_value)] = {
                "pointwise_delta_nll_source": float(score_delta_source),
                "pointwise_delta_nll_stage": float(score_delta_stage),
                "conditional_expected_delta_nll": float(conditional_expected),
                "conditional_expected_delta_from_stage_kl": float(expected_score_delta_from_kl),
                "source_residual_norm_squared": source_rho_norm_sq,
                "stage_residual_norm_squared_solved_through_MtM": recovered_source_rho_norm_sq,
                "state_averaged_expected_delta_nll": float(expected_delta),
            }
        row["sourceVAR2_oracle_delta"] = 0.0
        row["sourceVAR2_stage_chart_oracle_delta"] = 0.0
        row["matched_residual_lag_oracles"] = matched_rows
        row["affine_reference"] = {
            "determinant": float(np.linalg.det(reference_matrix)),
            "log_abs_determinant": math.log(3.0),
            "source_covariance": reference_covariance.tolist(),
            "stage_covariance": transformed_covariance.tolist(),
            "gram_MtM": gram.tolist(),
            "logpdf_jacobian_error": float(reference_logpdf_stage - reference_logpdf_expected),
        }
        checks[label] = row
    k_i = cal_core.correlation_matrix("K_I")
    k_ar = cal_core.correlation_matrix("K_AR095")
    if not np.array_equal(k_i, np.eye(29)) or float(np.linalg.eigvalsh(k_ar).min()) <= 0.0:
        raise CH1Failure("frozen innovation brackets are not positive definite", "oracle_covariance_failure")
    return {
        "status": "passed",
        "scope": "deterministic_oracle_and_affine_density_checks_only_no_generated_trajectory",
        "templates": checks,
        "K_brackets": {
            "K_I": {"shape": [29, 29], "diagonal": 1.0, "off_diagonal": 0.0},
            "K_AR095": {"shape": [29, 29], "formula": "0.95**abs(r-r')", "minimum_eigenvalue": float(np.linalg.eigvalsh(k_ar).min())},
        },
        "fixed_nonorthogonal_reference": {
            "M": reference_matrix.tolist(),
            "determinant": float(np.linalg.det(reference_matrix)),
            "M_transpose_Q_M": transformed_covariance.tolist(),
            "M_transpose_M": gram.tolist(),
            "logpdf_x_equals_logpdf_w_minus_logdet": True,
        },
        "sourceVar2_uses_actual_stored_D": True,
        "matchedResidualMean_uses_frozen_phase_harmonics_not_stored_D": True,
        "expected_delta_lambda0": 0.0,
        "expected_delta_lambda0p5": -0.43152310867767135,
    }

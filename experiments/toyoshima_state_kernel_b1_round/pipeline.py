"""Complete B1 fold orchestration, scoring, artifact replay, and sampled adapters."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import traceback
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtr

from kernel_core import ConditionalGMM, GaussianRidge, NumericalFailure, PCAChart, fit_conditional_gmm, fit_gaussian_ridge

H = 29
TWO_H = 58
FIT_HEAD_IDS = (
    "state_h", "state_direct_2h", "fullY_GMM_direct_2h", "state_plus_Y_GMM_direct_2h",
    "fullY_Ridge_direct_2h", "clock_h", "clock_direct_2h",
)
DIRECT_2H_IDS = (
    "state_direct_2h", "fullY_GMM_direct_2h", "state_plus_Y_GMM_direct_2h",
    "fullY_Ridge_direct_2h", "clock_direct_2h",
)
FORECAST_2H_IDS = DIRECT_2H_IDS + ("state_composed_2h", "clock_product_2h")
ONE_H_IDS = ("state_h", "clock_h")
REFERENCE_PAIRS = (
    ("state_composed_2h", "state_direct_2h"),
    ("state_plus_Y_GMM_direct_2h", "fullY_GMM_direct_2h"),
    ("state_direct_2h", "fullY_GMM_direct_2h"),
    ("state_composed_2h", "fullY_GMM_direct_2h"),
    ("state_composed_2h", "fullY_Ridge_direct_2h"),
    ("fullY_GMM_direct_2h", "fullY_Ridge_direct_2h"),
    ("clock_product_2h", "clock_direct_2h"),
    ("state_composed_2h", "clock_product_2h"),
)
PIT_COVERAGE = (("50_percent", 0.25, 0.75), ("80_percent", 0.10, 0.90), ("90_percent", 0.05, 0.95))


@dataclass(frozen=True)
class RunProfile:
    """A named configuration; production uses every normative grid entry."""

    gmm_components: tuple[int, ...]
    eta_grid: tuple[float, ...]
    ridge_lambda_grid: tuple[float, ...]
    temperature_grid: tuple[float, ...]
    batches: int
    samples_per_batch: int
    label: str
    synthetic_only: bool = False


def production_profile(protocol: Mapping[str, Any]) -> RunProfile:
    gmm = protocol["model_families"]["primary"]
    ridge = protocol["model_families"]["strong_direct_references"]
    temp = protocol["calibration"]["temperature_grid"]
    temperatures = tuple(10.0 ** (-1.0 + 0.025 * index) for index in range(int(temp["j_min"]), int(temp["j_max"]) + 1))
    sampling = protocol["sampling_and_monte_carlo"]
    if len(temperatures) != int(temp["count"]) or not math.isclose(temperatures[0], float(temp["minimum"])) or not math.isclose(temperatures[-1], float(temp["maximum"])):
        raise NumericalFailure("protocol temperature grid is structurally inconsistent", "protocol_contract_error")
    return RunProfile(
        tuple(int(v) for v in gmm["component_count_grid"]), tuple(float(v) for v in gmm["eta_grid"]),
        tuple(float(v) for v in ridge["lambda_grid"]), temperatures,
        int(sampling["independent_batches"]), int(sampling["samples_per_batch"]), "normative_production",
    )


def synthetic_pipeline_profile() -> RunProfile:
    """Explicit throughput-only profile; never accepted by the real training CLI."""
    return RunProfile((1,), (0.25,), (1.0,), (0.1, 1.0, 10.0), 2, 4, "synthetic_reduced_fixture_only", True)


def _finite_matrix(values: Any, name: str, allow_empty: bool = False) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or (not allow_empty and result.shape[0] == 0) or not np.isfinite(result).all():
        raise NumericalFailure(f"{name} must be a finite two-dimensional matrix", "nonfinite_data", {"shape": list(result.shape)})
    return result


def _origin_cycle_ids(origins: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if origins.size and (int(np.min(origins)) < int(edges[0]) or int(np.max(origins)) >= int(edges[-1])):
        raise NumericalFailure("origin lies outside complete cycle support", "support_failure")
    return np.searchsorted(edges, origins, side="right").astype(np.int64) - 1


def origins_for_cycle_range(edges: Sequence[int], cycle_range: Sequence[int]) -> np.ndarray:
    edge_array = np.asarray(edges, dtype=np.int64)
    start, stop = int(cycle_range[0]), int(cycle_range[1])
    if start < 0 or stop > edge_array.size - 1 or stop <= start:
        raise NumericalFailure("cycle range is invalid", "support_failure", {"range": [start, stop]})
    frame_start = max(int(edge_array[start]), H)
    frame_stop = int(edge_array[stop]) - TWO_H
    if frame_start >= frame_stop:
        return np.empty(0, dtype=np.int64)
    return np.arange(frame_start, frame_stop, dtype=np.int64)


def cycle_balanced_weights(cycle_ids: Any, cycle_range: Sequence[int]) -> np.ndarray:
    cycles = np.asarray(cycle_ids, dtype=np.int64)
    start, stop = int(cycle_range[0]), int(cycle_range[1])
    planned = np.arange(start, stop, dtype=np.int64)
    counts = np.asarray([np.count_nonzero(cycles == cycle) for cycle in planned], dtype=np.int64)
    if cycles.ndim != 1 or cycles.size == 0 or np.any(counts == 0):
        raise NumericalFailure("every planned fit cycle must have at least one common-support origin", "unsupported_no_origins", {"cycle_range": [start, stop], "counts": counts.tolist()})
    inverse_counts = np.asarray([1.0 / (stop - start) / counts[cycle - start] for cycle in cycles], dtype=np.float64)
    if not np.isfinite(inverse_counts).all() or not math.isclose(float(np.sum(inverse_counts)), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise NumericalFailure("cycle-balanced fit weights do not sum to one", "invalid_weights")
    return inverse_counts


def driver_features(u_nom: Any, origins: Any, length: int, first_frame: float, half_period_frames: float) -> np.ndarray:
    driver = np.asarray(u_nom, dtype=np.float64)
    rows = np.asarray(origins, dtype=np.int64)
    if driver.ndim != 1 or rows.ndim != 1 or length not in (H, TWO_H) or not np.isfinite(driver).all():
        raise NumericalFailure("nominal driver or path length is invalid", "invalid_shape")
    if rows.size and (np.any(rows < 0) or np.any(rows + length > driver.size)):
        raise NumericalFailure("nominal driver path exceeds stored rows", "support_failure")
    path = np.empty((rows.size, length), dtype=np.float64)
    for index, origin in enumerate(rows):
        path[index] = driver[int(origin):int(origin) + length]
    period = 2.0 * float(half_period_frames)
    phase = 2.0 * math.pi * np.mod((rows.astype(np.float64) - float(first_frame)) / period, 1.0)
    harmonics: list[np.ndarray] = []
    for harmonic in range(1, 5):
        harmonics.extend((np.sin(harmonic * phase), np.cos(harmonic * phase)))
    encoded = np.column_stack((path, *harmonics))
    if not np.isfinite(encoded).all():
        raise NumericalFailure("encoded driver path is nonfinite", "nonfinite_data")
    return encoded


def state_transition(old_state: Any, new_pc: Any) -> np.ndarray:
    state = np.asarray(old_state, dtype=np.float64)
    new = np.asarray(new_pc, dtype=np.float64)
    if state.shape != (6,) or new.shape != (3,) or not np.isfinite(state).all() or not np.isfinite(new).all():
        raise NumericalFailure("state transition requires finite 6D state and 3D new coordinate", "invalid_shape")
    return np.concatenate((new, state[:3].copy()))


@dataclass
class StageRows:
    chart: PCAChart
    origins: np.ndarray
    cycle_ids: np.ndarray
    x0: np.ndarray
    xminus: np.ndarray
    x1: np.ndarray
    x2: np.ndarray
    target_2h: np.ndarray
    driver_first: np.ndarray
    driver_later: np.ndarray
    driver_2h: np.ndarray
    inputs: dict[str, np.ndarray]
    later_inputs: dict[str, np.ndarray]
    counts: tuple[int, ...]
    part_slices: tuple[slice, ...]
    cycle_ranges: tuple[tuple[int, int], ...]


def _build_stage(
    y: np.ndarray,
    u_nom: np.ndarray,
    record: Mapping[str, Any],
    edges: np.ndarray,
    ranges: Sequence[Sequence[int]],
) -> StageRows:
    pieces = [origins_for_cycle_range(edges, cycle_range) for cycle_range in ranges]
    counts = tuple(int(piece.size) for piece in pieces)
    if any(count == 0 for count in counts):
        raise NumericalFailure("a stage partition has no legal common 2h origins", "unsupported_no_origins", {"counts": list(counts)})
    fit_stop_cycle = int(ranges[0][1])
    chart = PCAChart.fit(y[int(edges[0]):int(edges[fit_stop_cycle])])
    x_all = chart.transform(y)
    origins = np.concatenate(pieces)
    cycle_ids = _origin_cycle_ids(origins, edges)
    x0 = x_all[origins]
    xminus = x_all[origins - H]
    x1 = x_all[origins + H]
    x2 = x_all[origins + TWO_H]
    target = np.column_stack((x2, x1))
    first = driver_features(u_nom, origins, H, float(record["analysis_phase_first_frame_rounded"]), float(record["analysis_phase_half_period_frames_rounded"]))
    later = driver_features(u_nom, origins + H, H, float(record["analysis_phase_first_frame_rounded"]), float(record["analysis_phase_half_period_frames_rounded"]))
    direct = driver_features(u_nom, origins, TWO_H, float(record["analysis_phase_first_frame_rounded"]), float(record["analysis_phase_half_period_frames_rounded"]))
    current_y = y[origins]
    inputs = {
        "state_h": np.column_stack((x0, xminus, first)),
        "state_direct_2h": np.column_stack((x0, xminus, direct)),
        "fullY_GMM_direct_2h": np.column_stack((current_y, direct)),
        "state_plus_Y_GMM_direct_2h": np.column_stack((current_y, xminus, direct)),
        "fullY_Ridge_direct_2h": np.column_stack((current_y, direct)),
        "clock_h": first,
        "clock_direct_2h": direct,
    }
    later_inputs = {
        "state_h": np.column_stack((x1, x0, later)),
        "clock_h": later,
    }
    for key, matrix in inputs.items():
        if not np.isfinite(matrix).all():
            raise NumericalFailure(f"input feature matrix {key} contains nonfinite values", "nonfinite_data")
    if not np.isfinite(target).all():
        raise NumericalFailure("two-h target contains nonfinite values", "nonfinite_data")
    offsets = np.cumsum((0,) + counts)
    slices = tuple(slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(counts)))
    return StageRows(chart, origins, cycle_ids, x0, xminus, x1, x2, target, first, later, direct, inputs, later_inputs, counts, slices, tuple((int(a), int(b)) for a, b in ranges))


def _cycle_equal_mean(values: Any, cycle_ids: Any, cycle_range: Sequence[int]) -> float:
    scores = np.asarray(values, dtype=np.float64)
    cycles = np.asarray(cycle_ids, dtype=np.int64)
    means: list[float] = []
    for cycle in range(int(cycle_range[0]), int(cycle_range[1])):
        selected = scores[cycles == cycle]
        if selected.size == 0:
            raise NumericalFailure("cycle-equal score has an unsupported planned cycle", "unsupported_no_origins", {"cycle": cycle})
        if not np.isfinite(selected).all():
            raise NumericalFailure("cycle-equal score contains nonfinite values", "nonfinite_score", {"cycle": cycle})
        means.append(float(np.mean(selected)))
    return float(np.mean(means))


def _select_temperature(model: ConditionalGMM | GaussianRidge, x_cal: np.ndarray, y_cal: np.ndarray, cycle_ids: np.ndarray, cycles: Sequence[int], grid: Sequence[float]) -> tuple[float, dict[str, Any]]:
    scores: list[tuple[float, float]] = []
    per_temperature: list[dict[str, Any]] = []
    for temperature in grid:
        losses = -model.logpdf(x_cal, y_cal, float(temperature))
        score = _cycle_equal_mean(losses, cycle_ids, cycles)
        scores.append((score, float(temperature)))
        per_temperature.append({"temperature": float(temperature), "calibration_cycle_equal_mean_nll": score, "status": "ok"})
    best_score, best_temperature = min(scores, key=lambda pair: (pair[0], abs(math.log(pair[1])), pair[1]))
    boundary = best_temperature == float(grid[0]) or best_temperature == float(grid[-1])
    return best_temperature, {
        "status": "ok", "selected_temperature": best_temperature,
        "calibration_cycle_equal_mean_nll": best_score,
        "temperature_at_grid_boundary": bool(boundary),
        "warning": "calibration_temperature_boundary" if boundary else None,
        "candidates": per_temperature,
    }


def _validation_loss(head_id: str, model: ConditionalGMM | GaussianRidge, temperature: float, stage: StageRows, validation_slice: slice) -> float:
    if head_id in ONE_H_IDS:
        first_nll = -model.logpdf(stage.inputs[head_id][validation_slice], stage.x1[validation_slice], temperature)
        later_id = head_id
        later_nll = -model.logpdf(stage.later_inputs[later_id][validation_slice], stage.x2[validation_slice], temperature)
        return _cycle_equal_mean(first_nll + later_nll, stage.cycle_ids[validation_slice], stage.cycle_ranges[2])
    target = stage.x1[validation_slice] if head_id in ONE_H_IDS else stage.target_2h[validation_slice]
    nll = -model.logpdf(stage.inputs[head_id][validation_slice], target, temperature)
    return _cycle_equal_mean(nll, stage.cycle_ids[validation_slice], stage.cycle_ranges[2])


def _fit_gmm_grid(head_id: str, stage: StageRows, profile: RunProfile) -> tuple[dict[str, Any], ConditionalGMM]:
    fit_slice, cal_slice, val_slice = stage.part_slices
    fit_range = stage.cycle_ranges[0]
    fit_weights = cycle_balanced_weights(stage.cycle_ids[fit_slice], fit_range)
    fit_output = stage.x1[fit_slice] if head_id in ONE_H_IDS else stage.target_2h[fit_slice]
    cal_output = stage.x1[cal_slice] if head_id in ONE_H_IDS else stage.target_2h[cal_slice]
    audits: list[dict[str, Any]] = []
    best: tuple[tuple[float, int, float], dict[str, Any], ConditionalGMM] | None = None
    for components in profile.gmm_components:
        for eta in profile.eta_grid:
            audit: dict[str, Any] = {"components": int(components), "eta": float(eta), "status": "started", "chosen_seed": None, "start_diagnostics": []}
            try:
                model = fit_conditional_gmm(stage.inputs[head_id][fit_slice], fit_output, fit_weights, components=int(components), eta=float(eta))
                temperature, calibration = _select_temperature(
                    model, stage.inputs[head_id][cal_slice], cal_output, stage.cycle_ids[cal_slice], stage.cycle_ranges[1], profile.temperature_grid
                )
                validation_nll = _validation_loss(head_id, model, temperature, stage, val_slice)
                audit.update({
                    "status": "ok", "source_weighted_joint_loglikelihood": float(model.source_weighted_joint_loglikelihood),
                    "chosen_seed": model.chosen_seed, "start_diagnostics": [dict(item) for item in model.start_diagnostics],
                    "selected_temperature": temperature, "temperature_boundary": bool(calibration["temperature_at_grid_boundary"]),
                    "calibration_cycle_equal_mean_nll": calibration["calibration_cycle_equal_mean_nll"],
                    "validation_cycle_equal_mean_nll": validation_nll,
                })
                key = (validation_nll, int(components), -float(eta))
                if best is None or key < best[0]:
                    best = (key, {"components": int(components), "eta": float(eta), "temperature": temperature, "calibration": calibration, "validation_nll": validation_nll}, model)
            except Exception as error:
                audit.update({"status": getattr(error, "status", "unexpected_exception"), "error_type": type(error).__name__, "error": str(error), "context": getattr(error, "context", {}), "traceback": traceback.format_exc()})
                if isinstance(error, NumericalFailure) and "starts" in error.context:
                    audit["start_diagnostics"] = error.context["starts"]
            audits.append(audit)
    if best is None:
        raise NumericalFailure(f"no frozen GMM candidate is valid for {head_id}", "no_valid_candidate", {"candidates": audits})
    _, chosen, model = best
    return {
        "status": "ok", "selected": {key: value for key, value in chosen.items() if key != "calibration"},
        "calibration_selection": chosen["calibration"], "candidate_audits": audits,
    }, model


def _fit_ridge_grid(head_id: str, stage: StageRows, profile: RunProfile) -> tuple[dict[str, Any], GaussianRidge]:
    fit_slice, cal_slice, val_slice = stage.part_slices
    fit_range = stage.cycle_ranges[0]
    fit_weights = cycle_balanced_weights(stage.cycle_ids[fit_slice], fit_range)
    audits: list[dict[str, Any]] = []
    best: tuple[tuple[float, float], dict[str, Any], GaussianRidge] | None = None
    for regularization in profile.ridge_lambda_grid:
        audit: dict[str, Any] = {"lambda": float(regularization), "status": "started"}
        try:
            model = fit_gaussian_ridge(stage.inputs[head_id][fit_slice], stage.target_2h[fit_slice], fit_weights, float(regularization))
            temperature, calibration = _select_temperature(
                model, stage.inputs[head_id][cal_slice], stage.target_2h[cal_slice], stage.cycle_ids[cal_slice], stage.cycle_ranges[1], profile.temperature_grid
            )
            validation_nll = _validation_loss(head_id, model, temperature, stage, val_slice)
            audit.update({"status": "ok", "selected_temperature": temperature,
                          "temperature_boundary": bool(calibration["temperature_at_grid_boundary"]),
                          "calibration_cycle_equal_mean_nll": calibration["calibration_cycle_equal_mean_nll"],
                          "validation_cycle_equal_mean_nll": validation_nll})
            key = (validation_nll, -float(regularization))
            if best is None or key < best[0]:
                best = (key, {"lambda": float(regularization), "temperature": temperature, "calibration": calibration, "validation_nll": validation_nll}, model)
        except Exception as error:
            audit.update({"status": getattr(error, "status", "unexpected_exception"), "error_type": type(error).__name__, "error": str(error), "context": getattr(error, "context", {}), "traceback": traceback.format_exc()})
        audits.append(audit)
    if best is None:
        raise NumericalFailure("no frozen Ridge candidate is valid", "no_valid_candidate", {"candidates": audits})
    _, chosen, model = best
    return {"status": "ok", "selected": {key: value for key, value in chosen.items() if key != "calibration"},
            "calibration_selection": chosen["calibration"], "candidate_audits": audits}, model


def _fit_final_model(head_id: str, config: Mapping[str, Any], stage: StageRows) -> tuple[ConditionalGMM | GaussianRidge, float, dict[str, Any]]:
    fit_slice, cal_slice, _test_slice = stage.part_slices
    fit_weights = cycle_balanced_weights(stage.cycle_ids[fit_slice], stage.cycle_ranges[0])
    if head_id == "fullY_Ridge_direct_2h":
        model: ConditionalGMM | GaussianRidge = fit_gaussian_ridge(stage.inputs[head_id][fit_slice], stage.target_2h[fit_slice], fit_weights, float(config["lambda"]))
        cal_outputs = stage.target_2h[cal_slice]
    else:
        outputs = stage.x1[fit_slice] if head_id in ONE_H_IDS else stage.target_2h[fit_slice]
        model = fit_conditional_gmm(stage.inputs[head_id][fit_slice], outputs, fit_weights, components=int(config["components"]), eta=float(config["eta"]))
        cal_outputs = stage.x1[cal_slice] if head_id in ONE_H_IDS else stage.target_2h[cal_slice]
    temperature, calibration = _select_temperature(
        model, stage.inputs[head_id][cal_slice], cal_outputs, stage.cycle_ids[cal_slice], stage.cycle_ranges[1], config["temperature_grid"]
    )
    return model, temperature, calibration


def _safe_mean(values: np.ndarray) -> float | None:
    if values.size == 0 or not np.isfinite(values).all():
        return None
    return float(np.mean(values))


def _energy_score_batch(samples: np.ndarray, target: np.ndarray) -> float:
    count = samples.shape[0]
    observed = np.linalg.norm(samples - target[None, :], axis=1).mean()
    pairwise = np.linalg.norm(samples[:, None, :] - samples[None, :, :], axis=2)
    off_diagonal = float(np.sum(pairwise) - np.trace(pairwise))
    result = float(observed - off_diagonal / (2.0 * count * (count - 1)))
    if not math.isfinite(result):
        raise NumericalFailure("energy score is nonfinite", "nonfinite_score")
    return result


def _energy_distance_batch(first: np.ndarray, second: np.ndarray) -> float:
    count = first.shape[0]
    cross = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2).sum()
    first_pairwise = np.linalg.norm(first[:, None, :] - first[None, :, :], axis=2)
    second_pairwise = np.linalg.norm(second[:, None, :] - second[None, :, :], axis=2)
    first_within = float(np.sum(first_pairwise) - np.trace(first_pairwise)) / (count * (count - 1))
    second_within = float(np.sum(second_pairwise) - np.trace(second_pairwise)) / (count * (count - 1))
    result = float(2.0 * cross / (count * count) - first_within - second_within)
    if not math.isfinite(result):
        raise NumericalFailure("energy distance is nonfinite", "nonfinite_score")
    return result


def _sampling_seed(forecast_id: str, record_id: str, fold: int, origin: int, batch: int) -> int:
    seed_string = f"B1|forecast_id={forecast_id}|record={record_id}|fold={fold}|stage=final_test|origin={int(origin)}|batch={int(batch)}"
    digest = hashlib.sha256(seed_string.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def sample_composed_one(
    first_model: ConditionalGMM,
    first_input: np.ndarray,
    later_model: ConditionalGMM,
    x0: np.ndarray,
    later_driver: np.ndarray,
    clock_only: bool,
    rng: np.random.Generator,
    first_temperature: float,
    later_temperature: float,
    first_distribution: Any | None = None,
) -> np.ndarray:
    """Shared production/record adapter: draw x1, then x2 conditional on sampled x1."""
    first_law = first_distribution if first_distribution is not None else first_model.conditional(first_input, first_temperature)
    x1 = first_law.sample_one(0, rng)
    later_input = later_driver if clock_only else np.concatenate((x1, x0, later_driver))
    x2 = later_model.sample_one(later_input, rng, later_temperature)
    return np.concatenate((x2, x1))


def forecast_composed_from_record(
    y: Any,
    u_nom: Any,
    origin: int,
    record: Mapping[str, Any],
    chart: PCAChart,
    first_model: ConditionalGMM,
    later_model: ConditionalGMM,
    rng: np.random.Generator,
    first_temperature: float,
    later_temperature: float,
    clock_only: bool = False,
) -> np.ndarray:
    """Actual record-to-forecast adapter; reads only Y[t], Y[t-h], stored drive, and sampled x1."""
    signal = np.asarray(y, dtype=np.float64)
    driver = np.asarray(u_nom, dtype=np.float64)
    t = int(origin)
    if signal.ndim != 2 or driver.ndim != 1 or t < H or t + TWO_H >= signal.shape[0] or driver.shape[0] != signal.shape[0]:
        raise NumericalFailure("record forecast origin or array shapes are invalid", "support_failure")
    # Deliberately transform only observed initial-state rows. No future neural rows enter this adapter.
    initial = chart.transform(np.stack((signal[t], signal[t - H])))
    x0, xminus = initial[0], initial[1]
    first_driver = driver_features(driver, np.asarray([t]), H, float(record["analysis_phase_first_frame_rounded"]), float(record["analysis_phase_half_period_frames_rounded"]))[0]
    later_driver = driver_features(driver, np.asarray([t + H]), H, float(record["analysis_phase_first_frame_rounded"]), float(record["analysis_phase_half_period_frames_rounded"]))[0]
    first_input = first_driver if clock_only else np.concatenate((x0, xminus, first_driver))
    return sample_composed_one(first_model, first_input, later_model, x0, later_driver, clock_only, rng, first_temperature, later_temperature)


def _generate_law_draws(
    law_id: str,
    models: Mapping[str, tuple[ConditionalGMM | GaussianRidge, float]],
    stage: StageRows,
    row: int,
    record_id: str,
    fold: int,
    batches: int,
    samples_per_batch: int,
) -> np.ndarray:
    result = np.empty((batches, samples_per_batch, 6), dtype=np.float64)
    if law_id in DIRECT_2H_IDS:
        model, temperature = models[law_id]
        input_row = stage.inputs[law_id][row:row + 1]
        if isinstance(model, ConditionalGMM):
            law = model.conditional(input_row, temperature)
            for batch in range(batches):
                rng = np.random.Generator(np.random.PCG64(_sampling_seed(law_id, record_id, fold, int(stage.origins[row]), batch)))
                for sample_index in range(samples_per_batch):
                    result[batch, sample_index] = law.sample_one(0, rng)
        else:
            for batch in range(batches):
                rng = np.random.Generator(np.random.PCG64(_sampling_seed(law_id, record_id, fold, int(stage.origins[row]), batch)))
                for sample_index in range(samples_per_batch):
                    result[batch, sample_index] = model.sample_one(input_row, rng, temperature)
        return result
    if law_id not in ("state_composed_2h", "clock_product_2h"):
        raise ValueError(f"unknown six-dimensional forecast law {law_id}")
    head_id = "clock_h" if law_id == "clock_product_2h" else "state_h"
    first_model, first_temperature = models[head_id]
    later_model, later_temperature = models[head_id]
    if not isinstance(first_model, ConditionalGMM) or not isinstance(later_model, ConditionalGMM):
        raise NumericalFailure("composed forecast requires two native conditional GMM kernels", "model_failure")
    clock = law_id == "clock_product_2h"
    first_input = stage.inputs[head_id][row:row + 1]
    first_distribution = first_model.conditional(first_input, first_temperature)
    x0 = stage.x0[row]
    later_driver = stage.driver_later[row]
    for batch in range(batches):
        rng = np.random.Generator(np.random.PCG64(_sampling_seed(law_id, record_id, fold, int(stage.origins[row]), batch)))
        for sample_index in range(samples_per_batch):
            result[batch, sample_index] = sample_composed_one(
                first_model, first_input, later_model, x0, later_driver, clock, rng,
                first_temperature, later_temperature, first_distribution,
            )
    return result


def _pit_for_law(law_id: str, models: Mapping[str, tuple[ConditionalGMM | GaussianRidge, float]], stage: StageRows, test_slice: slice) -> np.ndarray:
    if law_id in DIRECT_2H_IDS:
        model, temperature = models[law_id]
        return model.rosenblatt(
            stage.inputs[law_id][test_slice], stage.target_2h[test_slice], temperature,
            coordinate_order=(3, 4, 5, 0, 1, 2),
        )
    if law_id in ("state_composed_2h", "clock_product_2h"):
        head = "clock_h" if law_id == "clock_product_2h" else "state_h"
        model, temperature = models[head]
        if not isinstance(model, ConditionalGMM):
            raise NumericalFailure("composed PIT requires conditional GMM kernel", "model_failure")
        first_pit = model.rosenblatt(stage.inputs[head][test_slice], stage.x1[test_slice], temperature)
        later_pit = model.rosenblatt(stage.later_inputs[head][test_slice], stage.x2[test_slice], temperature)
        return np.column_stack((first_pit, later_pit))
    raise ValueError(f"unknown PIT law {law_id}")


def _pit_cycle_report(pit_values: np.ndarray | None, status: str, stage: StageRows, test_slice: slice, test_cycles: Sequence[int], law_id: str) -> dict[str, Any]:
    coordinate_order = ([f"x1[{index}]" for index in range(3)] if law_id in ONE_H_IDS else [f"x1[{index}]" for index in range(3)] + [f"x2[{index}]" for index in range(3)])
    report: dict[str, Any] = {"status": status, "coordinate_order": coordinate_order, "cycles": {}}
    cycles = stage.cycle_ids[test_slice]
    if pit_values is None:
        for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
            support = int(np.count_nonzero(cycles == cycle))
            report["cycles"][str(cycle)] = {
                "status": "unsupported_no_origins" if support == 0 else "numerical_failure",
                "support": support, "coordinates": None,
            }
        return report
    report["status"] = "ok" if pit_values.shape[0] else "unsupported_no_origins"
    if pit_values.shape[1] != len(coordinate_order):
        raise NumericalFailure("PIT coordinate count differs from declared target order", "invalid_shape")
    cycles = stage.cycle_ids[test_slice]
    for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
        rows = pit_values[cycles == cycle]
        if rows.shape[0] == 0:
            report["cycles"][str(cycle)] = {"status": "unsupported_no_origins", "support": 0, "coordinates": None}
            continue
        coordinate_report = []
        for coordinate in range(rows.shape[1]):
            values = rows[:, coordinate]
            bin_ids = np.minimum((values * 10.0).astype(np.int64), 9)
            bin_counts = np.bincount(bin_ids, minlength=10).astype(np.int64)
            coverage: dict[str, Any] = {}
            for label, low, high in PIT_COVERAGE:
                count = int(np.count_nonzero((values >= low) & (values <= high)))
                coverage[label] = {"count": count, "denominator": int(values.size), "proportion": count / int(values.size)}
            coordinate_report.append({"bin_counts": bin_counts.tolist(), "support": int(values.size), "central_coverage": coverage})
        report["cycles"][str(cycle)] = {"status": "ok", "support": int(rows.shape[0]), "coordinates": coordinate_report}
    return report


def _cycle_metrics(
    stage: StageRows,
    test_slice: slice,
    test_cycles: Sequence[int],
    edges: np.ndarray,
    nll: Mapping[str, np.ndarray | None],
    es: Mapping[str, np.ndarray | None],
    es_batches: Mapping[str, np.ndarray | None],
    ed_batches: np.ndarray | None,
) -> tuple[dict[str, Any], dict[str, dict[int, float | None]]]:
    cycle_ids = stage.cycle_ids[test_slice]
    origins = stage.origins[test_slice]
    target_endpoints = origins + TWO_H
    endpoint_cycle = np.searchsorted(edges, target_endpoints, side="right").astype(np.int64) - 1
    cycle_result: dict[str, Any] = {}
    risk_values: dict[str, dict[int, float | None]] = {}
    for law_id in FORECAST_2H_IDS:
        rows: dict[str, Any] = {}
        nll_values = nll.get(law_id)
        es_values = es.get(law_id)
        batch_values = es_batches.get(law_id)
        risk_values[f"{law_id}:NLL"] = {}
        risk_values[f"{law_id}:ES"] = {}
        for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
            selected = cycle_ids == cycle
            support = int(np.count_nonzero(selected))
            if support == 0:
                rows[str(cycle)] = {"status": "unsupported_no_origins", "origin_count": 0, "nll": None, "energy_score": None, "energy_score_mcse": None, "boundary_crossing_endpoint_count": 0}
                risk_values[f"{law_id}:NLL"][cycle] = None
                risk_values[f"{law_id}:ES"][cycle] = None
                continue
            cycle_nll = None if nll_values is None else float(np.mean(nll_values[selected]))
            cycle_es = None if es_values is None else float(np.mean(es_values[selected]))
            if cycle_nll is not None and not math.isfinite(cycle_nll):
                cycle_nll = None
            if cycle_es is not None and not math.isfinite(cycle_es):
                cycle_es = None
            mcse = None
            if batch_values is not None:
                per_batch_cycle = np.mean(batch_values[selected], axis=0)
                mcse = float(np.std(per_batch_cycle, ddof=1) / math.sqrt(per_batch_cycle.size))
            crossing = int(np.count_nonzero(endpoint_cycle[selected] != cycle))
            rows[str(cycle)] = {
                "status": "ok" if cycle_nll is not None else "model_failure",
                "origin_count": support, "nll": cycle_nll, "energy_score": cycle_es,
                "energy_score_mcse": mcse, "boundary_crossing_endpoint_count": crossing,
            }
            risk_values[f"{law_id}:NLL"][cycle] = cycle_nll
            risk_values[f"{law_id}:ES"][cycle] = cycle_es
        cycle_result[law_id] = rows
    if ed_batches is not None:
        values = np.mean(ed_batches, axis=1)
        risk_values["state_composed_2h:ED-state_direct_2h"] = {}
        for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
            selected = cycle_ids == cycle
            risk_values["state_composed_2h:ED-state_direct_2h"][cycle] = float(np.mean(values[selected])) if np.any(selected) else None
    return cycle_result, risk_values


def _paired_risks(cycle_metrics: Mapping[str, Any], forecast_status: Mapping[str, Any], test_cycles: Sequence[int]) -> tuple[dict[str, Any], dict[str, dict[int, float | None]]]:
    result: dict[str, Any] = {}
    value_index: dict[str, dict[int, float | None]] = {}
    for first, second in REFERENCE_PAIRS:
        for metric in ("NLL", "ES"):
            pair_id = f"{first}-minus-{second}:{metric}"
            rows: dict[str, Any] = {}
            values: dict[int, float | None] = {}
            metric_status = "nll" if metric == "NLL" else "es"
            valid_models = forecast_status.get(first, {}).get(metric_status) == "ok" and forecast_status.get(second, {}).get(metric_status) == "ok"
            cycle_means: list[float] = []
            for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
                left = cycle_metrics.get(first, {}).get(str(cycle), {})
                right = cycle_metrics.get(second, {}).get(str(cycle), {})
                if not valid_models or left.get(metric.lower() if metric == "NLL" else "energy_score") is None or right.get(metric.lower() if metric == "NLL" else "energy_score") is None:
                    rows[str(cycle)] = {"status": "comparison_not_estimable", "value": None, "support": min(int(left.get("origin_count", 0)), int(right.get("origin_count", 0)))}
                    values[cycle] = None
                else:
                    key = "nll" if metric == "NLL" else "energy_score"
                    value = float(left[key]) - float(right[key])
                    rows[str(cycle)] = {"status": "ok", "value": value, "support": int(left["origin_count"])}
                    values[cycle] = value
                    cycle_means.append(value)
            valid_count = len(cycle_means)
            complete = valid_count == int(test_cycles[1]) - int(test_cycles[0])
            result[pair_id] = {
                "status": "ok" if valid_count else "comparison_not_estimable",
                "definition": "metric(first)-metric(second); negative means first has lower/better loss",
                "first_id": first, "second_id": second, "metric": metric,
                "cycles": rows,
                "cycle_equal_mean": float(np.mean(cycle_means)) if cycle_means else None,
                "cycle_median": float(np.median(cycle_means)) if cycle_means else None,
                "sign_counts": {"negative": int(np.count_nonzero(np.asarray(cycle_means) < 0.0)), "zero": int(np.count_nonzero(np.asarray(cycle_means) == 0.0)), "positive": int(np.count_nonzero(np.asarray(cycle_means) > 0.0))},
                "denominator": valid_count, "planned_cycle_count": int(test_cycles[1]) - int(test_cycles[0]),
                "summary_scope": "complete_planned_cycles" if complete else "partial_valid_only_descriptive",
            }
            value_index[pair_id] = values
    return result, value_index


def _energy_distance_report(
    ed_batches: np.ndarray | None,
    ed_failure: Mapping[str, Any] | None,
    forecast_status: Mapping[str, Mapping[str, Any]],
    cycle_ids: np.ndarray,
    test_cycles: Sequence[int],
) -> dict[str, Any]:
    if ed_failure is not None:
        missing_reason: Mapping[str, Any] = ed_failure
    else:
        missing_reason = {
            law: {"status": forecast_status[law]["es"], "reason": forecast_status[law]["es_failure"]}
            for law in ("state_composed_2h", "state_direct_2h")
            if forecast_status[law]["es"] != "ok"
        }
    per_origin_ed = None if ed_batches is None else np.mean(ed_batches, axis=1)
    cycle_metrics: dict[str, Any] = {}
    for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
        selected = cycle_ids == cycle
        support = int(np.count_nonzero(selected))
        if support == 0:
            cycle_metrics[str(cycle)] = {"status": "unsupported_no_origins", "value": None, "support": 0}
        elif per_origin_ed is not None:
            cycle_metrics[str(cycle)] = {
                "status": "ok", "value": float(np.mean(per_origin_ed[selected])), "support": support,
            }
        else:
            if ed_failure is not None:
                status = "numerical_failure"
            else:
                failures = [forecast_status[law]["es"] for law in ("state_composed_2h", "state_direct_2h") if forecast_status[law]["es"] != "ok"]
                status = "model_failure" if "model_failure" in failures else ("sampling_failure" if "sampling_failure" in failures else "numerical_failure")
            cycle_metrics[str(cycle)] = {
                "status": status, "value": None, "support": support, "reason": missing_reason,
            }
    supported_cycles = [row for row in cycle_metrics.values() if row["support"] > 0]
    status = "ok" if ed_batches is not None else (supported_cycles[0]["status"] if supported_cycles else "unsupported_no_origins")
    return {
        "first_id": "state_composed_2h", "second_id": "state_direct_2h",
        "status": status, "cycle_metrics": cycle_metrics,
    }


def _score_test_stage(
    stage: StageRows,
    test_slice: slice,
    test_cycles: Sequence[int],
    edges: np.ndarray,
    record_id: str,
    fold_index: int,
    fitted: Mapping[str, dict[str, Any]],
    profile: RunProfile,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    n_test = int(test_slice.stop - test_slice.start)
    models: dict[str, tuple[ConditionalGMM | GaussianRidge, float]] = {
        head: (entry["model"], float(entry["temperature"]))
        for head, entry in fitted.items() if entry.get("status") == "ok"
    }
    model_status = {head: {"status": entry.get("status"), "error": entry.get("error")} for head, entry in fitted.items()}
    native_nll: dict[str, np.ndarray | None] = {"state_h": None, "clock_h": None}
    for head in ONE_H_IDS:
        if head in models:
            model, temperature = models[head]
            try:
                native_nll[head] = -model.logpdf(stage.inputs[head][test_slice], stage.x1[test_slice], temperature)
            except Exception as error:
                model_status[head] = {"status": "failed", "error": str(error)}
                models.pop(head, None)
    nll: dict[str, np.ndarray | None] = {law: None for law in FORECAST_2H_IDS}
    for head in DIRECT_2H_IDS:
        if head in models:
            model, temperature = models[head]
            try:
                nll[head] = -model.logpdf(stage.inputs[head][test_slice], stage.target_2h[test_slice], temperature)
            except Exception as error:
                model_status[head] = {"status": "failed", "error": str(error)}
                models.pop(head, None)
    for law_id, head in (("state_composed_2h", "state_h"), ("clock_product_2h", "clock_h")):
        if head in models:
            model, temperature = models[head]
            try:
                nll[law_id] = -model.logpdf(stage.inputs[head][test_slice], stage.x1[test_slice], temperature) - model.logpdf(stage.later_inputs[head][test_slice], stage.x2[test_slice], temperature)
            except Exception as error:
                model_status[head] = {"status": "failed", "error": str(error)}
                models.pop(head, None)

    es: dict[str, np.ndarray | None] = {law: None for law in FORECAST_2H_IDS}
    es_batch_values: dict[str, np.ndarray | None] = {law: None for law in FORECAST_2H_IDS}
    draws: dict[str, np.ndarray] = {}
    es_failures: dict[str, dict[str, Any]] = {}
    for law_id in FORECAST_2H_IDS:
        required_heads = ("state_h",) if law_id == "state_composed_2h" else (("clock_h",) if law_id == "clock_product_2h" else (law_id,))
        if any(head not in models for head in required_heads):
            continue
        try:
            law_draws = np.empty((n_test, profile.batches, profile.samples_per_batch, 6), dtype=np.float64)
            scores = np.empty((n_test, profile.batches), dtype=np.float64)
            for local_row, stage_row in enumerate(range(test_slice.start, test_slice.stop)):
                samples = _generate_law_draws(law_id, models, stage, stage_row, record_id, fold_index, profile.batches, profile.samples_per_batch)
                law_draws[local_row] = samples
                for batch in range(profile.batches):
                    scores[local_row, batch] = _energy_score_batch(samples[batch], stage.target_2h[stage_row])
            if law_id in ("state_composed_2h", "state_direct_2h"):
                draws[law_id] = law_draws
            es_batch_values[law_id] = scores
            es[law_id] = np.mean(scores, axis=1)
        except Exception as error:
            es_failures[law_id] = {
                "status": "sampling_failure", "error_type": type(error).__name__, "error": str(error),
                "failure_status": getattr(error, "status", "unexpected_exception"),
                "traceback": traceback.format_exc(),
            }

    ed_batches: np.ndarray | None = None
    ed_failure: dict[str, Any] | None = None
    if "state_composed_2h" in draws and "state_direct_2h" in draws:
        try:
            ed_batches = np.empty((n_test, profile.batches), dtype=np.float64)
            for row in range(n_test):
                for batch in range(profile.batches):
                    ed_batches[row, batch] = _energy_distance_batch(draws["state_composed_2h"][row, batch], draws["state_direct_2h"][row, batch])
        except Exception as error:
            ed_batches = None
            ed_failure = {
                "status": "numerical_failure", "error_type": type(error).__name__, "error": str(error),
                "failure_status": getattr(error, "status", "unexpected_exception"),
                "traceback": traceback.format_exc(),
            }
    forecast_status: dict[str, dict[str, Any]] = {}
    for law in FORECAST_2H_IDS:
        head = "state_h" if law == "state_composed_2h" else ("clock_h" if law == "clock_product_2h" else law)
        nll_status = "ok" if nll[law] is not None else "model_failure"
        nll_reason = None if nll_status == "ok" else model_status.get(head, {"status": "model_failure"})
        if es[law] is not None:
            es_status, es_reason = "ok", None
        elif law in es_failures:
            es_status, es_reason = "sampling_failure", es_failures[law]
        elif head not in models:
            es_status, es_reason = "model_failure", model_status.get(head, {"status": "missing_dependency", "head": head})
        else:
            es_status, es_reason = "numerical_failure", {"status": "score_missing_without_sampler_error"}
        forecast_status[law] = {"nll": nll_status, "nll_failure": nll_reason, "es": es_status, "es_failure": es_reason}
    cycle_metrics, cycle_value_index = _cycle_metrics(stage, test_slice, test_cycles, edges, nll, es, es_batch_values, ed_batches)
    paired, paired_values = _paired_risks(cycle_metrics, forecast_status, test_cycles)

    pit_reports: dict[str, Any] = {}
    pit_arrays: dict[str, np.ndarray] = {}
    for law_id in ("state_h", "clock_h") + FORECAST_2H_IDS:
        required = (law_id,) if law_id in ONE_H_IDS + DIRECT_2H_IDS else (("state_h",) if law_id == "state_composed_2h" else ("clock_h",))
        if any(head not in models for head in required):
            pit_reports[law_id] = _pit_cycle_report(None, "numerical_failure", stage, test_slice, test_cycles, law_id)
            continue
        try:
            if law_id in ONE_H_IDS:
                model, temperature = models[law_id]
                pit = model.rosenblatt(stage.inputs[law_id][test_slice], stage.x1[test_slice], temperature)
            else:
                pit = _pit_for_law(law_id, models, stage, test_slice)
            pit_arrays[law_id] = pit
            pit_reports[law_id] = _pit_cycle_report(pit, "ok", stage, test_slice, test_cycles, law_id)
        except Exception as error:
            pit_report = _pit_cycle_report(None, "numerical_failure", stage, test_slice, test_cycles, law_id)
            pit_report.update({
                "error_type": type(error).__name__, "error": str(error),
                "failure_status": getattr(error, "status", "unexpected_exception"),
                "traceback": traceback.format_exc(),
            })
            pit_reports[law_id] = pit_report

    energy_distance = _energy_distance_report(ed_batches, ed_failure, forecast_status, stage.cycle_ids[test_slice], test_cycles)
    artifact_arrays: dict[str, np.ndarray] = {
        "origins": stage.origins[test_slice], "origin_cycle_ids": stage.cycle_ids[test_slice],
        "x0": stage.x0[test_slice], "xminus": stage.xminus[test_slice],
        "x1": stage.x1[test_slice], "x2": stage.x2[test_slice], "target_2h_x2_x1": stage.target_2h[test_slice],
        "driver_first": stage.driver_first[test_slice], "driver_later": stage.driver_later[test_slice],
    }
    for head in FIT_HEAD_IDS:
        if head in stage.inputs:
            artifact_arrays[f"input__{head}"] = stage.inputs[head][test_slice]
    for head in ONE_H_IDS:
        artifact_arrays[f"later_input__{head}"] = stage.later_inputs[head][test_slice]
    for head, values in native_nll.items():
        if values is not None:
            artifact_arrays[f"native_nll__{head}"] = values
    for law, values in nll.items():
        if values is not None:
            artifact_arrays[f"nll__{law}"] = values
    for law, values in es.items():
        if values is not None:
            artifact_arrays[f"es__{law}"] = values
    for law, values in es_batch_values.items():
        if values is not None:
            artifact_arrays[f"es_batches__{law}"] = values
    if ed_batches is not None:
        artifact_arrays["ed_batches__state_composed_2h__state_direct_2h"] = ed_batches
    for law, values in pit_arrays.items():
        artifact_arrays[f"pit__{law}"] = values

    top_nll = {law: {"status": "ok", "origin_mean_nll": float(np.mean(values))} if values is not None else {"status": "model_failure", "origin_mean_nll": None} for law, values in nll.items()}
    for head, values in native_nll.items():
        top_nll[head] = {"status": "ok", "origin_mean_nll": float(np.mean(values))} if values is not None else {"status": "model_failure", "origin_mean_nll": None}
    native_cycle_ids = stage.cycle_ids[test_slice]
    native_one_h_cycle_nll: dict[str, dict[str, Any]] = {}
    for head, values in native_nll.items():
        per_cycle: dict[str, Any] = {}
        for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
            selected = native_cycle_ids == cycle
            support = int(np.count_nonzero(selected))
            if support == 0:
                per_cycle[str(cycle)] = {"status": "unsupported_no_origins", "mean_nll": None, "support": 0}
            elif values is None:
                per_cycle[str(cycle)] = {"status": "model_failure", "mean_nll": None, "support": support, "failure": model_status.get(head)}
            else:
                mean_nll = float(np.mean(values[selected]))
                per_cycle[str(cycle)] = {"status": "ok", "mean_nll": mean_nll, "support": support}
        native_one_h_cycle_nll[head] = per_cycle
    return {
        "status": "ok" if any(value is not None for value in nll.values()) else "comparison_not_estimable",
        "native_nll": top_nll,
        "native_one_h_cycle_nll": native_one_h_cycle_nll,
        "forecast_law_status": forecast_status,
        "cycle_metrics": cycle_metrics,
        "paired_risk_differences": paired,
        "energy_distance": energy_distance,
        "held_out_rosenblatt_pit": pit_reports,
        "sampling_failures": es_failures,
    }, artifact_arrays


def _head_failure(error: Exception, audit: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"status": "failed", "error_type": type(error).__name__, "error": str(error),
            "failure_status": getattr(error, "status", "unexpected_exception"),
            "context": getattr(error, "context", {}), "traceback": traceback.format_exc(),
            "selection": dict(audit or {})}


def _final_range_from_protocol(fold: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    inner = fold["inner"]
    final = fold["final"]
    return (
        {"fit": inner["fit_cycles"], "calibration": inner["calibration_cycles"], "validation": inner["validation_cycles"]},
        {"fit": final["fit_cycles"], "calibration": final["calibration_cycles"], "test": final["test_cycles"]},
    )


def _ranges_to_tuple(parts: Mapping[str, Sequence[int]], keys: Sequence[str]) -> tuple[tuple[int, int], ...]:
    return tuple((int(parts[key][0]), int(parts[key][1])) for key in keys)


def run_fold(
    y: Any,
    u_nom: Any,
    record: Mapping[str, Any],
    protocol: Mapping[str, Any],
    edges: Any,
    fold: Mapping[str, Any],
    record_id: str,
    profile: RunProfile | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Run one complete inner-selection/final-refit/calibration/test fold."""
    selected_profile = profile or production_profile(protocol)
    if selected_profile.synthetic_only is False and selected_profile.label != "normative_production":
        raise NumericalFailure("non-production profile is forbidden for real data", "execution_guard_failure")
    signal = _finite_matrix(y, "record signal")
    driver = np.asarray(u_nom, dtype=np.float64)
    edge_array = np.asarray(edges, dtype=np.int64)
    if driver.shape != (signal.shape[0],) or not np.isfinite(driver).all():
        raise NumericalFailure("stored driver must have one finite value per frame", "invalid_shape")
    fold_index = int(fold.get("fold", fold.get("index_one_based", 0)))
    if fold_index < 1:
        raise NumericalFailure("outer-fold index is invalid", "protocol_contract_error")
    inner_ranges, final_ranges = _final_range_from_protocol(fold)
    inner_stage = _build_stage(signal, driver, record, edge_array, _ranges_to_tuple(inner_ranges, ("fit", "calibration", "validation")))
    final_stage = _build_stage(signal, driver, record, edge_array, _ranges_to_tuple(final_ranges, ("fit", "calibration", "test")))
    inner_fit = inner_stage.part_slices[0]
    inner_cal = inner_stage.part_slices[1]
    inner_val = inner_stage.part_slices[2]
    final_fit = final_stage.part_slices[0]
    final_cal = final_stage.part_slices[1]
    final_test = final_stage.part_slices[2]
    heads: dict[str, dict[str, Any]] = {}
    inner_models: dict[str, ConditionalGMM | GaussianRidge] = {}
    selected_configs: dict[str, dict[str, Any]] = {}
    for head in FIT_HEAD_IDS:
        try:
            if head == "fullY_Ridge_direct_2h":
                selection, _ = _fit_ridge_grid(head, inner_stage, selected_profile)
            else:
                selection, _ = _fit_gmm_grid(head, inner_stage, selected_profile)
            selected_configs[head] = dict(selection["selected"])
            heads[head] = {"status": "selected", "selection": selection}
        except Exception as error:
            heads[head] = _head_failure(error)
    fitted: dict[str, dict[str, Any]] = {}
    final_parameters: dict[str, Any] = {}
    for head in FIT_HEAD_IDS:
        if head not in selected_configs:
            fitted[head] = {"status": "failed", "error": heads[head].get("error", "inner selection failed"), "selection": heads[head].get("selection", {})}
            final_parameters[head] = {"status": "failed", **heads[head]}
            continue
        try:
            config = dict(selected_configs[head])
            config["temperature_grid"] = selected_profile.temperature_grid
            model, temperature, calibration = _fit_final_model(head, config, final_stage)
            fitted[head] = {"status": "ok", "model": model, "temperature": temperature,
                            "selection": heads[head]["selection"], "final_calibration": calibration}
            final_parameters[head] = {
                "status": "ok", "kind": "conditional_gmm" if isinstance(model, ConditionalGMM) else "gaussian_ridge",
                "model": model.to_json_dict(), "temperature": float(temperature),
                "calibration": calibration,
                "inner_selection": heads[head]["selection"],
                "selected_configuration": selected_configs[head],
            }
        except Exception as error:
            fitted[head] = {"status": "failed", "error": f"{type(error).__name__}: {error}", "selection": heads[head]["selection"]}
            heads[head] = {"status": "failed", "error_type": type(error).__name__, "error": str(error),
                           "failure_status": getattr(error, "status", "unexpected_exception"),
                           "context": getattr(error, "context", {}), "traceback": traceback.format_exc(),
                           "selection": heads[head]["selection"]}
            final_parameters[head] = {"status": "failed", "error_type": type(error).__name__, "error": str(error),
                                      "failure_status": getattr(error, "status", "unexpected_exception"),
                                      "context": getattr(error, "context", {}), "traceback": traceback.format_exc(),
                                      "inner_selection": heads[head]["selection"]}
    summary, artifact_arrays = _score_test_stage(
        final_stage, final_test, final_ranges["test"], edge_array, record_id, fold_index, fitted, selected_profile
    )
    fold_parameters = {
        "schema": "toyoshima_b1_fold_parameters_v1", "status": "ok", "record_id": record_id, "outer_fold": fold_index,
        "profile": selected_profile.label, "synthetic_only_profile": selected_profile.synthetic_only,
        "sampling_profile": {
            "gmm_components": list(selected_profile.gmm_components), "eta_grid": list(selected_profile.eta_grid),
            "ridge_lambda_grid": list(selected_profile.ridge_lambda_grid), "temperature_grid": list(selected_profile.temperature_grid),
            "batches": int(selected_profile.batches), "samples_per_batch": int(selected_profile.samples_per_batch),
            "label": selected_profile.label, "synthetic_only": bool(selected_profile.synthetic_only),
        },
        "final_test_cycles": list(final_ranges["test"]), "cycle_edges_frame": edge_array.tolist(),
        "seed_derivation": "SHA-256 UTF-8 B1|forecast_id={fixed_6d_forecast_id}|record={4_or_6}|fold={1_or_2}|stage=final_test|origin={decimal_t}|batch={zero_based_profile_batch}; first 8 bytes unsigned big-endian; Generator(PCG64(seed)); independent forecast-ID streams.",
        "pca_chart": final_stage.chart.to_json_dict(), "fit_heads": final_parameters,
        "test_score_summary": summary,
        "coordinate_contract": {"state_order": ["x_t", "x_(t-h)"], "direct_target_order": ["x2", "x1"], "dirac_lag_copy": "S_(t+h)=(x1,x0)"},
    }
    fit_cycle_counts = {"inner": list(inner_stage.counts), "final": list(final_stage.counts)}
    model_summary = {
        head: ({key: value for key, value in entry.items() if key != "model"} | {"model_type": "ConditionalGMM" if isinstance(entry.get("model"), ConditionalGMM) else ("GaussianRidge" if isinstance(entry.get("model"), GaussianRidge) else None), "temperature": entry.get("temperature")})
        for head, entry in fitted.items()
    }
    fold_summary = {
        "status": summary["status"], "record_id": record_id, "outer_fold": fold_index,
        "profile": selected_profile.label,
        "support": {
            "inner_cycle_ranges": {key: list(value) for key, value in inner_ranges.items()},
            "inner_origin_counts_fit_calibration_validation": list(inner_stage.counts),
            "final_cycle_ranges": {key: list(value) for key, value in final_ranges.items()},
            "final_origin_counts_fit_calibration_test": list(final_stage.counts),
            "test_origin_count": int(final_stage.counts[2]),
            "test_cycle_count": int(final_ranges["test"][1] - final_ranges["test"][0]),
        },
        "pca": {"chart": final_stage.chart.to_json_dict(), "inner_chart": inner_stage.chart.to_json_dict()},
        "fit_heads": heads, "final_model_status": model_summary,
        "native_nll": summary["native_nll"], "native_one_h_cycle_nll": summary["native_one_h_cycle_nll"],
        "forecast_law_status": summary["forecast_law_status"], "cycle_metrics": summary["cycle_metrics"],
        "paired_risk_differences": summary["paired_risk_differences"], "energy_distance": summary["energy_distance"],
        "held_out_rosenblatt_pit": summary["held_out_rosenblatt_pit"],
        "sampling_failures": summary["sampling_failures"],
        "parameter_artifact": f"outer_{fold_index}_parameters.json",
        "replay_artifact": f"outer_{fold_index}_replay.npz",
    }
    artifact_arrays["inner_cycle_counts_fit_cal_validation"] = np.asarray(inner_stage.counts, dtype=np.int64)
    artifact_arrays["final_cycle_counts_fit_cal_test"] = np.asarray(final_stage.counts, dtype=np.int64)
    artifact_arrays["fit_cycle_counts"] = np.asarray(fit_cycle_counts["final"], dtype=np.int64)
    return fold_summary, fold_parameters, artifact_arrays


def _fold_failure_outputs(
    error: Exception,
    protocol: Mapping[str, Any],
    record_id: str,
    fold: Mapping[str, Any],
    edges: np.ndarray,
    profile: RunProfile,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    fold_index = int(fold["fold"])
    final_ranges = fold["final"]
    inner_ranges = fold["inner"]
    test_cycles = tuple(int(value) for value in final_ranges["test_cycles"])
    cycle_support = {
        cycle: int(origins_for_cycle_range(edges, (cycle, cycle + 1)).size)
        for cycle in range(*test_cycles)
    }
    failure = {
        "error_type": type(error).__name__, "error": str(error),
        "failure_status": getattr(error, "status", "unexpected_exception"),
        "context": getattr(error, "context", {}), "traceback": traceback.format_exc(),
    }
    cycle_metrics: dict[str, Any] = {}
    for law in FORECAST_2H_IDS:
        cycle_metrics[law] = {}
        for cycle, support in cycle_support.items():
            status = "unsupported_no_origins" if support == 0 else "model_failure"
            cycle_metrics[law][str(cycle)] = {
                "status": status, "origin_count": support, "nll": None, "energy_score": None,
                "energy_score_mcse": None, "boundary_crossing_endpoint_count": None,
                "failure": failure if support else None,
            }
    paired: dict[str, Any] = {}
    for first, second in REFERENCE_PAIRS:
        for metric in ("NLL", "ES"):
            pair_id = f"{first}-minus-{second}:{metric}"
            rows = {}
            for cycle, support in cycle_support.items():
                rows[str(cycle)] = {
                    "status": "comparison_not_estimable", "value": None, "support": support,
                    "reason": "unsupported_no_origins" if support == 0 else "fold_failure",
                }
            paired[pair_id] = {
                "status": "comparison_not_estimable", "definition": "metric(first)-metric(second); negative means first has lower/better loss",
                "first_id": first, "second_id": second, "metric": metric, "cycles": rows,
                "cycle_equal_mean": None, "cycle_median": None,
                "sign_counts": {"negative": 0, "zero": 0, "positive": 0},
                "denominator": 0, "planned_cycle_count": len(cycle_support),
                "summary_scope": "partial_valid_only_descriptive",
            }
    pit: dict[str, Any] = {}
    for law in ONE_H_IDS + FORECAST_2H_IDS:
        pit[law] = {
            "status": "numerical_failure", "error": failure, "coordinate_order": None,
            "cycles": {
                str(cycle): {
                    "status": "unsupported_no_origins" if support == 0 else "numerical_failure",
                    "support": support, "coordinates": None,
                    "failure": failure if support else None,
                }
                for cycle, support in cycle_support.items()
            },
        }
    nll_status = {
        law: {"status": "unsupported_no_origins" if not any(cycle_support.values()) else "model_failure", "origin_mean_nll": None, "failure": failure}
        for law in ONE_H_IDS + FORECAST_2H_IDS
    }
    native_cycle_nll = {
        head: {
            str(cycle): {
                "status": "unsupported_no_origins" if support == 0 else "model_failure",
                "mean_nll": None, "support": support, "failure": failure if support else None,
            }
            for cycle, support in cycle_support.items()
        }
        for head in ONE_H_IDS
    }
    forecast_law_status = {
        law: {
            "nll": "unsupported_no_origins" if not any(cycle_support.values()) else "model_failure",
            "nll_failure": failure if any(cycle_support.values()) else None,
            "es": "unsupported_no_origins" if not any(cycle_support.values()) else "model_failure",
            "es_failure": failure if any(cycle_support.values()) else None,
        }
        for law in FORECAST_2H_IDS
    }
    ed_cycle_metrics = {
        str(cycle): {
            "status": "unsupported_no_origins" if support == 0 else "numerical_failure",
            "value": None, "support": support, "reason": failure if support else None,
        }
        for cycle, support in cycle_support.items()
    }
    edge_array = np.asarray(edges, dtype=np.int64)

    def range_count(cycle_range: Sequence[int]) -> int:
        return int(origins_for_cycle_range(edge_array, cycle_range).size)

    inner_counts = [range_count(inner_ranges[key]) for key in ("fit_cycles", "calibration_cycles", "validation_cycles")]
    final_counts = [range_count(final_ranges[key]) for key in ("fit_cycles", "calibration_cycles", "test_cycles")]
    head_failures = {head: {"status": "failed_before_fit", **failure} for head in FIT_HEAD_IDS}
    summary = {
        "status": "fold_failure", "record_id": record_id, "outer_fold": fold_index, "profile": profile.label,
        "failure": failure,
        "support": {
            "inner_cycle_ranges": {key: list(value) for key, value in inner_ranges.items()},
            "inner_origin_counts_fit_calibration_validation": inner_counts,
            "final_cycle_ranges": {key: list(value) for key, value in final_ranges.items()},
            "final_origin_counts_fit_calibration_test": final_counts,
            "test_origin_count": final_counts[2], "test_cycle_count": len(cycle_support),
            "test_cycle_origin_counts": {str(cycle): support for cycle, support in cycle_support.items()},
        },
        "fit_heads": head_failures, "final_model_status": head_failures,
        "native_nll": nll_status, "native_one_h_cycle_nll": native_cycle_nll,
        "forecast_law_status": forecast_law_status,
        "cycle_metrics": cycle_metrics, "paired_risk_differences": paired,
        "energy_distance": {
            "first_id": "state_composed_2h", "second_id": "state_direct_2h",
            "status": "numerical_failure" if any(cycle_support.values()) else "unsupported_no_origins",
            "cycle_metrics": ed_cycle_metrics,
        },
        "held_out_rosenblatt_pit": pit, "sampling_failures": {"fold": failure},
        "parameter_artifact": f"outer_{fold_index}_parameters.json", "replay_artifact": None,
    }
    profile_payload = {
        "gmm_components": list(profile.gmm_components), "eta_grid": list(profile.eta_grid),
        "ridge_lambda_grid": list(profile.ridge_lambda_grid), "temperature_grid": list(profile.temperature_grid),
        "batches": int(profile.batches), "samples_per_batch": int(profile.samples_per_batch),
        "label": profile.label, "synthetic_only": bool(profile.synthetic_only),
    }
    parameters = {
        "schema": "toyoshima_b1_fold_parameters_v1", "status": "fold_failure",
        "record_id": record_id, "outer_fold": fold_index, "sampling_profile": profile_payload,
        "final_test_cycles": list(test_cycles), "cycle_edges_frame": edge_array.tolist(),
        "fit_heads": {head: {"status": "failed", **failure} for head in FIT_HEAD_IDS},
        "failure_report": summary,
    }
    return summary, parameters, {}


def run_record(
    y: Any,
    u_nom: Any,
    protocol: Mapping[str, Any],
    record_id: str,
    profile: RunProfile | None = None,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[int, dict[str, np.ndarray]]]:
    """Analyze one record independently using its frozen B1 folds."""
    if record_id not in protocol["records"]:
        raise NumericalFailure(f"record {record_id} is not in the B1 protocol", "protocol_contract_error")
    record = protocol["records"][record_id]
    edges = np.asarray(record["cycle_edges_frame"], dtype=np.int64)
    all_folds: dict[int, dict[str, Any]] = {}
    all_parameters: dict[int, dict[str, Any]] = {}
    all_artifacts: dict[int, dict[str, np.ndarray]] = {}
    fold_results: list[dict[str, Any]] = []
    selected_profile = profile or production_profile(protocol)
    for fold in protocol["common_support_and_splits"]["outer_folds"]:
        try:
            summary, parameters, arrays = run_fold(y, u_nom, record, protocol, edges, fold, record_id, selected_profile)
        except Exception as error:
            summary, parameters, arrays = _fold_failure_outputs(error, protocol, record_id, fold, edges, selected_profile)
        fold_id = int(fold["fold"])
        all_folds[fold_id] = summary
        all_parameters[fold_id] = parameters
        all_artifacts[fold_id] = arrays
        fold_results.append(summary)
    record_summary = {
        "schema": "toyoshima_b1_record_results_v1", "record_id": record_id,
        "status": "ok" if all(result["status"] == "ok" for result in fold_results) else "partial_model_or_fold_failure",
        "scope": "record-specific coordinates and fits; no pooling or cross-fold PCA alignment",
        "folds": fold_results,
        "paired_risk_across_folds": _aggregate_risk(fold_results, protocol, record_id),
    }
    return record_summary, all_folds, all_parameters, all_artifacts


def _aggregate_risk(folds: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any], record_id: str) -> dict[str, Any]:
    planned: dict[str, dict[int, float | None]] = {}
    for fold in folds:
        for pair_id, pair in fold["paired_risk_differences"].items():
            values = planned.setdefault(pair_id, {})
            for cycle, row in pair["cycles"].items():
                values[int(cycle)] = row["value"] if row["status"] == "ok" else None
    all_rows: dict[str, Any] = {}
    test_cycle_set: set[int] = set()
    for fold_spec in protocol["common_support_and_splits"]["outer_folds"]:
        start, stop = fold_spec["final"]["test_cycles"]
        test_cycle_set.update(range(int(start), int(stop)))
    for pair_id, values in planned.items():
        ordered = [values.get(cycle) for cycle in sorted(test_cycle_set)]
        valid = [float(value) for value in ordered if value is not None]
        complete = len(valid) == len(test_cycle_set)
        all_rows[pair_id] = {
            "status": "ok" if valid else "comparison_not_estimable", "record_id": record_id,
            "cycle_values": {str(cycle): values.get(cycle) for cycle in sorted(test_cycle_set)},
            "cycle_equal_mean": float(np.mean(valid)) if valid else None,
            "cycle_median": float(np.median(valid)) if valid else None,
            "sign_counts": {"negative": int(sum(value < 0 for value in valid)), "zero": int(sum(value == 0 for value in valid)), "positive": int(sum(value > 0 for value in valid))},
            "denominator": len(valid), "planned_test_cycles": len(test_cycle_set),
            "summary_scope": "complete_7_planned_test_cycles" if complete else "partial_valid_only_descriptive",
            "no_population_inference": True,
        }
    return all_rows


def replay_fold(parameters: Mapping[str, Any], arrays: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct saved final models and replay the complete held-out scoring path without fitting."""
    if parameters.get("schema") != "toyoshima_b1_fold_parameters_v1":
        raise NumericalFailure("fold parameter artifact schema is unsupported", "invalid_serialization")
    if parameters.get("status") == "fold_failure":
        return {
            "schema": "toyoshima_b1_replay_result_v1", "status": "fold_failure",
            "record_id": parameters["record_id"], "outer_fold": int(parameters["outer_fold"]),
            "prediction_replay_without_refit": True, "summary": parameters["failure_report"],
            "sampling_profile": parameters.get("sampling_profile"),
        }
    if parameters.get("status") != "ok":
        raise NumericalFailure("fold parameter artifact has no successful or recorded-failure status", "invalid_serialization")
    profile_payload = parameters.get("sampling_profile")
    if not isinstance(profile_payload, Mapping):
        raise NumericalFailure("fold parameter artifact is missing its sampling profile", "invalid_serialization")
    profile = RunProfile(
        tuple(int(value) for value in profile_payload["gmm_components"]),
        tuple(float(value) for value in profile_payload["eta_grid"]),
        tuple(float(value) for value in profile_payload["ridge_lambda_grid"]),
        tuple(float(value) for value in profile_payload["temperature_grid"]),
        int(profile_payload["batches"]), int(profile_payload["samples_per_batch"]),
        str(profile_payload["label"]), bool(profile_payload["synthetic_only"]),
    )
    if profile.label != parameters.get("profile") or profile.synthetic_only != bool(parameters.get("synthetic_only_profile")):
        raise NumericalFailure("fold profile identity differs between stored parameter fields", "invalid_serialization")
    origins = np.asarray(arrays["origins"], dtype=np.int64)
    n_origins = int(origins.size)
    if n_origins == 0:
        raise NumericalFailure("successful fold replay requires saved held-out origins", "invalid_serialization")
    target = _finite_matrix(arrays["target_2h_x2_x1"], "replay target")
    if target.shape != (n_origins, 6):
        raise NumericalFailure("replay target shape differs from origins", "invalid_serialization")
    edges = np.asarray(parameters["cycle_edges_frame"], dtype=np.int64)
    test_cycles = tuple(int(value) for value in parameters["final_test_cycles"])
    if edges.ndim != 1 or edges.size < 2 or len(test_cycles) != 2 or test_cycles[1] <= test_cycles[0]:
        raise NumericalFailure("replay support metadata is invalid", "invalid_serialization")
    fitted: dict[str, dict[str, Any]] = {}
    for head, entry in parameters["fit_heads"].items():
        if entry.get("status") != "ok":
            fitted[head] = {"status": "failed", "error": entry.get("error", entry.get("failure_status", "stored model failure"))}
            continue
        if entry.get("kind") == "conditional_gmm":
            model = ConditionalGMM.from_json_dict(entry["model"])
        elif entry.get("kind") == "gaussian_ridge":
            model = GaussianRidge.from_json_dict(entry["model"])
        else:
            raise NumericalFailure(f"unsupported saved model kind for {head}", "invalid_serialization")
        fitted[head] = {"status": "ok", "model": model, "temperature": float(entry["temperature"])}
    input_map = {head: _finite_matrix(arrays[f"input__{head}"], f"replay input {head}") for head in FIT_HEAD_IDS}
    later_input_map = {head: _finite_matrix(arrays[f"later_input__{head}"], f"replay later input {head}") for head in ONE_H_IDS}
    for head, values in tuple(input_map.items()) + tuple(later_input_map.items()):
        if values.shape[0] != n_origins:
            raise NumericalFailure(f"replay input row count differs for {head}", "invalid_serialization")
    x0 = _finite_matrix(arrays["x0"], "replay x0")
    xminus = _finite_matrix(arrays["xminus"], "replay xminus")
    x1 = _finite_matrix(arrays["x1"], "replay x1")
    x2 = _finite_matrix(arrays["x2"], "replay x2")
    driver_first = _finite_matrix(arrays["driver_first"], "replay first driver")
    driver_later = _finite_matrix(arrays["driver_later"], "replay later driver")
    numeric_fields = (x0, xminus, x1, x2, driver_first, driver_later)
    if any(values.shape[0] != n_origins for values in numeric_fields) or any(values.shape[1] != 3 for values in (x0, xminus, x1, x2)):
        raise NumericalFailure("replay stage arrays have inconsistent dimensions", "invalid_serialization")
    cycle_ids = np.asarray(arrays["origin_cycle_ids"], dtype=np.int64)
    if cycle_ids.shape != (n_origins,):
        raise NumericalFailure("replay origin cycle IDs differ from saved origins", "invalid_serialization")
    stage = StageRows(
        PCAChart.from_json_dict(parameters["pca_chart"]), origins, cycle_ids,
        x0, xminus, x1, x2, target, driver_first, driver_later,
        np.concatenate((driver_first, driver_later), axis=1),
        input_map, later_input_map, (n_origins, 0, 0),
        (slice(0, n_origins), slice(n_origins, n_origins), slice(n_origins, n_origins)),
        (test_cycles, test_cycles, test_cycles),
    )
    summary, replay_arrays = _score_test_stage(
        stage, slice(0, n_origins), test_cycles, edges, str(parameters["record_id"]),
        int(parameters["outer_fold"]), fitted, profile,
    )
    return {
        "schema": "toyoshima_b1_replay_result_v1", "status": summary["status"],
        "record_id": parameters["record_id"], "outer_fold": int(parameters["outer_fold"]),
        "prediction_replay_without_refit": True, "sampling_profile": dict(profile_payload),
        "seed_derivation": parameters["seed_derivation"], "origin_count": n_origins,
        "summary": summary, "arrays": replay_arrays,
    }

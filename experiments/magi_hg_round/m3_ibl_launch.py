"""MAGI-HG M3 six-animal IBL redevelopment comparison.

The runner trains every chart, coefficient and control on the fixed 180 s fit
phase, carries the local causal mean through the adjacent calibration phase, and
scores the immutable 180 s evaluation phase at common integer-second origins.
Only the fixed 40-unit panels and the three frozen windows are read.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0
from . import m0_ibl_sources as src
from . import m3_ibl_launch_intake as intake
from .m0_ibl_sources import IntakeError

PHASES = intake.PHASES
HORIZONS = (1, 5, 15, 30)
PLACEBO_SHIFT_ORIGINS = 37
FEATURE_NAMES = ("wheel_displacement_1s_rad", "trial_start_recency_s",
                 "stim_on_recency_s", "feedback_recency_s")
FEATURE_CAP_S = 180.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IntakeError(message)


def _phase_edges(start: int, end: int, bin_ms: int) -> np.ndarray:
    """Exact integer-millisecond edges; integer-second boundaries stay exact."""
    _require(isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer)),
             "Phase edges must be integer seconds")
    _require(isinstance(bin_ms, (int, np.integer)) and bin_ms > 0 and 1000 % bin_ms == 0,
             "Bin width must be a positive integer divisor of one second")
    start_ms, end_ms = int(start) * 1000, int(end) * 1000
    _require((end_ms - start_ms) % int(bin_ms) == 0, "Phase width is not an exact number of bins")
    edges = np.arange(start_ms, end_ms + int(bin_ms), int(bin_ms), dtype=np.int64) / 1000.0
    _require(len(edges) - 1 == (end_ms - start_ms) // int(bin_ms), "Phase edge construction lost a bin")
    return edges


def _unit_counts(times, clusters, ids, edges) -> np.ndarray:
    """Exact half-open counts for a fixed panel, preserving the supplied slot order."""
    times = np.asarray(times, dtype=np.float64)
    clusters = np.asarray(clusters)
    ids_array = np.asarray(ids, dtype=np.int64)
    edges = np.asarray(edges, dtype=np.float64)
    _require(times.ndim == 1 and clusters.shape == times.shape, "Spike times and clusters must be aligned")
    _require(ids_array.ndim == 1 and len(ids_array) and np.all(ids_array >= 0),
             "Panel unit IDs must be a nonempty nonnegative vector")
    _require(len(np.unique(ids_array)) == len(ids_array), "Panel unit IDs must be unique")
    _require(edges.ndim == 1 and len(edges) >= 2 and np.all(np.diff(edges) > 0),
             "Bin edges must be strictly increasing")
    _require(np.issubdtype(clusters.dtype, np.integer), "Cluster labels must be integers")
    if len(times):
        _require(np.isfinite(times).all(), "Spike times must be finite")
        _require(float(times.min()) >= edges[0] and float(times.max()) < edges[-1],
                 "Spike time escaped the half-open phase window")
    indices = np.searchsorted(edges, times, side="right") - 1
    _require(not len(indices) or (int(indices.min()) >= 0 and int(indices.max()) < len(edges) - 1),
             "Spike time did not map to a half-open bin")
    order = np.argsort(ids_array, kind="stable")
    sorted_ids = ids_array[order]
    labels = np.searchsorted(sorted_ids, clusters.astype(np.int64))
    inside = labels < len(sorted_ids)
    inside[inside] = sorted_ids[labels[inside]] == clusters[inside].astype(np.int64)
    slots = order[labels[inside]]
    bins = indices[inside]
    columns = len(edges) - 1
    flat = slots * columns + bins
    return np.bincount(flat, minlength=len(ids_array) * columns).reshape(len(ids_array), columns).T.astype(np.int64)


def _region_counts(unit_counts, units_per_region: int = 20) -> np.ndarray:
    counts = np.asarray(unit_counts, dtype=np.int64)
    _require(counts.ndim == 2 and counts.shape[1] == 2 * units_per_region,
             "Fixed panel must contain exactly two equal regional blocks")
    _require((counts >= 0).all(), "Unit counts must be nonnegative")
    return np.column_stack([counts[:, :units_per_region].sum(axis=1),
                            counts[:, units_per_region:].sum(axis=1)])


def _check_conservation(fine: np.ndarray, coarse: np.ndarray, bin_ms: int) -> int:
    step = 1000 // int(bin_ms)
    _require(1000 % int(bin_ms) == 0 and fine.shape[0] == coarse.shape[0] * step,
             "Fine bins do not tile the coarse second grid")
    summed = fine.reshape(coarse.shape[0], step, fine.shape[1]).sum(axis=1)
    _require(np.array_equal(summed, coarse), "Half-open fine bins do not conserve the one-second counts")
    return 0


def _event_stream(trials: dict, key: str, label: str) -> np.ndarray:
    """Finite timestamps of one released event stream, independent of completion."""
    values = np.asarray(trials[key], dtype=np.float64)
    values = values[np.isfinite(values)]
    _sorted_events(values, label)
    return values


def _sorted_events(values: np.ndarray, label: str) -> None:
    if len(values):
        _require(np.isfinite(values).all() and bool(np.all(values[:-1] <= values[1:])),
                 f"{label} events are not finite and ordered")


def _behavior_features(trials: dict, wheel_t, wheel_x, edges, cap: float = FEATURE_CAP_S) -> np.ndarray:
    """Strictly as-of behavior features at each origin edge.

    Wheel displacement compares the latest sample strictly before t with the
    latest sample strictly before t-1.  Each start, stimulation and feedback
    stream is consumed independently: an arrived start or stimulation is used
    even when its later feedback or trial end is missing.  Complete-trial gates
    belong to intake coverage only.  Recencies use only events strictly before
    t, so future samples/events cannot change a value, and choice is not an
    input.
    """
    starts = _event_stream(trials, "intervals_0", "Trial start")
    stims = _event_stream(trials, "stimOn_times", "Stimulation")
    feedbacks = _event_stream(trials, "feedback_times", "Feedback")
    wheel_t = np.asarray(wheel_t, dtype=np.float64)
    wheel_x = np.asarray(wheel_x, dtype=np.float64)
    _require(wheel_t.ndim == 1 and wheel_t.shape == wheel_x.shape and m0._monotonic(wheel_t)
             and np.isfinite(wheel_x).all(), "Wheel sidecar is not finite and aligned")
    edges = np.asarray(edges, dtype=np.float64)
    _require(edges.ndim == 1 and np.isfinite(edges).all(), "Origin edges must be finite")
    result = np.empty((len(edges), len(FEATURE_NAMES)), dtype=np.float64)
    for row, origin in enumerate(edges):
        before, previous = (np.searchsorted(wheel_t, origin, side="left") - 1,
                           np.searchsorted(wheel_t, origin - 1.0, side="left") - 1)
        _require(before >= 0 and previous >= 0, "No strictly as-of wheel sample at an origin")
        recencies = []
        for events in (starts, stims, feedbacks):
            index = np.searchsorted(events, origin, side="left") - 1
            recencies.append(float(origin - events[index]) if index >= 0 else float(cap))
        result[row] = (wheel_x[before] - wheel_x[previous], *recencies)
    _require(np.isfinite(result).all(), "Behavior features are not finite")
    return result


def _fit_behavior_inputs(trials: dict, wheel_t, wheel_x, cutoff_s: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Restrict fit-stage behavior to prehistory and rows strictly before fit end.

    The gap/embargo after the fit phase can never contribute a fit-stage
    feature, even if an origin calculation were changed later.
    """
    cutoff = float(cutoff_s)
    fit_trials = {}
    for key in ("intervals_0", "stimOn_times", "feedback_times"):
        values = np.asarray(trials[key], dtype=np.float64)
        fit_trials[key] = values[np.isfinite(values) & (values < cutoff)]
    wheel_t = np.asarray(wheel_t, dtype=np.float64)
    wheel_x = np.asarray(wheel_x, dtype=np.float64)
    _require(wheel_t.ndim == 1 and wheel_t.shape == wheel_x.shape,
             "Fit-stage wheel sidecar is not aligned")
    keep = np.isfinite(wheel_t) & (wheel_t < cutoff)
    return fit_trials, wheel_t[keep], wheel_x[keep]


def _standardize_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    _require(values.ndim == 2 and len(values) >= 2, "A chart needs at least two fit rows")
    _require(np.isfinite(values).all(), "Chart inputs are not finite")
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return center, scale


def _poles(z: np.ndarray, rho_bound: float) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    _require(z.ndim == 2 and len(z) >= 2 and len(z[0]) > 0, "A chart needs at least two rows")
    x, y = z[:-1], z[1:]
    denominator = np.einsum("td,td->d", x, x)
    _require(bool(np.all(denominator > 0.0)), "A chart dimension has zero fit variance")
    rho = np.clip(np.einsum("td,td->d", x, y) / denominator, 0.0, rho_bound)
    _require(np.isfinite(rho).all(), "Fit AR poles are not finite")
    return rho


@dataclass(frozen=True)
class ChartFit:
    dim: int
    bin_ms: int
    kind: str
    region_center: np.ndarray
    region_scale: np.ndarray
    poles: np.ndarray
    components_per_region: int = 0
    unit_centers: tuple = ()
    loadings: tuple = ()
    component_center: np.ndarray | None = None
    component_scale: np.ndarray | None = None
    decoder_w: np.ndarray | None = None
    decoder_b: np.ndarray | None = None
    explained: tuple = ()


def _chart_fit(fit_counts, bin_ms: int, dim: int, ridge_relative: float, rho_bound: float) -> ChartFit:
    """Fit the chart and decoder on the fit phase only."""
    counts = np.asarray(fit_counts, dtype=np.int64)
    _require(counts.ndim == 2 and counts.shape[1] == 40 and len(counts) >= 2,
             "Chart fit needs a two-region 20+20 panel over at least two bins")
    _require((counts >= 0).all(), "Chart fit counts must be nonnegative")
    dt = int(bin_ms) / 1000.0
    region_rates = counts.reshape(len(counts), 2, 20).mean(axis=2) / dt
    if dim == 2:
        center = region_rates.mean(axis=0)
        scale = region_rates.std(axis=0)
        _require(bool(np.all(scale > 0.0)), "A regional rate is constant over fit")
        z = (region_rates - center) / scale
        return ChartFit(dim=dim, bin_ms=int(bin_ms), kind="regional_mean",
                        region_center=center, region_scale=scale,
                        poles=_poles(z, rho_bound))
    _require(dim % 2 == 0 and 2 <= dim // 2 <= 20, "High-dimensional charts need paired regional components")
    components = dim // 2
    z_blocks, centers, loadings, ccenters, cscales, weights, intercepts, explained = [], [], [], [], [], [], [], []
    for region in range(2):
        unit_rates = counts[:, region * 20:(region + 1) * 20] / dt
        center = unit_rates.mean(axis=0)
        centered = unit_rates - center
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        _require(len(singular) >= components and singular[0] > 0.0 and singular[components - 1] > 0.0,
                 "Fit-only regional SVD lacks positive components")
        loading = vt[:components].copy()
        for row in range(components):
            pivot = int(np.argmax(np.abs(loading[row])))
            if loading[row, pivot] < 0.0:
                loading[row] *= -1.0
        component = centered @ loading.T
        ccenter = component.mean(axis=0)
        cscale = component.std(axis=0)
        _require(bool(np.all(cscale > 0.0)), "A fit-only regional component is constant")
        z_block = (component - ccenter) / cscale
        target = region_rates[:, region] - region_rates[:, region].mean()
        penalty = float(ridge_relative) * len(z_block)
        weight = np.linalg.solve(z_block.T @ z_block + penalty * np.eye(components),
                                 z_block.T @ target)
        z_blocks.append(z_block)
        centers.append(center)
        loadings.append(loading)
        ccenters.append(ccenter)
        cscales.append(cscale)
        weights.append(weight)
        intercepts.append(float(region_rates[:, region].mean()))
        explained.append(float(np.square(singular[:components]).sum() / np.square(singular).sum()))
    z = np.concatenate(z_blocks, axis=1)
    decoder = np.zeros((dim, 2), dtype=np.float64)
    for region, weight in enumerate(weights):
        decoder[region * components:(region + 1) * components, region] = weight
    return ChartFit(dim=dim, bin_ms=int(bin_ms), kind="regional_pca",
                    region_center=np.empty(0), region_scale=np.empty(0),
                    poles=_poles(z, rho_bound), components_per_region=components,
                    unit_centers=tuple(centers), loadings=tuple(loadings),
                    component_center=np.concatenate(ccenters),
                    component_scale=np.concatenate(cscales),
                    decoder_w=decoder, decoder_b=np.asarray(intercepts),
                    explained=tuple(explained))


def _chart_project(fit: ChartFit, unit_counts, bin_ms: int) -> np.ndarray:
    counts = np.asarray(unit_counts, dtype=np.int64)
    _require(int(bin_ms) == fit.bin_ms, "Chart bin width differs from the projection")
    _require(counts.ndim == 2 and counts.shape[1] == 40, "Projection needs the fixed 20+20 panel")
    dt = int(bin_ms) / 1000.0
    if fit.kind == "regional_mean":
        rates = counts.reshape(len(counts), 2, 20).mean(axis=2) / dt
        z = (rates - fit.region_center) / fit.region_scale
    else:
        blocks = []
        for region in range(2):
            unit_rates = counts[:, region * 20:(region + 1) * 20] / dt
            component = (unit_rates - fit.unit_centers[region]) @ fit.loadings[region].T
            blocks.append((component - fit.component_center[region * fit.components_per_region:
                                                               (region + 1) * fit.components_per_region])
                          / fit.component_scale[region * fit.components_per_region:
                                                (region + 1) * fit.components_per_region])
        z = np.concatenate(blocks, axis=1)
    _require(z.shape[1] == fit.dim and np.isfinite(z).all(), "Projected chart is not finite or dimensioned")
    return z


def _decode(fit: ChartFit, z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if fit.kind == "regional_mean":
        rates = fit.region_center + z * fit.region_scale
    else:
        rates = fit.decoder_b + z @ fit.decoder_w
    _require(rates.shape[-1] == 2 and np.isfinite(rates).all(), "Decoded regional rates are not finite")
    return rates


def _causal_edges(z: np.ndarray, bin_ms: int, half_life_s: float, initial=None) -> np.ndarray:
    """Physical-time causal mean after each integer-second prefix."""
    z = np.asarray(z, dtype=np.float64)
    step = 1000 // int(bin_ms)
    _require(1000 % int(bin_ms) == 0 and z.ndim == 2 and z.shape[0] % step == 0 and z.shape[0] > 0,
             "Causal chart must tile whole integer seconds")
    _require(np.isfinite(z).all(), "Causal chart contains nonfinite rows")
    eta = 1.0 - 2.0 ** (-(int(bin_ms) / 1000.0) / float(half_life_s))
    b = np.zeros(z.shape[1], dtype=np.float64) if initial is None else np.array(initial, dtype=np.float64, copy=True)
    _require(b.shape == (z.shape[1],) and np.isfinite(b).all(), "Initial causal mean has the wrong shape")
    seconds = z.shape[0] // step
    out = np.empty((seconds + 1, z.shape[1]), dtype=np.float64)
    out[0] = b
    for row in range(z.shape[0]):
        b = b + eta * (z[row] - b)
        if (row + 1) % step == 0:
            out[(row + 1) // step] = b
    return out


def _fit_states(z: np.ndarray, bin_ms: int, max_horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step = 1000 // int(bin_ms)
    seconds = len(z) // step
    _require(seconds > max_horizon, "Fit phase cannot support the longest horizon")
    means = _causal_edges(z, bin_ms, 60.0)
    origins = np.arange(1, seconds - max_horizon + 1, dtype=np.int64)
    return origins, z[origins * step - 1], means[origins]


def _eval_states(cal_z: np.ndarray, eval_z: np.ndarray, bin_ms: int,
                 max_horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step = 1000 // int(bin_ms)
    seconds = len(eval_z) // step
    _require(len(cal_z) > 0 and seconds > max_horizon, "Evaluation cannot support the longest horizon")
    cal_means = _causal_edges(cal_z, bin_ms, 60.0)
    eval_means = _causal_edges(eval_z, bin_ms, 60.0, initial=cal_means[-1])
    origins = np.arange(0, seconds - max_horizon + 1, dtype=np.int64)
    states = np.empty((len(origins), eval_z.shape[1]), dtype=np.float64)
    states[0] = cal_z[-1]
    states[1:] = eval_z[origins[1:] * step - 1]
    return origins, states, eval_means[origins]


def _predict_horizons(fit: ChartFit, states: np.ndarray, means: np.ndarray,
                      horizons, bin_ms: int) -> dict[int, np.ndarray]:
    step = 1000 // int(bin_ms)
    horizons = sorted(int(h) for h in horizons)
    _require(len(states) == len(means) and len(states) > 0, "Origin states and causal means are misaligned")
    total = max(horizons) * step
    powers = np.arange(1, total + 1, dtype=np.float64)[:, None]
    trajectory = (means[:, None, :] + (states - means)[:, None, :]
                  * (fit.poles[None, :] ** powers)[None, :, :])
    rates = _decode(fit, trajectory.reshape(-1, fit.dim)).reshape(len(states), total, 2)
    result = {}
    for horizon in horizons:
        start, end = (horizon - 1) * step, horizon * step
        result[horizon] = rates[:, start:end, :].mean(axis=1)
    _require(all(np.isfinite(value).all() for value in result.values()), "Forecasts are not finite")
    return result


def _observed_targets(counts_1s, origins, horizons, units_per_region: int = 20) -> dict[int, np.ndarray]:
    counts = np.asarray(counts_1s, dtype=np.float64)
    origins = np.asarray(origins, dtype=np.int64)
    _require(counts.ndim == 2 and counts.shape[1] == 2 and (counts >= 0).all(),
             "Physical targets need two regional one-second count columns")
    result = {}
    for horizon in sorted(int(h) for h in horizons):
        index = origins + horizon - 1
        _require(int(index.min()) >= 0 and int(index.max()) < len(counts),
                 "Origin/horizon pair escaped the fixed one-second target grid")
        result[horizon] = counts[index] / float(units_per_region)
    return result


def _ridge_correction(features: np.ndarray, residual: np.ndarray,
                      ridge_relative: float) -> dict:
    features = np.asarray(features, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    _require(features.ndim == 2 and residual.ndim == 2 and len(features) == len(residual) >= 2,
             "A ridge correction needs aligned fit rows")
    _require(features.shape[1] == len(FEATURE_NAMES), "Behavior features differ from the frozen feature set")
    _require(np.isfinite(features).all() and np.isfinite(residual).all(), "Ridge inputs are not finite")
    center, scale = _standardize_columns(features)
    z = (features - center) / scale
    mean = residual.mean(axis=0)
    penalty = float(ridge_relative) * len(z)
    weight = np.linalg.solve(z.T @ z + penalty * np.eye(features.shape[1]),
                             z.T @ (residual - mean))
    return {"center": center, "scale": scale, "w": weight, "b": mean}


def _apply_correction(correction: dict, features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    _require(features.ndim == 2 and features.shape[1] == len(FEATURE_NAMES),
             "Correction features differ from the frozen feature set")
    return correction["b"] + ((features - correction["center"]) / correction["scale"]) @ correction["w"]


def _shifted_features(features: np.ndarray, shift: int) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    _require(features.ndim == 2 and 0 < int(shift) < len(features),
             "Placebo shift must be a nonzero within-fit origin shift")
    return np.roll(features, int(shift), axis=0).copy()


def _score(predictions: np.ndarray, targets: np.ndarray) -> dict:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    _require(predictions.shape == targets.shape and predictions.ndim == 2 and len(predictions) > 0,
             "Paired forecasts and targets must share a nonempty shape")
    _require(np.isfinite(predictions).all() and np.isfinite(targets).all(), "Scores require finite values")
    error = predictions - targets
    return {"matched_mse_hz2": float(np.mean(np.square(error))),
            "rmse_hz_by_region": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
            "bias_hz_by_region": error.mean(axis=0).tolist(),
            "n_origins": int(len(error))}


def _behavior_only(targets_fit: dict, targets_eval: dict, features_fit: np.ndarray,
                   features_eval: np.ndarray, ridge_relative: float) -> dict:
    horizons, means = {}, {}
    for horizon in sorted(targets_fit):
        base = targets_fit[horizon].mean(axis=0)
        correction = _ridge_correction(features_fit, targets_fit[horizon] - base, ridge_relative)
        horizons[str(horizon)] = _score(base + _apply_correction(correction, features_eval),
                                       targets_eval[horizon])
        means[str(horizon)] = base.tolist()
    return {"description": "fit-only target mean plus a behavior ridge; no neural state",
            "fit_target_mean_hz_by_region": means, "horizons": horizons}


def _fit_parity(fit_rates: np.ndarray, reference: dict) -> dict:
    mean = fit_rates.mean(axis=0)
    scale = fit_rates.std(axis=0)
    x, y = fit_rates[:-1] - mean, fit_rates[1:] - mean
    denominator = np.einsum("td,td->d", x, x)
    _require(bool(np.all(denominator > 0.0)), "Fit rates have no adjacent variance for the archived parity check")
    rho = np.clip(np.einsum("td,td->d", x, y) / denominator, 0.0, 0.995)
    delta_mean = float(np.abs(mean - np.asarray(reference["mean_hz_per_unit"])).max())
    delta_rho = float(np.abs(rho - np.asarray(reference["rho"])).max())
    delta_scale = None if reference["scale_hz_per_unit"] is None else float(
        np.abs(scale - np.asarray(reference["scale_hz_per_unit"])).max())
    _require(delta_mean <= 1e-9 and delta_rho <= 1e-9
             and (delta_scale is None or delta_scale <= 1e-9),
             "Recomputed fit-phase moments differ from the archived original fit")
    return {"mean_abs_delta_hz_per_unit": delta_mean,
            "scale_abs_delta_hz_per_unit": delta_scale,
            "rho_abs_delta": delta_rho, "source": reference["source"]}


def _origin_digest(eval_origins: np.ndarray, horizons) -> str:
    index = np.asarray([[int(horizon), int(origin)] for horizon in horizons for origin in eval_origins],
                       dtype="<i8")
    return hashlib.sha256(index.tobytes()).hexdigest()


def _arm_label(dim: int, bin_ms: int, context: str) -> str:
    return f"d{dim}-bin{bin_ms}ms-{context}"


def _contrast(name: str, horizon: int, reference: dict, comparison: dict) -> dict:
    delta = comparison["matched_mse_hz2"] - reference["matched_mse_hz2"]
    ratio = (None if reference["matched_mse_hz2"] <= 0.0
             else float(comparison["matched_mse_hz2"] / reference["matched_mse_hz2"]))
    return {"name": name, "horizon_s": horizon,
            "reference": {"label": reference["label"], "matched_mse_hz2": reference["matched_mse_hz2"]},
            "comparison": {"label": comparison["label"], "matched_mse_hz2": comparison["matched_mse_hz2"]},
            "comparison_minus_reference_mse_hz2": float(delta),
            "mse_ratio": ratio,
            "negative_delta_favours_comparison": True}


def _evaluate_animal(spec: dict, admitted: dict, protocol: dict) -> dict:
    core = protocol["m3"]["core"]
    horizons = sorted(int(h) for h in core["horizons_s"])
    half_life = float(core["mean_half_life_s"])
    rho_bound = float(core["rho_bound"])
    ridge = float(core["ridge_relative"])
    _require(horizons == list(HORIZONS) and half_life == 60.0 and rho_bound == 0.995 and ridge == 0.01,
             "Frozen M3 core constants differ from the implementation")
    windows, phases = spec["windows"], admitted["phases"]
    ids = [cluster for region in spec["panel"] for cluster in region]
    _require(len(ids) == 40 and len(set(ids)) == 40, "The fixed panel must be 40 disjoint units")

    edges_1s = [_phase_edges(span[0], span[1], 1000) for span in windows]
    units_1s = [_unit_counts(phase["times"], phase["clusters"], ids, edges)
                for phase, edges in zip(phases, edges_1s, strict=True)]
    region_1s = [_region_counts(units) for units in units_1s]
    witness = {}
    for name, counts in zip(PHASES, region_1s, strict=True):
        expected = np.asarray(spec["witness"][name]["counts"], dtype=np.int64)
        _require(counts.shape == expected.shape and np.array_equal(counts, expected),
                 f"{name} one-second panel counts differ from the archived original count witness")
        witness[name] = {"source": spec["witness"][name]["source"], "max_abs_diff": 0}
    parity = _fit_parity(region_1s[0] / 20.0, spec["fit_reference"])

    fit_origin_edges = edges_1s[0][1:151]
    eval_origin_edges = edges_1s[2][:151]
    wheel_t = np.asarray(admitted["behavior"]["wheel_t"], dtype=np.float64)
    _require(float(wheel_t[0]) < float(min(fit_origin_edges[0], eval_origin_edges[0])) - 1.0,
             "Wheel samples do not start early enough for the strict one-second displacement")
    _require(int(windows[0][0]) < int(fit_origin_edges[0])
             and int(fit_origin_edges[-1]) < int(windows[0][1]),
             "Fit-stage behavior origins must stay inside the permitted fit phase")
    fit_trials, fit_wheel_t, fit_wheel_x = _fit_behavior_inputs(
        admitted["behavior"]["trials"], wheel_t, admitted["behavior"]["wheel_x"], windows[0][1])
    _require(len(fit_wheel_t) > 0 and float(fit_wheel_t[0]) < float(fit_origin_edges[0]) - 1.0,
             "Fit-stage wheel prehistory is insufficient for the first origin")
    features_fit = _behavior_features(fit_trials, fit_wheel_t, fit_wheel_x, fit_origin_edges)
    features_eval = _behavior_features(admitted["behavior"]["trials"], admitted["behavior"]["wheel_t"],
                                       admitted["behavior"]["wheel_x"], eval_origin_edges)
    fit_origins = np.arange(1, 151, dtype=np.int64)
    eval_origins = np.arange(0, 151, dtype=np.int64)
    targets_fit = _observed_targets(region_1s[0], fit_origins, horizons)
    targets_eval = _observed_targets(region_1s[2], eval_origins, horizons)
    behavior_only = _behavior_only(targets_fit, targets_eval, features_fit, features_eval, ridge)

    resolutions = sorted({int(core["bin_ms"][0]), int(core["bin_ms"][1]),
                          int(core["sensitivity_bin_ms"])})
    unit_cache, conservation = {}, {}
    for bin_ms in resolutions:
        edges = [_phase_edges(span[0], span[1], bin_ms) for span in windows]
        units = [_unit_counts(phase["times"], phase["clusters"], ids, edge)
                 for phase, edge in zip(phases, edges, strict=True)]
        for index in range(3):
            _check_conservation(units[index], units_1s[index], bin_ms)
            _check_conservation(_region_counts(units[index]), region_1s[index], bin_ms)
        unit_cache[bin_ms] = units
        conservation[str(bin_ms)] = {"fine_bins_per_second": 1000 // bin_ms,
                                      "unit_max_abs_diff": 0, "region_max_abs_diff": 0}

    arms, placebos, lookup = [], [], {}
    core_arms = [(int(dim), int(bin_ms), context, "core")
                 for dim in core["dimensions"] for bin_ms in core["bin_ms"] for context in core["contexts"]]
    sensitive = [(int(dim), int(core["sensitivity_bin_ms"]), context, "sensitivity_resolution")
                 for dim in core["dimensions"] for context in core["contexts"]]
    sensitive += [(int(dim), 100, context, "sensitivity_representation")
                  for dim in core["sensitivity_dimensions_at_100ms"] for context in core["contexts"]]
    for dim, bin_ms, context, kind in core_arms + sensitive:
        fit = _chart_fit(unit_cache[bin_ms][0], bin_ms, dim, ridge, rho_bound)
        z_fit = _chart_project(fit, unit_cache[bin_ms][0], bin_ms)
        z_cal = _chart_project(fit, unit_cache[bin_ms][1], bin_ms)
        z_eval = _chart_project(fit, unit_cache[bin_ms][2], bin_ms)
        fit_origins_used, fit_states, fit_means = _fit_states(z_fit, bin_ms, max(horizons))
        eval_origins_used, eval_states, eval_means = _eval_states(z_cal, z_eval, bin_ms, max(horizons))
        _require(np.array_equal(fit_origins_used, fit_origins)
                 and np.array_equal(eval_origins_used, eval_origins),
                 "Arm origins differ from the fixed paired origin grid")
        predicted_fit = _predict_horizons(fit, fit_states, fit_means, horizons, bin_ms)
        predicted_eval = _predict_horizons(fit, eval_states, eval_means, horizons, bin_ms)
        label = _arm_label(dim, bin_ms, context)
        metrics, correction_log, placebo_log = {}, None, None
        if context == "C0":
            metrics = {str(h): _score(predicted_eval[h], targets_eval[h]) for h in horizons}
        else:
            predicted_c2, update = {}, {}
            for horizon in horizons:
                residual = targets_fit[horizon] - predicted_fit[horizon]
                correction = _ridge_correction(features_fit, residual, ridge)
                predicted_c2[horizon] = predicted_eval[horizon] + _apply_correction(correction, features_eval)
                update[str(horizon)] = {
                    "w_frobenius_norm": float(np.linalg.norm(correction["w"], ord="fro")),
                    "fit_mse_before_hz2": float(np.mean(np.square(residual))),
                    "fit_mse_after_hz2": float(np.mean(np.square(
                        residual - _apply_correction(correction, features_fit))))}
            metrics = {str(h): _score(predicted_c2[h], targets_eval[h]) for h in horizons}
            correction_log = {"features": list(FEATURE_NAMES), "ridge_relative": ridge,
                              "by_horizon": update}
            shifted = _shifted_features(features_fit, PLACEBO_SHIFT_ORIGINS)
            predicted_placebo = {}
            for horizon in horizons:
                residual = targets_fit[horizon] - predicted_fit[horizon]
                correction = _ridge_correction(shifted, residual, ridge)
                predicted_placebo[horizon] = predicted_eval[horizon] + _apply_correction(correction, features_eval)
            placebo_log = {"shift_origins": PLACEBO_SHIFT_ORIGINS,
                           "horizons": {str(h): _score(predicted_placebo[h], targets_eval[h])
                                        for h in horizons}}
        for horizon in horizons:
            _require(np.isfinite(metrics[str(horizon)]["matched_mse_hz2"])
                     and metrics[str(horizon)]["matched_mse_hz2"] >= 0.0,
                     "A matched arm has a nonfinite physical error")
        record = {"label": label, "kind": kind, "dim": dim, "bin_ms": bin_ms, "context": context,
                  "horizons": metrics,
                  "fit": {"kind": fit.kind, "components_per_region": fit.components_per_region,
                          "poles": fit.poles.tolist(), "spectral_radius": float(fit.poles.max()),
                          "stable": bool(fit.poles.max() <= rho_bound),
                          "explained_variance_fraction": list(fit.explained)},
                  "correction": correction_log}
        arms.append(record)
        lookup[(dim, bin_ms, context)] = {**metrics, "label": label}
        if placebo_log is not None:
            placebos.append({"label": label, "kind": kind, "dim": dim, "bin_ms": bin_ms,
                             "context": context, "horizons": placebo_log["horizons"],
                             "shift_origins": placebo_log["shift_origins"]})

    contrasts = []
    for dim in (2, 8):
        for context in ("C0", "C2"):
            coarse = lookup[(dim, 1000, context)]
            fine = lookup[(dim, 100, context)]
            contrasts.append(_contrast("resolution_5s", 5,
                                       {"label": coarse["label"], **coarse["5"]},
                                       {"label": fine["label"], **fine["5"]}))
    for bin_ms in (1000, 100):
        for context in ("C0", "C2"):
            low = lookup[(2, bin_ms, context)]
            high = lookup[(8, bin_ms, context)]
            contrasts.append(_contrast("representation_5s", 5,
                                       {"label": low["label"], **low["5"]},
                                       {"label": high["label"], **high["5"]}))
    for bin_ms in (1000, 100):
        for dim in (2, 8):
            neural = lookup[(dim, bin_ms, "C0")]
            context = lookup[(dim, bin_ms, "C2")]
            contrasts.append(_contrast("context_30s", 30,
                                       {"label": neural["label"], **neural["30"]},
                                       {"label": context["label"], **context["30"]}))
    for dim in (2, 8):
        for context in ("C0", "C2"):
            coarse = lookup[(dim, 1000, context)]
            quarter = lookup[(dim, 250, context)]
            contrasts.append(_contrast("sensitivity_resolution_250ms_5s", 5,
                                       {"label": coarse["label"], **coarse["5"]},
                                       {"label": quarter["label"], **quarter["5"]}))
    for dim, reference in ((4, 2), (16, 8)):
        for context in ("C0", "C2"):
            low = lookup[(reference, 100, context)]
            high = lookup[(dim, 100, context)]
            contrasts.append(_contrast("sensitivity_representation_100ms_5s", 5,
                                       {"label": low["label"], **low["5"]},
                                       {"label": high["label"], **high["5"]}))

    unstable = [row["label"] for row in arms if not row["fit"]["stable"]]
    _require(not unstable, f"Unstable native-step poles: {unstable}")
    return {"engineering_pass": True,
            "method": {
                "panel": "fixed 20+20 region panels in archived column order; unit binning maps an internal sort back to the original slots",
                "chart": "d=2 regional means; d>2 fit-only per-region unit-rate SVD with a fit-only regional ridge decoder",
                "dynamics": "diagonal native-step AR with poles clipped to the frozen bound; causal mean half-life 60 s",
                "targets": "integer-second origins; the same one-second physical target [origin+h-1, origin+h) across arms",
                "aggregation": "native fine trajectories are decoded and averaged over the one-second target; observed fine counts conserve the one-second counts exactly",
                "c2": "fit-only endpoint-error ridge on strictly as-of wheel displacement and recorded trial-event recencies",
                "controls": "fit-only behavior-only target-mean ridge and an identical C2 correction trained on within-fit shifted behavior features",
            },
            "count_witness": witness, "fit_model_parity": parity,
            "bin_conservation": conservation,
            "origin_rule": {"fit_origins": [int(fit_origins[0]), int(fit_origins[-1])],
                            "evaluation_origins": [int(eval_origins[0]), int(eval_origins[-1])],
                            "evaluation_origin_count": int(len(eval_origins)),
                            "fit_origin_count": int(len(fit_origins)),
                            "origin_target_sha256": _origin_digest(eval_origins, horizons)},
            "behavior_features": {"names": list(FEATURE_NAMES), "cap_s": FEATURE_CAP_S,
                                  "strictly_before_origin": True, "choice_used": False,
                                  "fit_cutoff_s": int(windows[0][1]),
                                  "fit_behavior_bound": "prehistory and fit rows strictly before the fit end; no gap/embargo rows",
                                  "event_streams_independent": True,
                                  "fit_values_finite": True, "evaluation_values_finite": True},
            "arms": arms, "placebos": placebos, "behavior_only": behavior_only,
            "contrasts": contrasts}


def _transport_summary(animals: list[dict]) -> dict:
    ranges, gets, received = [], 0, 0
    for animal in animals:
        transport = animal.get("transport")
        if not transport:
            continue
        gets += int(transport.get("http_gets", 0))
        received += int(transport.get("bytes", 0))
        for row in transport.get("ranges", []):
            ranges.append({"subject": animal["subject"], "purpose": row["purpose"],
                           "row_group": row["row_group"],
                           "byte_range_half_open": row["byte_range_half_open"],
                           "sha256": row["sha256"],
                           "matches_prior_receipt": bool(row.get("matches_prior_receipt"))})
    return {"http_gets": gets, "bytes_received": received, "ranges": ranges}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m0-cache", type=Path,
                        default=Path.home() / "Library/Caches/magi-hg/ibl-m0-v1")
    parser.add_argument("--v3-cache", type=Path,
                        default=Path.home() / "Library/Caches/magi-hg/ibl-m2-loao-v3")
    args = parser.parse_args()
    protocol = contract.load_protocol()
    output = contract.ROOT / protocol["artifacts"]["m3"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the frozen M3 artifact: {output.name}")

    import pyarrow  # noqa: F401  # Data intake requires the pinned Parquet runtime.
    from pyarrow import ArrowInvalid

    started = datetime.now(timezone.utc).isoformat()
    materials = intake._load_materials(args.m0_cache, args.v3_cache)
    specs = intake.build_specs(materials)
    budget = protocol["m3"]["transport"]
    bucket = materials["m0_protocol"]["sources"]["bucket"]
    range_client = src.PublicSources(materials["m0_cache"], bucket,
                                     {"max_http_gets": int(budget["max_remote_gets"]),
                                      "max_total_bytes": int(budget["max_remote_bytes"]),
                                      "http_timeout_s": int(budget["socket_timeout_s"])})
    offline = {"m0": src.PublicSources(materials["m0_cache"], bucket,
                                       {"max_http_gets": 0, "max_total_bytes": 0,
                                        "http_timeout_s": int(budget["socket_timeout_s"])}),
               "v3": src.PublicSources(materials["v3_cache"], bucket,
                                       {"max_http_gets": 0, "max_total_bytes": 0,
                                        "http_timeout_s": int(budget["socket_timeout_s"])})}
    animals = []
    for spec in specs:
        begin_gets, begin_bytes = range_client.request_count, range_client.bytes_received
        begin_ledger = len(range_client.ledger)
        admitted = intake.admit(spec, materials, range_client, offline)
        if not admitted["ok"]:
            partial = range_client.ledger[begin_ledger:]
            animals.append({"subject": spec["subject"], "identity": spec["identity"],
                            "windows_s_half_open": spec["windows"],
                            "panel_cluster_ids_by_region": spec["panel"],
                            "transport": {"http_gets": range_client.request_count - begin_gets,
                                          "bytes": range_client.bytes_received - begin_bytes,
                                          "ranges": partial},
                            "engineering_pass": False, "issue": admitted["issue"]})
            continue
        animal = intake.summarize(spec, admitted)
        try:
            animal.update(_evaluate_animal(spec, admitted, protocol))
            animal["engineering_pass"] = True
        except (IntakeError, ArrowInvalid, np.linalg.LinAlgError) as exc:
            animal["engineering_pass"] = False
            animal["issue"] = str(exc)
        animals.append(animal)

    gets, received = range_client.request_count, range_client.bytes_received
    _require(gets <= int(budget["max_remote_gets"]),
             "M3 remote GET budget was exceeded")
    _require(received <= int(budget["max_remote_bytes"]),
             "M3 remote byte budget was exceeded")
    _require(all(client.request_count == 0 for client in offline.values()),
             "An offline sidecar client attempted a network request")
    transport = _transport_summary(animals)
    _require(transport["http_gets"] == gets and transport["bytes_received"] == received,
             "Per-animal transport ledger does not reconcile with the client budget")
    _require(all(row["matches_prior_receipt"] for animal in animals if animal.get("engineering_pass")
                 for row in animal.get("transport", {}).get("ranges", [])),
             "An evaluated animal has a fetched range without an archived prior receipt")

    evaluated = [animal["subject"] for animal in animals if animal.get("engineering_pass")]
    failed = [{"subject": animal["subject"], "issue": animal.get("issue", "engineering checks failed")}
              for animal in animals if not animal.get("engineering_pass")]
    complete = len(evaluated) == len(specs)
    payload = {
        "schema": "magi_hg.m3_ibl.launch.results.v1",
        "evidence_class": protocol["m3"]["evidence_class"],
        "isolation": protocol["isolation"],
        "started_at_utc": started,
        "versions": {key: version(key) for key in ("numpy", "pyarrow")},
        "input_pins": materials["input_pins"],
        "derived_pins": {
            "m0_range_protocol": {"path": "results/magi_hg/m0_ibl_range_v1_protocol.json",
                                  "sha256": materials["range_results"]["protocol_sha256"]},
            "m1_replication_results": {"path": materials["replication_protocol"]["output"],
                                       "sha256": materials["replication_results_sha256"]},
        },
        "code_pins": materials["code_pins"],
        "runner_sha256": {str(path.relative_to(contract.ROOT)): intake._sha_file(path) for path in
                          (Path(__file__).resolve(), Path(intake.__file__).resolve(),
                           Path(contract.__file__).resolve())},
        "window_contract": protocol["m3"]["windows_s_half_open"],
        "animals": animals,
        "engineering": {
            "complete": complete,
            "animals_expected": len(specs),
            "animals_evaluated": evaluated,
            "animals_failed": failed,
            "verdict": "development_complete" if complete else "incomplete",
            "checks": {"launch_pins_verified": True, "code_pins_verified": True,
                       "transport_budget_respected": True,
                       "offline_sidecars_reopened": True,
                       "all_evaluated_count_witnesses_exact": bool(evaluated) and all(
                           animal.get("count_witness") for animal in animals if animal.get("engineering_pass")),
                       "all_evaluated_bin_conservation_exact": bool(evaluated) and all(
                           animal.get("bin_conservation") for animal in animals if animal.get("engineering_pass"))},
        },
        "science": {
            "status": "descriptive_development_only",
            "promotion": "none",
            "scope": "Six already scored IBL animals/windows; paired descriptive contrasts only. No new animal, hidden evaluation, independence or transport claim.",
            "contrast_rule": "MSE deltas are comparison minus reference; negative deltas favour the comparison arm. 5 s contrasts are resolution/representation; 30 s contrasts are C0 versus C2 context.",
        },
        "transport": {"budget": budget, "offline_clients": {
            name: {"http_gets": client.request_count, "ledger_entries": len(client.ledger)}
            for name, client in offline.items()}, **transport},
    }
    path = contract.write_artifact(protocol, "m3", payload)
    print(f"[M3 IBL] {payload['engineering']['verdict']}; {path.relative_to(contract.ROOT)}")
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

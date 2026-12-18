"""Neural-backbone and spatial-basis design for the frozen M3 A/B/C contrasts.

The module deliberately keeps one trained one-second regional AR/EWMA backbone
for every arm.  All finer/richer arms are fit-only residual ridges on causal
features built from the same fixed per-region spatial basis:

* the ordinary regional mean is retained exactly;
* additional coordinates are zero-sum, orthonormal unit contrasts from an SVD
  of the fit-phase 100 ms unit rates after removing each row's regional mean and
  centering the projected training columns (ordinary fit-only temporal PCA);
* at an origin, the spatial contrasts enter as their trailing one-second mean;
* the regional-mean and spatial-contrast chart dynamics enter as zero-sum
  temporal contrasts across the native bins of that trailing second.

The same basis is reused at 1000/250/100 ms.  No evaluation label, future bin,
fit-to-calibration embargo observation or event completion state is a feature.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import numpy as np

from . import m3_ibl_launch as v1
from .m0_ibl_sources import IntakeError

HORIZONS_MS = (100, 500, 1000, 5000, 15000, 30000)
BIN_MS = (1000, 250, 100)
DIMENSIONS = (2, 4, 8, 16, 40)
PHASES = ("fit", "calibration", "evaluation")
UNITS_PER_REGION = 20
RIDGE_RELATIVE = 0.01
RHO_BOUND = 0.995
MEAN_HALF_LIFE_S = 60.0
GLOBAL_HALF_LIFE_S = 5.0
AUDIT_CUTS_S = (60, 120)
__all__ = ["Prepared", "prepare", "neural_predictions", "audit_prefix"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IntakeError(message)


# --------------------------------------------------------------------------- #
# Frozen protocol / window contract
# --------------------------------------------------------------------------- #
def _settings(protocol: dict) -> dict:
    _require(isinstance(protocol, dict), "The frozen ABC protocol must be a mapping")
    information = protocol.get("information", {})
    _require(isinstance(information, dict), "Protocol information must be a mapping")
    horizons = tuple(sorted(int(h) for h in information.get("target_horizons_ms", HORIZONS_MS)))
    _require(horizons == HORIZONS_MS,
             "Target horizons differ from the frozen 100/500/1000/5000/15000/30000 ms set")

    offsets = information.get("origin_offsets_s", {})
    _require(isinstance(offsets, dict), "Origin offsets must be a mapping")
    fit_span = offsets.get("fit_inclusive", [1, 150])
    eval_span = offsets.get("eval_inclusive", [0, 150])
    for span, label in ((fit_span, "fit"), (eval_span, "evaluation")):
        _require(isinstance(span, (list, tuple)) and len(span) == 2
                 and all(isinstance(x, int) and not isinstance(x, bool) for x in span),
                 f"{label} origin offsets must be two plain integers")
        _require(span[0] <= span[1], f"{label} origin offsets are reversed")
    fit_offsets = np.arange(int(fit_span[0]), int(fit_span[1]) + 1, dtype=np.int64)
    eval_offsets = np.arange(int(eval_span[0]), int(eval_span[1]) + 1, dtype=np.int64)
    _require(len(fit_offsets) == 150 and len(eval_offsets) == 151,
             "The frozen ABC origin grids must be 1..150 and 0..150")
    _require(int(fit_offsets[0]) == 1 and int(fit_offsets[-1]) == 150
             and int(eval_offsets[0]) == 0 and int(eval_offsets[-1]) == 150,
             "The frozen ABC origin grids must be 1..150 and 0..150")

    interventions = protocol.get("interventions", {})
    _require(isinstance(interventions, dict), "Protocol interventions must be a mapping")
    bins = tuple(sorted(int(b) for b in interventions.get("bin_ms", BIN_MS)))
    dims = tuple(sorted(int(d) for d in interventions.get("dimensions", DIMENSIONS)))
    _require(bins == tuple(sorted(BIN_MS)) and dims == DIMENSIONS,
             "Protocol bin widths or chart dimensions differ from the frozen A/B set")
    return {"horizons_ms": horizons, "fit_offsets": fit_offsets,
            "eval_offsets": eval_offsets, "bin_ms": BIN_MS, "dimensions": DIMENSIONS,
            "ridge_relative": RIDGE_RELATIVE, "rho_bound": RHO_BOUND,
            "mean_half_life_s": MEAN_HALF_LIFE_S,
            "global_half_life_s": GLOBAL_HALF_LIFE_S}


def _windows(spec: dict, settings: dict) -> tuple:
    windows = spec.get("windows")
    _require(isinstance(windows, (list, tuple)) and len(windows) == 3,
             "Each animal must carry exactly three frozen phases")
    cleaned = []
    for row in windows:
        _require(isinstance(row, (list, tuple)) and len(row) == 2
                 and all(isinstance(x, int) and not isinstance(x, bool) for x in row),
                 "Phase windows must be two integer seconds")
        start, end = int(row[0]), int(row[1])
        _require(0 <= start < end and end - start == 180,
                 "Each frozen phase must be 180 forward integer seconds")
        cleaned.append((start, end))
    fit, calibration, evaluation = cleaned
    _require(fit[1] <= calibration[0], "Fit must end at or before calibration")
    _require(calibration[1] == evaluation[0],
             "Calibration and evaluation must be adjacent for released-prefix history")
    fit_width = fit[1] - fit[0]
    eval_width = evaluation[1] - evaluation[0]
    _require(int(settings["fit_offsets"].min()) >= 1
             and int(settings["fit_offsets"].max()) < fit_width,
             "Fit origins must stay inside the frozen fit phase")
    _require(int(settings["eval_offsets"].min()) >= 0
             and int(settings["eval_offsets"].max()) < eval_width,
             "Evaluation origins must stay inside the frozen evaluation phase")
    _require(int(settings["fit_offsets"].max()) + max(settings["horizons_ms"]) // 1000
             <= fit_width,
             "Fit origins do not leave a complete terminal target window")
    _require(int(settings["eval_offsets"].max()) + max(settings["horizons_ms"]) // 1000
             <= eval_width,
             "Evaluation origins do not leave a complete terminal target window")
    return tuple(cleaned)


def _panel_ids(spec: dict) -> list[int]:
    panel = spec.get("panel")
    _require(isinstance(panel, (list, tuple)) and len(panel) == 2,
             "The fixed panel must contain two regions")
    cleaned = []
    for region, ids in enumerate(panel):
        _require(isinstance(ids, (list, tuple)) and len(ids) == UNITS_PER_REGION,
                 f"Panel region {region} must carry {UNITS_PER_REGION} units")
        _require(all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in ids),
                 "Panel unit IDs must be nonnegative integers")
        cleaned.append([int(x) for x in ids])
    flat = [x for ids in cleaned for x in ids]
    _require(len(flat) == 40 and len(set(flat)) == 40,
             "The fixed panel must contain 40 disjoint units")
    return flat


# --------------------------------------------------------------------------- #
# Counts, exact conservation and archived witnesses
# --------------------------------------------------------------------------- #
def _build_counts(spec: dict, admitted: dict, settings: dict) -> tuple[dict, dict, dict, dict]:
    ids = _panel_ids(spec)
    windows = spec["windows"]
    phases = admitted.get("phases")
    _require(isinstance(phases, (list, tuple)) and len(phases) == 3,
             "Admitted data must carry exactly the three frozen phases")
    for phase, window in zip(phases, windows, strict=True):
        span = phase.get("span")
        if span is not None:
            _require([int(span[0]), int(span[1])] == [int(window[0]), int(window[1])],
                     "An admitted phase span differs from its frozen window")

    unit_counts: dict[int, tuple[np.ndarray, ...]] = {}
    region_counts: dict[int, tuple[np.ndarray, ...]] = {}
    for bin_ms in BIN_MS:
        edges = [v1._phase_edges(window[0], window[1], bin_ms) for window in windows]
        bins = []
        for phase, edge in zip(phases, edges, strict=True):
            counts = v1._unit_counts(np.asarray(phase["times"], dtype=np.float64),
                                     np.asarray(phase["clusters"]), ids, edge)
            _require(counts.shape == (len(edge) - 1, 40), "Panel binning changed the fixed 40-unit shape")
            bins.append(counts)
        unit_counts[bin_ms] = tuple(bins)
        region_counts[bin_ms] = tuple(v1._region_counts(counts) for counts in bins)

    conservation: dict[str, object] = {"fine_bins_per_second": {}, "phases": {},
                                        "bin_ms": {}}
    for bin_ms in BIN_MS:
        step = 1000 // bin_ms
        conservation["fine_bins_per_second"][str(bin_ms)] = step
        unit_peak = 0
        region_peak = 0
        for index, name in enumerate(PHASES):
            fine_units = unit_counts[bin_ms][index]
            coarse_units = unit_counts[1000][index]
            fine_regions = region_counts[bin_ms][index]
            coarse_regions = region_counts[1000][index]
            v1._check_conservation(fine_units, coarse_units, bin_ms)
            v1._check_conservation(fine_regions, coarse_regions, bin_ms)
            unit_delta = fine_units.reshape(len(coarse_units), step, 40).sum(axis=1) - coarse_units
            region_delta = fine_regions.reshape(len(coarse_regions), step, 2).sum(axis=1) - coarse_regions
            unit_peak = max(unit_peak, int(np.abs(unit_delta).max(initial=0)))
            region_peak = max(region_peak, int(np.abs(region_delta).max(initial=0)))
            conservation["phases"][f"{bin_ms}:{name}"] = {
                "unit_max_abs_diff": int(np.abs(unit_delta).max(initial=0)),
                "region_max_abs_diff": int(np.abs(region_delta).max(initial=0))}
        conservation["bin_ms"][str(bin_ms)] = {"fine_bins_per_second": step,
                                                "unit_max_abs_diff": unit_peak,
                                                "region_max_abs_diff": region_peak}
    _require(all(int(conservation["bin_ms"][str(b)]["unit_max_abs_diff"]) == 0
                 and int(conservation["bin_ms"][str(b)]["region_max_abs_diff"]) == 0
                 for b in BIN_MS),
             "Fine native bins do not conserve the one-second unit and regional counts")

    witness = {}
    archived = spec.get("witness")
    _require(isinstance(archived, dict), "The spec must carry archived one-second witnesses")
    for index, name in enumerate(PHASES):
        _require(name in archived and isinstance(archived[name], dict)
                 and "counts" in archived[name],
                 f"The archived {name} witness is missing")
        expected = np.asarray(archived[name]["counts"], dtype=np.int64)
        actual = region_counts[1000][index]
        _require(actual.shape == expected.shape and np.array_equal(actual, expected),
                 f"{name} one-second regional counts differ from the archived original witness")
        witness[name] = {"source": str(archived[name].get("source", "archived")),
                         "max_abs_diff": 0}
    conservation["one_second_witness"] = witness
    conservation["pass"] = True
    return unit_counts, region_counts, conservation, witness


# --------------------------------------------------------------------------- #
# Fixed spatial basis (fit 100 ms only, shared by every resolution)
# --------------------------------------------------------------------------- #
def _contrast_space(size: int) -> np.ndarray:
    """Deterministic orthonormal basis of the zero-sum subspace of R^size."""
    size = int(size)
    _require(size >= 1, "A contrast space needs at least one bin")
    if size == 1:
        return np.zeros((1, 0), dtype=np.float64)
    basis = np.zeros((size, size - 1), dtype=np.float64)
    for column in range(size - 1):
        norm = np.sqrt((column + 1.0) * (column + 2.0))
        basis[:column + 1, column] = 1.0 / norm
        basis[column + 1, column] = -(column + 1.0) / norm
    _require(np.max(np.abs(basis.T @ basis - np.eye(size - 1)), initial=0.0) <= 1e-12,
             "Internal contrast space is not orthonormal")
    _require(np.max(np.abs(basis.sum(axis=0)), initial=0.0) <= 1e-12,
             "Internal contrast space is not zero-sum")
    return basis


def _spatial_basis(units_fit_100: np.ndarray) -> tuple[tuple[np.ndarray, ...], dict]:
    counts = np.asarray(units_fit_100, dtype=np.int64)
    _require(counts.ndim == 2 and counts.shape[1] == 40 and len(counts) >= 2,
             "The fit 100 ms panel must be a nonempty 40-unit table")
    _require((counts >= 0).all(), "Spatial-basis fit counts must be nonnegative")
    dt = 0.1
    contrast = _contrast_space(UNITS_PER_REGION)  # 20 x 19, zero-sum columns
    bases, per_region = [], []
    for region in range(2):
        unit_rates = counts[:, region * UNITS_PER_REGION:(region + 1) * UNITS_PER_REGION] / dt
        centered = unit_rates - unit_rates.mean(axis=1, keepdims=True)
        projected = centered @ contrast
        projected = projected - projected.mean(axis=0, keepdims=True)
        _, singular, vt = np.linalg.svd(projected, full_matrices=False)
        _require(len(singular) == UNITS_PER_REGION - 1 and singular[0] > 0.0,
                 "Fit-only 100 ms SVD has no positive unit contrast")
        directions = contrast @ vt.T
        for column in range(directions.shape[1]):
            pivot = int(np.argmax(np.abs(directions[:, column])))
            if directions[pivot, column] < 0.0:
                directions[:, column] *= -1.0
        mean_direction = np.full(UNITS_PER_REGION, 1.0 / np.sqrt(UNITS_PER_REGION))
        basis = np.column_stack([mean_direction, directions])
        orthonormal_error = float(np.max(np.abs(basis.T @ basis - np.eye(UNITS_PER_REGION)),
                                         initial=0.0))
        zero_sum_error = float(np.max(np.abs(basis[:, 1:].sum(axis=0)), initial=0.0))
        mean_reconstruction = mean_direction * float(np.ones(UNITS_PER_REGION) @ mean_direction)
        mean_error = float(np.max(np.abs(mean_reconstruction - np.ones(UNITS_PER_REGION)),
                                  initial=0.0))
        _require(orthonormal_error <= 1e-10 and zero_sum_error <= 1e-10 and mean_error <= 1e-12,
                 "Fit-only spatial basis is not an orthonormal zero-sum contrast extension")
        explained = np.square(singular) / float(np.square(singular).sum())
        bases.append(basis)
        per_region.append({"singular_values": singular.tolist(),
                           "explained_fraction": explained.tolist(),
                           "orthonormal_max_abs_error": orthonormal_error,
                           "zero_sum_max_abs_error": zero_sum_error,
                           "mean_reconstruction_max_abs_error": mean_error})
    audit = {
        "source": ("SVD of fit-phase 100 ms unit-rate temporal deviations after "
                   "per-row regional-mean removal"),
        "fit_only": True,
        "source_bin_ms": 100,
        "projected_training_columns_centered": True,
        "shared_across_bin_ms": list(BIN_MS),
        "contrast_space_shape": [UNITS_PER_REGION, UNITS_PER_REGION - 1],
        "coordinates_per_region_by_dim": {str(d): d // 2 for d in DIMENSIONS},
        "regions": per_region,
        "pass": True,
    }
    return tuple(bases), audit


# --------------------------------------------------------------------------- #
# Causal native-bin features at each origin
# --------------------------------------------------------------------------- #
def _second_stats(unit_counts: np.ndarray, bin_ms: int, basis: tuple[np.ndarray, ...],
                  dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing-second spatial means and zero-sum temporal contrasts.

    The returned rows index each complete native second.  ``spatial_mean`` has
    shape ``[seconds, 2, dim/2 - 1]`` and is the mean unit-rate projection over
    the ten/four/one native bins in that second.  ``temporal`` has shape
    ``[seconds, 2, (dim/2) * (step - 1)]`` and holds the zero-sum within-second
    dynamics of the whole regional chart, including its regional-mean column.
    """
    counts = np.asarray(unit_counts, dtype=np.int64)
    step = 1000 // int(bin_ms)
    _require(counts.ndim == 2 and counts.shape[1] == 40 and len(counts) % step == 0,
             "A native chart must be a whole number of 40-unit seconds")
    seconds = len(counts) // step
    _require(seconds > 0 and (counts >= 0).all(), "Native chart counts must be nonnegative")
    _require(2 <= int(dim) <= 40 and int(dim) % 2 == 0,
             "A chart dimension must be an even 2..40")
    channels = int(dim) // 2
    spatial_channels = channels - 1
    dt = int(bin_ms) / 1000.0
    unit_rates = counts.reshape(seconds, step, 2, UNITS_PER_REGION) / dt

    mean_rates = unit_rates.mean(axis=1)                       # [seconds, 2, 20]
    regional_mean = mean_rates.mean(axis=2)                    # [seconds, 2]
    spatial_mean = np.empty((seconds, 2, spatial_channels), dtype=np.float64)
    for region in range(2):
        centered = mean_rates[:, region, :] - regional_mean[:, region, None]
        spatial_mean[:, region, :] = centered @ basis[region][:, 1:channels]

    chart = np.empty((seconds, step, 2, channels), dtype=np.float64)
    chart[..., 0] = unit_rates.mean(axis=3)                    # regional mean per native bin
    for region in range(2):
        centered_bins = unit_rates[:, :, region, :] - chart[:, :, region, 0:1]
        chart[:, :, region, 1:] = centered_bins @ basis[region][:, 1:channels]

    temporal = np.zeros((seconds, 2, channels * (step - 1)), dtype=np.float64)
    if step > 1:
        within = chart - chart.mean(axis=1, keepdims=True)     # [seconds, step, 2, channels]
        time_contrast = _contrast_space(step)                  # step x (step - 1)
        projected = np.einsum("sbrk,bt->srkt", within, time_contrast)
        temporal = projected.reshape(seconds, 2, (step - 1) * channels)
    _require(np.isfinite(spatial_mean).all() and np.isfinite(temporal).all(),
             "Native chart features are not finite")
    return spatial_mean, temporal


def _features_at(spatial_mean: np.ndarray, temporal: np.ndarray,
                 indices: np.ndarray, dim: int) -> list[np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    spatial_channels = int(dim) // 2 - 1
    blocks: list[np.ndarray] = []
    for region in range(2):
        pieces = [spatial_mean[indices, region, :spatial_channels]]
        if temporal.shape[2] > 0:
            pieces.append(temporal[indices, region, :])
        features = np.concatenate(pieces, axis=1) if pieces else np.empty((len(indices), 0))
        _require(np.isfinite(features).all(), "A causal origin design is not finite")
        blocks.append(features)
    return blocks


def _design_matrices(data: "Prepared", bin_ms: int, dim: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    bin_ms = int(bin_ms)
    dim = int(dim)
    step = 1000 // bin_ms
    fit_spatial, fit_temporal = _second_stats(data._unit_counts[bin_ms][0], bin_ms,
                                              data._spatial_basis, dim)
    fit_indices = data._fit_offsets - 1
    _require(int(fit_indices.min()) >= 0 and int(fit_indices.max()) < len(fit_spatial),
             "A fit origin has no complete trailing second")
    fit_features = _features_at(fit_spatial, fit_temporal, fit_indices, dim)

    cal_spatial, cal_temporal = _second_stats(data._unit_counts[bin_ms][1], bin_ms,
                                              data._spatial_basis, dim)
    eval_spatial, eval_temporal = _second_stats(data._unit_counts[bin_ms][2], bin_ms,
                                                data._spatial_basis, dim)
    combined_spatial = np.concatenate([cal_spatial, eval_spatial], axis=0)
    combined_temporal = np.concatenate([cal_temporal, eval_temporal], axis=0)
    calibration_seconds = len(cal_spatial)
    eval_indices = calibration_seconds + data._eval_offsets - 1
    _require(int(eval_indices.min()) >= 0 and int(eval_indices.max()) < len(combined_spatial),
             "An evaluation origin has no released trailing second")
    eval_features = _features_at(combined_spatial, combined_temporal, eval_indices, dim)
    return fit_features, eval_features


def _standardize_fit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float64)
    _require(values.ndim == 2 and len(values) >= 2 and np.isfinite(values).all(),
             "A ridge design needs at least two finite fit rows")
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return center, scale


def _standardized_design(data: "Prepared", bin_ms: int, dim: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    fit_features, eval_features = _design_matrices(data, bin_ms, dim)
    fit_rows, eval_rows = [], []
    for region in range(2):
        if fit_features[region].shape[1] == 0:
            fit_rows.append(fit_features[region])
            eval_rows.append(eval_features[region])
            continue
        center, scale = _standardize_fit(fit_features[region])
        fit_rows.append((fit_features[region] - center) / scale)
        eval_rows.append((eval_features[region] - center) / scale)
    return fit_rows, eval_rows


# --------------------------------------------------------------------------- #
# Shared one-second AR/EWMA backbone, targets and C3 global proxy
# --------------------------------------------------------------------------- #
def _targets_for_origins(region_1s: np.ndarray, region_100: np.ndarray,
                         origins: np.ndarray, horizons_ms: tuple) -> np.ndarray:
    """Physical-rate targets: fractional short windows and terminal one-second windows.

    Short horizons use exact half-open ``[origin, origin + h)`` sums on the 100 ms
    count grid.  Longer horizons use the common one-second window
    ``[origin + h - 1000, origin + h)`` on the 1 s count grid.  Both are divided
    by the 20-unit panel and the width in seconds.
    """
    region_1s = np.asarray(region_1s, dtype=np.int64)
    region_100 = np.asarray(region_100, dtype=np.int64)
    origins = np.asarray(origins, dtype=np.int64)
    _require(region_1s.ndim == 2 and region_1s.shape[1] == 2
             and region_100.ndim == 2 and region_100.shape[1] == 2,
             "Targets need two regional count columns")
    _require((region_1s >= 0).all() and (region_100 >= 0).all(),
             "Target counts must be nonnegative")
    _require(origins.ndim == 1 and len(origins) > 0 and np.all(np.diff(origins) > 0),
             "Target origins must be a nonempty strictly increasing grid")
    result = np.empty((len(origins), len(horizons_ms), 2), dtype=np.float64)
    cumulative = np.concatenate([np.zeros((1, 2), dtype=np.int64),
                                 np.cumsum(region_100, axis=0)], axis=0)
    for column, horizon in enumerate(horizons_ms):
        horizon = int(horizon)
        _require(horizon >= 100 and horizon % 100 == 0, "Target horizons must be exact 100 ms multiples")
        if horizon < 1000:
            native = horizon // 100
            start = origins * 10
            stop = start + native
            _require(int(start.min()) >= 0 and int(stop.max()) <= len(region_100),
                     "A fractional target window escaped the 100 ms fit grid")
            values = (cumulative[stop] - cumulative[start]).astype(np.float64)
            result[:, column, :] = values / (UNITS_PER_REGION * (horizon / 1000.0))
        else:
            second = horizon // 1000
            index = origins + second - 1
            _require(int(index.min()) >= 0 and int(index.max()) < len(region_1s),
                     "A terminal one-second target window escaped the fixed grid")
            result[:, column, :] = region_1s[index].astype(np.float64) / float(UNITS_PER_REGION)
    _require(np.isfinite(result).all(), "Targets are not finite")
    return result


def _base_arrays(chart, states: np.ndarray, means: np.ndarray,
                 horizons_ms: tuple) -> np.ndarray:
    output = np.empty((len(states), len(horizons_ms), 2), dtype=np.float64)
    integer_horizons = sorted({int(h) // 1000 for h in horizons_ms if int(h) % 1000 == 0})
    trajectory_rates = (v1._predict_horizons(chart, states, means, integer_horizons, 1000)
                        if integer_horizons else {})
    for column, horizon in enumerate(horizons_ms):
        horizon = int(horizon)
        if horizon % 1000 == 0:
            output[:, column, :] = trajectory_rates[horizon // 1000]
        else:
            seconds = horizon / 1000.0
            anchored = means + (states - means) * (chart.poles[None, :] ** seconds)
            output[:, column, :] = v1._decode(chart, anchored)
    _require(np.isfinite(output).all(), "Backbone forecasts are not finite")
    return output


def _global_series(region_1s: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    rates = np.asarray(region_1s, dtype=np.float64) / float(UNITS_PER_REGION)
    standardized = (rates - center) / scale
    return standardized.mean(axis=1, keepdims=True)


def _global_arrays(region_counts: dict, center: np.ndarray, scale: np.ndarray,
                   fit_offsets: np.ndarray, eval_offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fit_series = _global_series(region_counts[1000][0], center, scale)
    calibration_series = _global_series(region_counts[1000][1], center, scale)
    evaluation_series = _global_series(region_counts[1000][2], center, scale)
    fit_means = v1._causal_edges(fit_series, 1000, GLOBAL_HALF_LIFE_S)
    calibration_means = v1._causal_edges(calibration_series, 1000, GLOBAL_HALF_LIFE_S)
    evaluation_means = v1._causal_edges(evaluation_series, 1000, GLOBAL_HALF_LIFE_S,
                                        initial=calibration_means[-1])
    _require(int(fit_offsets.max()) < len(fit_means)
             and int(eval_offsets.max()) < len(evaluation_means),
             "A global-proxy origin escaped its causal EWMA grid")
    return fit_means[fit_offsets], evaluation_means[eval_offsets]


def _base_eval_components(data: "Prepared",
                          unit_counts: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    units = data._unit_counts if unit_counts is None else unit_counts
    z_calibration = v1._chart_project(data._fit_chart, units[1000][1], 1000)
    z_evaluation = v1._chart_project(data._fit_chart, units[1000][2], 1000)
    origins, states, means = v1._eval_states(z_calibration, z_evaluation, 1000,
                                             max(HORIZONS_MS) // 1000)
    _require(np.array_equal(origins, data._eval_offsets),
             "The shared backbone evaluation origins changed")
    return _base_arrays(data._fit_chart, states, means, data.horizons_ms), means


def _global_eval_components(data: "Prepared",
                            region_counts: dict | None = None) -> np.ndarray:
    regions = data._region_counts if region_counts is None else region_counts
    calibration_series = _global_series(regions[1000][1], data._global_center, data._global_scale)
    evaluation_series = _global_series(regions[1000][2], data._global_center, data._global_scale)
    calibration_means = v1._causal_edges(calibration_series, 1000, GLOBAL_HALF_LIFE_S)
    evaluation_means = v1._causal_edges(evaluation_series, 1000, GLOBAL_HALF_LIFE_S,
                                        initial=calibration_means[-1])
    return evaluation_means[data._eval_offsets]


# --------------------------------------------------------------------------- #
# Public prepared state
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Prepared:
    fit_origins_s: np.ndarray
    eval_origins_s: np.ndarray
    horizons_ms: tuple
    targets_fit: np.ndarray
    targets_eval: np.ndarray
    base_fit: np.ndarray
    base_eval: np.ndarray
    global_fit: np.ndarray
    global_eval: np.ndarray
    conservation: dict
    basis_audit: dict
    fit_parity: dict | None = None
    _windows: tuple = ()
    _fit_offsets: np.ndarray = None
    _eval_offsets: np.ndarray = None
    _unit_counts: dict = None
    _region_counts: dict = None
    _spatial_basis: tuple = ()
    _fit_chart: object = None
    _fit_states: tuple = ()
    _eval_states: tuple = ()
    _global_center: np.ndarray = None
    _global_scale: np.ndarray = None
    _bin_ms: tuple = ()
    _dimensions: tuple = ()
    _ridge_relative: float = RIDGE_RELATIVE
    _rho_bound: float = RHO_BOUND
    _mean_half_life_s: float = MEAN_HALF_LIFE_S
    _global_half_life_s: float = GLOBAL_HALF_LIFE_S


def prepare(spec: dict, admitted: dict, protocol: dict) -> Prepared:
    settings = _settings(protocol)
    windows = _windows(spec, settings)
    horizons = settings["horizons_ms"]
    fit_offsets = settings["fit_offsets"]
    eval_offsets = settings["eval_offsets"]

    unit_counts, region_counts, conservation, _ = _build_counts(spec, admitted, settings)
    spatial_basis, basis_audit = _spatial_basis(unit_counts[100][0])
    conservation["basis_source_bin_ms"] = 100
    conservation["basis_shared_across_bin_ms"] = list(BIN_MS)

    targets_fit = _targets_for_origins(region_counts[1000][0], region_counts[100][0],
                                       fit_offsets, horizons)
    targets_eval = _targets_for_origins(region_counts[1000][2], region_counts[100][2],
                                        eval_offsets, horizons)

    fit_chart = v1._chart_fit(unit_counts[1000][0], 1000, 2,
                              float(settings["ridge_relative"]), float(settings["rho_bound"]))
    z_fit = v1._chart_project(fit_chart, unit_counts[1000][0], 1000)
    z_calibration = v1._chart_project(fit_chart, unit_counts[1000][1], 1000)
    z_evaluation = v1._chart_project(fit_chart, unit_counts[1000][2], 1000)
    fit_origins, fit_states, fit_means = v1._fit_states(z_fit, 1000,
                                                        max(horizons) // 1000)
    eval_origins, eval_states, eval_means = v1._eval_states(z_calibration, z_evaluation, 1000,
                                                            max(horizons) // 1000)
    _require(np.array_equal(fit_origins, fit_offsets),
             "The shared one-second fit origins differ from the frozen 1..150 grid")
    _require(np.array_equal(eval_origins, eval_offsets),
             "The shared one-second evaluation origins differ from the frozen 0..150 grid")
    base_fit = _base_arrays(fit_chart, fit_states, fit_means, horizons)
    base_eval = _base_arrays(fit_chart, eval_states, eval_means, horizons)

    global_center, global_scale = _standardize_fit(region_counts[1000][0] / float(UNITS_PER_REGION))
    global_fit, global_eval = _global_arrays(region_counts, global_center, global_scale,
                                             fit_offsets, eval_offsets)

    fit_parity = None
    reference = spec.get("fit_reference")
    if reference is not None:
        fit_parity = v1._fit_parity(region_counts[1000][0] / float(UNITS_PER_REGION), reference)

    return Prepared(
        fit_origins_s=np.asarray([windows[0][0] + int(offset) for offset in fit_offsets],
                                 dtype=np.int64),
        eval_origins_s=np.asarray([windows[2][0] + int(offset) for offset in eval_offsets],
                                  dtype=np.int64),
        horizons_ms=horizons,
        targets_fit=targets_fit, targets_eval=targets_eval,
        base_fit=base_fit, base_eval=base_eval,
        global_fit=global_fit, global_eval=global_eval,
        conservation=conservation, basis_audit=basis_audit,
        fit_parity=fit_parity,
        _windows=windows,
        _fit_offsets=fit_offsets, _eval_offsets=eval_offsets,
        _unit_counts=unit_counts, _region_counts=region_counts,
        _spatial_basis=spatial_basis,
        _fit_chart=fit_chart,
        _fit_states=(fit_origins, fit_states, fit_means),
        _eval_states=(eval_origins, eval_states, eval_means),
        _global_center=global_center, _global_scale=global_scale,
        _bin_ms=settings["bin_ms"], _dimensions=settings["dimensions"],
        _ridge_relative=float(settings["ridge_relative"]),
        _rho_bound=float(settings["rho_bound"]),
        _mean_half_life_s=float(settings["mean_half_life_s"]),
        _global_half_life_s=float(settings["global_half_life_s"]),
    )


# --------------------------------------------------------------------------- #
# Fit-only per-region standardized residual ridge
# --------------------------------------------------------------------------- #
def _ridge_heads(features_fit: np.ndarray, residual_fit: np.ndarray,
                 features_eval: np.ndarray, ridge_relative: float) -> tuple[np.ndarray, np.ndarray]:
    """One standardized ridge solve per region for all residual outcomes.

    Rows are fit origins and columns are the six horizon residuals.  Centering
    each outcome on the fit set gives the unpenalized residual intercept; the
    penalty is ``0.01 * n_fit_origins`` on the same standardized design.
    """
    features_fit = np.asarray(features_fit, dtype=np.float64)
    features_eval = np.asarray(features_eval, dtype=np.float64)
    residual_fit = np.asarray(residual_fit, dtype=np.float64)
    _require(features_fit.ndim == 2 and features_eval.ndim == 2
             and residual_fit.ndim == 2 and len(features_fit) == len(residual_fit)
             and features_fit.shape[1] == features_eval.shape[1],
             "A residual head needs aligned fit/evaluation design rows")
    _require(residual_fit.shape[1] >= 1
             and np.isfinite(features_fit).all() and np.isfinite(features_eval).all()
             and np.isfinite(residual_fit).all(),
             "A residual head received nonfinite values")
    intercept = residual_fit.mean(axis=0)
    channels = features_fit.shape[1]
    if channels == 0:
        return (np.broadcast_to(intercept, (len(features_fit), len(intercept))).copy(),
                np.broadcast_to(intercept, (len(features_eval), len(intercept))).copy())
    penalty = float(ridge_relative) * len(features_fit)
    weight = np.linalg.solve(features_fit.T @ features_fit + penalty * np.eye(channels),
                             features_fit.T @ (residual_fit - intercept[None, :]))
    return (intercept[None, :] + features_fit @ weight,
            intercept[None, :] + features_eval @ weight)


def neural_predictions(data: Prepared, bin_ms: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return C0 physical-rate predictions for one (bin width, chart dimension).

    The shared one-second AR/EWMA backbone is never refit.  Each region gets an
    independent fit-only standardized residual ridge with an unpenalized fit
    intercept and penalty ``0.01 * n_fit_origins``.  With no correction channels
    (d=2 at 1000 ms) the fit reduces exactly to that intercept.
    """
    _require(isinstance(data, Prepared), "neural_predictions needs a Prepared state")
    bin_ms = int(bin_ms)
    dim = int(dim)
    _require(bin_ms in data._bin_ms, "Requested bin width is outside the frozen A/B set")
    _require(dim in data._dimensions, "Requested chart dimension is outside the frozen A/B set")
    _require(dim % 2 == 0 and 1 <= dim // 2 <= UNITS_PER_REGION,
             "Chart dimensions must pair equally sized regional coordinate blocks")
    fit_design, eval_design = _standardized_design(data, bin_ms, dim)
    fit_prediction = np.empty_like(data.base_fit, dtype=np.float64)
    eval_prediction = np.empty_like(data.base_eval, dtype=np.float64)
    for region in range(2):
        _require(len(fit_design[region]) == len(data.targets_fit)
                 and len(eval_design[region]) == len(data.targets_eval),
                 "A residual-head design lost its paired origin grid")
        residual = (data.targets_fit[:, :, region] - data.base_fit[:, :, region])
        fit_correction, eval_correction = _ridge_heads(
            fit_design[region], residual, eval_design[region], data._ridge_relative)
        fit_prediction[:, :, region] = data.base_fit[:, :, region] + fit_correction
        eval_prediction[:, :, region] = data.base_eval[:, :, region] + eval_correction
    _require(np.isfinite(fit_prediction).all() and np.isfinite(eval_prediction).all(),
             "Neural predictions are not finite")
    return fit_prediction, eval_prediction


# --------------------------------------------------------------------------- #
# Prefix audit on actual future native counts
# --------------------------------------------------------------------------- #
def _perturb_eval_counts(data: Prepared, first_second: int, stop_second: int | None) -> Prepared:
    """Clone the prepared counts and add a heterogeneous positive future pattern.

    ``first_second`` and ``stop_second`` are phase-relative integer seconds in the
    released evaluation phase.  Native bins whose half-open interval starts at or
    after the cut are perturbed; bins strictly before it are untouched.
    """
    units = {}
    regions = {}
    for bin_ms, phases in data._unit_counts.items():
        step = 1000 // bin_ms
        arrays = [np.array(counts, dtype=np.int64, order="K", copy=True) for counts in phases]
        evaluation = arrays[2]
        start = int(first_second) * step
        stop = len(evaluation) if stop_second is None else int(stop_second) * step
        _require(0 <= start < stop <= len(evaluation),
                 "Audit perturbation window is outside the released evaluation phase")
        rows = np.arange(start, stop, dtype=np.int64)
        unit_pattern = 1 + (np.arange(40, dtype=np.int64) % 5)
        bin_pattern = 1 + (rows % 3)
        evaluation[start:stop] += bin_pattern[:, None] + unit_pattern[None, :]
        arrays[2] = evaluation
        units[bin_ms] = tuple(arrays)
        regions[bin_ms] = tuple(v1._region_counts(counts) for counts in arrays)
    return replace(data, _unit_counts=units, _region_counts=regions)


def _max_abs_diff(left, right) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64)
                               - np.asarray(right, dtype=np.float64)), initial=0.0))


def _design_max_abs_diff(left: list[np.ndarray], right: list[np.ndarray],
                         mask: np.ndarray) -> float:
    peak = 0.0
    for region in range(2):
        peak = max(peak, _max_abs_diff(left[region][mask], right[region][mask]))
    return peak


def _digest_arrays(arrays) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value, dtype="<f8")
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _trained_digests(data: Prepared) -> tuple[str, str]:
    basis_digest = _digest_arrays(data._spatial_basis)
    chart = data._fit_chart
    fit_parts = []
    for name in ("region_center", "region_scale", "poles",
                 "component_center", "component_scale", "decoder_w", "decoder_b"):
        value = getattr(chart, name, None)
        if value is not None:
            fit_parts.append(np.asarray(value, dtype=np.float64))
    return basis_digest, _digest_arrays(fit_parts)


def audit_prefix(data: Prepared) -> dict:
    """Prove the trained basis/backbone and designs are future-count blind.

    At evaluation seconds +60 and +120 we perturb actual native counts at and
    after the cut and require exact equality of the largest (d=40, 100 ms)
    evaluation design, the base EWMA/forecasts and the C3 global proxy through
    the cut.  A previously delivered one-second count perturbation strictly
    before the cut must be detected, and the first future origin must change.
    """
    _require(isinstance(data, Prepared), "audit_prefix needs a Prepared state")
    eval_start = int(data._windows[2][0])
    basis_digest, fit_digest = _trained_digests(data)
    _, original_design = _standardized_design(data, 100, 40)
    original_base, original_means = _base_eval_components(data)
    original_global = _global_eval_components(data)
    records = {}
    for cut in AUDIT_CUTS_S:
        cut = int(cut)
        offsets = np.asarray(data._eval_offsets, dtype=np.int64)
        at_or_before = offsets <= cut
        after = offsets > cut
        _require(bool(at_or_before.any()) and bool(after.any()),
                 f"Evaluation cut +{cut}s lacks origins on both sides")
        _require(cut in set(int(value) for value in offsets),
                 f"Evaluation cut +{cut}s is not a frozen evaluation origin")
        cut_rows = np.flatnonzero(offsets == cut)
        _require(len(cut_rows) == 1, "Evaluation cut does not identify one origin")

        future = _perturb_eval_counts(data, cut, None)
        _, future_design = _standardized_design(future, 100, 40)
        future_base, future_means = _base_eval_components(future)
        future_global = _global_eval_components(future)
        through_design = _design_max_abs_diff(future_design, original_design, at_or_before)
        through_ewma = _max_abs_diff(future_means[at_or_before], original_means[at_or_before])
        through_base = _max_abs_diff(future_base[at_or_before], original_base[at_or_before])
        through_global = _max_abs_diff(future_global[at_or_before], original_global[at_or_before])
        first_future = int(np.flatnonzero(after)[0])
        future_design_change = _design_max_abs_diff(
            future_design, original_design, np.arange(len(offsets)) == first_future)
        future_ewma_change = _max_abs_diff(future_means[first_future], original_means[first_future])
        future_base_change = _max_abs_diff(future_base[first_future], original_base[first_future])
        future_global_change = _max_abs_diff(future_global[first_future], original_global[first_future])
        _require(through_design == 0.0 and through_ewma == 0.0
                 and through_base == 0.0 and through_global == 0.0,
                 f"Future counts at evaluation +{cut}s leaked through the cut")
        _require(future_design_change > 0.0 and future_ewma_change > 0.0
                 and future_base_change > 0.0 and future_global_change > 0.0,
                 f"Future counts at evaluation +{cut}s were not detected after the cut")

        delivered = _perturb_eval_counts(data, cut - 1, cut)
        _, delivered_design = _standardized_design(delivered, 100, 40)
        delivered_base, delivered_means = _base_eval_components(delivered)
        delivered_global = _global_eval_components(delivered)
        delivered_design_change = _design_max_abs_diff(
            delivered_design, original_design, np.arange(len(offsets)) == cut_rows[0])
        delivered_ewma_change = _max_abs_diff(delivered_means[cut_rows[0]],
                                              original_means[cut_rows[0]])
        delivered_base_change = _max_abs_diff(delivered_base[cut_rows[0]],
                                              original_base[cut_rows[0]])
        delivered_global_change = _max_abs_diff(delivered_global[cut_rows[0]],
                                                original_global[cut_rows[0]])
        _require(delivered_design_change > 0.0 and delivered_ewma_change > 0.0
                 and delivered_base_change > 0.0 and delivered_global_change > 0.0,
                 f"Previously delivered counts before evaluation +{cut}s were not detected")

        records[f"+{cut}"] = {
            "cut_relative_s": cut,
            "cut_absolute_s": eval_start + cut,
            "origins_compared_through_cut": int(at_or_before.sum()),
            "future_origins_after_cut": int(after.sum()),
            "future_native_bins_by_bin_ms": {
                str(bin_ms): int((len(data._unit_counts[bin_ms][2])
                                  - cut * (1000 // bin_ms)))
                for bin_ms in BIN_MS},
            "future_perturbation": {
                "design_d40_bin100_max_abs_diff_through_cut": through_design,
                "design_d40_bin100_first_future_max_abs_diff": future_design_change,
                "base_ewma_max_abs_diff_through_cut": through_ewma,
                "base_ewma_first_future_max_abs_diff": future_ewma_change,
                "base_forecast_max_abs_diff_through_cut": through_base,
                "base_forecast_first_future_max_abs_diff": future_base_change,
                "global_proxy_max_abs_diff_through_cut": through_global,
                "global_proxy_first_future_max_abs_diff": future_global_change,
            },
            "delivered_control": {
                "design_d40_bin100_max_abs_diff_at_cut": delivered_design_change,
                "base_ewma_max_abs_diff_at_cut": delivered_ewma_change,
                "base_forecast_max_abs_diff_at_cut": delivered_base_change,
                "global_proxy_max_abs_diff_at_cut": delivered_global_change,
            },
        }
    after_basis_digest, after_fit_digest = _trained_digests(data)
    _require(basis_digest == after_basis_digest and fit_digest == after_fit_digest,
             "A prefix audit changed the trained spatial basis or backbone fit")
    return {"pass": True,
            "rule": ("future native counts at or after each evaluation cut leave the trained "
                     "basis, shared backbone, d40/100 ms design and C3 proxy exactly unchanged "
                     "through the cut; a delivered prior-second count perturbation is detected"),
            "trained_basis_sha256": basis_digest,
            "backbone_fit_sha256": fit_digest,
            "cuts": records}

"""Behavior context for the MAGI-HG M3 A/B/C v2 contrasts.

Pure in-memory construction.  Every feature is strictly past-only: the wheel
window is ``[origin - 1 s, origin)`` and trial-event recencies use only events
strictly before the origin.  A sample or event exactly at an origin is
withheld.  Wheel displacement is *recorded-only*: with fewer than two samples
inside the window it is exactly zero, never backfilled from an earlier sample
and never derived from a future sample.  Still periods therefore yield zero
displacement with a zero or one sample count rather than an intake failure.
Trial streams are consumed independently, so an arrived start or stimulation
is used even when the later feedback or trial end is missing.  Future wheel
values are used only as labels by :func:`joint_diagnostic`, never as inputs.

No file, network, intake or test execution lives here; all contract failures
raise :class:`~experiments.magi_hg_round.m0_ibl_sources.IntakeError`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .m0_ibl_sources import IntakeError

PHASES = ("no_event", "start", "stim_on", "feedback")
TASK_STREAMS = ("start", "stim_on", "feedback")
TASK_KEYS = ("intervals_0", "stimOn_times", "feedback_times")
WHEEL_FEATURES = ("wheel_signed_displacement_1s_rad",
                  "wheel_absolute_displacement_1s_rad")
TASK_FEATURES = ("trial_start_recency_s", "stim_on_recency_s", "feedback_recency_s")
FEATURE_NAMES = (*WHEEL_FEATURES, *TASK_FEATURES)
FEATURE_CAP_S = 180.0
MOVING_THRESHOLD_RAD = 0.02
PLACEBO_SHIFT_ORIGINS = 37
MIN_PLACEBO_ROWS = 4
RIDGE_RELATIVE = 0.01
TARGET_WIDTH_MS = 1000
GLOBAL_COLUMNS = 1
AUDIT_CUT_SECONDS = (60.0, 120.0)
AUDIT_WHEEL_STEP_RAD = 0.25
AUDIT_EARLY_STEP_RAD = 0.5
AUDIT_EVENT_MARGIN_S = 1000.0

__all__ = ["Context", "make_context", "context_predictions", "behavior_only",
           "joint_diagnostic", "audit_prefix"]


@dataclass(frozen=True)
class Context:
    """Behavior context rows aligned to fixed origins.

    ``wheel`` is ``[n, 2]`` signed and absolute one-second displacement in
    radians, recorded-only and zero when fewer than two samples lie in the
    window.  ``task`` is ``[n, 3]`` start, stim-on and feedback recency in
    seconds, capped at :data:`FEATURE_CAP_S`.  ``phase`` names the latest
    arrived task stream.  ``moving`` is the absolute displacement threshold
    indicator.  ``wheel_samples`` optionally counts the past wheel samples
    inside each one-second window.  ``values`` concatenates wheel and task
    feature columns.
    """

    wheel: np.ndarray
    task: np.ndarray
    phase: np.ndarray
    moving: np.ndarray
    wheel_samples: np.ndarray | None = None

    @property
    def values(self) -> np.ndarray:
        return np.column_stack((self.wheel, self.task))

    def __len__(self) -> int:
        return int(len(self.wheel))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IntakeError(message)


def _finite_scalar(value, label: str) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError) as error:
        raise IntakeError(f"{label} must be a finite scalar") from error
    _require(np.isfinite(scalar), f"{label} must be a finite scalar")
    return scalar


def _vector(values, label: str, minimum: int = 0) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    _require(array.ndim == 1, f"{label} must be a one-dimensional vector")
    _require(len(array) >= minimum, f"{label} needs at least {minimum} rows")
    _require(np.isfinite(array).all(), f"{label} must be finite")
    return array


def _events(trials: dict, key: str, label: str) -> np.ndarray:
    """Finite, ordered timestamps of one released event stream."""
    _require(isinstance(trials, dict), "Behavior trials must be a mapping")
    _require(key in trials, f"Behavior trials are missing {key}")
    values = np.asarray(trials[key], dtype=np.float64)
    _require(values.ndim == 1, f"{label} timestamps must be a vector")
    values = values[np.isfinite(values)]
    _require(not len(values) or bool(np.all(values[:-1] <= values[1:])),
             f"{label} events are not ordered")
    return values


def _behavior_arrays(behavior: dict) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Validate and expose only the streams used by the frozen context."""
    _require(isinstance(behavior, dict), "Behavior must be a mapping")
    for key in ("wheel_t", "wheel_x", "trials"):
        _require(key in behavior, f"Behavior is missing {key}")
    wheel_t = _vector(behavior["wheel_t"], "wheel_t", 0)
    wheel_x = _vector(behavior["wheel_x"], "wheel_x", 0)
    _require(len(wheel_t) == len(wheel_x), "Wheel timestamps and positions are misaligned")
    _require(bool(np.all(wheel_t[:-1] <= wheel_t[1:])), "wheel_t must be non-decreasing")
    trials = behavior["trials"]
    streams = tuple(_events(trials, key, label)
                    for key, label in zip(TASK_KEYS, TASK_STREAMS, strict=True))
    return wheel_t, wheel_x, streams


def _normalized_behavior(behavior: dict) -> dict:
    """A behavior mapping with validated streams and ignored fields dropped."""
    wheel_t, wheel_x, streams = _behavior_arrays(behavior)
    trials = {key: stream for key, stream in zip(TASK_KEYS, streams, strict=True)}
    return {"wheel_t": wheel_t, "wheel_x": wheel_x, "trials": trials}


def _origins(origins_s, support_start_s) -> tuple[np.ndarray, float]:
    origins = np.asarray(origins_s, dtype=np.float64)
    _require(origins.ndim == 1 and len(origins) > 0, "Origins must be a nonempty vector")
    _require(np.isfinite(origins).all(), "Origins must be finite")
    _require(bool(np.all(origins[:-1] <= origins[1:])), "Origins must be non-decreasing")
    support = _finite_scalar(support_start_s, "Support start")
    _require(float(origins[0]) >= support,
             "Origins must not precede the minimum support start")
    return origins, support


def _window_indices(wheel_t: np.ndarray, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half-open index bounds of ``[origin - 1 s, origin)`` per origin."""
    return (np.searchsorted(wheel_t, origins - 1.0, side="left"),
            np.searchsorted(wheel_t, origins, side="left"))


def _wheel_rows(wheel_t: np.ndarray, wheel_x: np.ndarray,
                origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recorded-only signed and absolute displacement over each past window.

    The window is ``[origin - 1 s, origin)``.  Fewer than two samples yields
    an exact zero; samples outside the window are never used to backfill it
    and no future sample can enter it.
    """
    first, end = _window_indices(wheel_t, origins)
    counts = (end - first).astype(np.int64)
    signed = np.zeros(len(origins), dtype=np.float64)
    observed = counts >= 2
    if bool(np.any(observed)):
        signed[observed] = wheel_x[end[observed] - 1] - wheel_x[first[observed]]
    wheel = np.column_stack((signed, np.abs(signed)))
    _require(np.isfinite(wheel).all(), "Wheel context values are not finite")
    return wheel, counts


def _task_rows(streams: tuple, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clipped past recencies and the last arrived time per stream."""
    rows = len(origins)
    task = np.full((rows, len(TASK_STREAMS)), FEATURE_CAP_S, dtype=np.float64)
    last_times = np.full((rows, len(TASK_STREAMS)), -np.inf, dtype=np.float64)
    for column, events in enumerate(streams):
        if not len(events):
            continue
        index = np.searchsorted(events, origins, side="left") - 1
        arrived = index >= 0
        last_times[arrived, column] = events[index[arrived]]
        recency = np.full(rows, FEATURE_CAP_S, dtype=np.float64)
        recency[arrived] = np.clip(origins[arrived] - events[index[arrived]],
                                   0.0, FEATURE_CAP_S)
        task[:, column] = recency
    return task, last_times


def _phase_labels(last_times: np.ndarray) -> np.ndarray:
    """Latest arrived stream; exact ties resolve to the later trial stage."""
    stream_order = ("feedback", "stim_on", "start")
    chosen = np.argmax(last_times[:, (2, 1, 0)], axis=1)
    phase = np.array(stream_order, dtype="<U8")[chosen]
    phase[~np.isfinite(last_times).any(axis=1)] = "no_event"
    return phase


def make_context(behavior: dict, origins_s, support_start_s) -> Context:
    """Build strictly past-only behavior rows at the supplied origins."""
    wheel_t, wheel_x, streams = _behavior_arrays(behavior)
    origins, _ = _origins(origins_s, support_start_s)
    wheel, wheel_samples = _wheel_rows(wheel_t, wheel_x, origins)
    task, last_times = _task_rows(streams, origins)
    moving = wheel[:, 1] >= MOVING_THRESHOLD_RAD
    return Context(wheel=wheel, task=task, phase=_phase_labels(last_times),
                   moving=moving, wheel_samples=wheel_samples)


def _context_arrays(context: Context, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _require(isinstance(context, Context), f"{label} must be a Context")
    wheel = np.asarray(context.wheel, dtype=np.float64)
    task = np.asarray(context.task, dtype=np.float64)
    phase = np.asarray(context.phase)
    moving = np.asarray(context.moving)
    rows = len(wheel)
    _require(rows > 0, f"{label} must contain at least one row")
    _require(wheel.shape == (rows, len(WHEEL_FEATURES)),
             f"{label} wheel must be [n, {len(WHEEL_FEATURES)}]")
    _require(task.shape == (rows, len(TASK_FEATURES)),
             f"{label} task must be [n, {len(TASK_FEATURES)}]")
    _require(phase.shape == (rows,) and set(phase.tolist()) <= set(PHASES),
             f"{label} phase values differ from the frozen strata")
    _require(moving.shape == (rows,) and moving.dtype == np.bool_,
             f"{label} moving must be a boolean [n] vector")
    _require(np.isfinite(wheel).all() and np.isfinite(task).all(),
             f"{label} context values are not finite")
    samples = getattr(context, "wheel_samples", None)
    if samples is not None:
        samples = np.asarray(samples)
        _require(samples.shape == (rows,)
                 and np.issubdtype(samples.dtype, np.integer)
                 and bool(np.all(samples >= 0)),
                 f"{label} wheel_samples must be nonnegative integer [n]")
    return wheel, task, np.asarray(context.phase)


def _ridge_fit(features_fit: np.ndarray, target_fit: np.ndarray,
               label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit-only centered standardized ridge coefficients.

    Features and targets are centered on the fit rows.  The returned mean is
    retained by callers that legitimately need a fitted intercept; correction
    callers drop it.  The penalty is ``0.01 * n_fit`` on the standardized
    design.
    """
    features_fit = np.asarray(features_fit, dtype=np.float64)
    target_fit = np.asarray(target_fit, dtype=np.float64)
    _require(features_fit.ndim == 2 and target_fit.ndim == 2,
             f"{label} ridge inputs must be matrices")
    _require(features_fit.shape[1] >= 1 and target_fit.shape[1] >= 1,
             f"{label} ridge inputs need at least one column")
    _require(len(features_fit) == len(target_fit) >= 2,
             f"{label} ridge needs at least two aligned fit rows")
    _require(np.isfinite(features_fit).all() and np.isfinite(target_fit).all(),
             f"{label} ridge inputs are not finite")
    center = features_fit.mean(axis=0)
    scale = features_fit.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    design = (features_fit - center) / scale
    mean = target_fit.mean(axis=0)
    penalty = RIDGE_RELATIVE * len(design)
    weight = np.linalg.solve(
        design.T @ design + penalty * np.eye(design.shape[1]),
        design.T @ (target_fit - mean))
    return center, scale, weight, mean


def _ridge_correction(features_fit: np.ndarray, residual_fit: np.ndarray,
                      features_eval: np.ndarray, label: str) -> np.ndarray:
    """Zero-fit-mean correction; the residual mean is deliberately dropped.

    The baseline already carries the fit intercept, so C1/C2/C3 corrections
    must not re-add a fit residual bias.
    """
    center, scale, weight, _ = _ridge_fit(features_fit, residual_fit, label)
    features_eval = np.asarray(features_eval, dtype=np.float64)
    _require(features_eval.ndim == 2
             and features_eval.shape[1] == weight.shape[0],
             f"{label} evaluation features differ in width")
    _require(np.isfinite(features_eval).all(),
             f"{label} evaluation features are not finite")
    prediction = ((features_eval - center) / scale) @ weight
    _require(np.isfinite(prediction).all(), f"{label} correction is not finite")
    return prediction


def _ridge_prediction(features_fit: np.ndarray, target_fit: np.ndarray,
                      features_eval: np.ndarray, label: str) -> np.ndarray:
    """Fitted-target-mean plus centered ridge for standalone predictions."""
    center, scale, weight, mean = _ridge_fit(features_fit, target_fit, label)
    features_eval = np.asarray(features_eval, dtype=np.float64)
    _require(features_eval.ndim == 2
             and features_eval.shape[1] == weight.shape[0],
             f"{label} evaluation features differ in width")
    _require(np.isfinite(features_eval).all(),
             f"{label} evaluation features are not finite")
    prediction = mean + ((features_eval - center) / scale) @ weight
    _require(np.isfinite(prediction).all(), f"{label} prediction is not finite")
    return prediction


def _within_phase_wheel_placebo(values: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Rotate only wheel columns by one row inside each adequate fit stratum."""
    design = np.array(values, dtype=np.float64, copy=True)
    rotated = 0
    for name in PHASES:
        index = np.flatnonzero(phase == name)
        if len(index) >= MIN_PLACEBO_ROWS:
            design[index, :len(WHEEL_FEATURES)] = np.roll(
                design[index, :len(WHEEL_FEATURES)], 1, axis=0)
            rotated += 1
    _require(rotated > 0,
             f"{MIN_PLACEBO_ROWS}-row placebo strata are absent from the fit context")
    return design


def _global_features(values, rows: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    _require(array.shape == (rows, GLOBAL_COLUMNS),
             f"{label} must be [n, {GLOBAL_COLUMNS}]")
    _require(np.isfinite(array).all(), f"{label} is not finite")
    return array


def context_predictions(train: Context, eval: Context, residual_fit,
                        global_fit=None, global_eval=None) -> dict[str, np.ndarray]:
    """Fit-only behavior corrections to a neural baseline.

    ``residual_fit`` is ``[n_fit, h, 2]``: fit targets minus the fixed neural
    baseline.  Each returned correction is ``[n_eval, h, 2]`` and is added to
    the baseline by the caller.  Required names are ``C1`` (signed and
    absolute wheel), ``C2`` (C1 plus event recencies), ``C2_time_shift`` (C2
    fit on 37-row circularly shifted fit features) and
    ``C2_within_phase_wheel`` (C2 fit with only wheel rows rotated by one
    inside adequate latest-event strata).  ``C3`` is added only when both
    global past-only proxies are supplied; each is a single ``[n, 1]`` causal
    column.  Every correction is centered on the fit design and adds no
    residual-mean bias: the fixed C0 fit intercept is already present.
    """
    train_wheel, train_task, train_phase = _context_arrays(train, "train")
    eval_wheel, eval_task, _ = _context_arrays(eval, "eval")
    residual = np.asarray(residual_fit, dtype=np.float64)
    fit_rows = len(train_wheel)
    _require(residual.ndim == 3 and residual.shape[0] == fit_rows
             and residual.shape[1] >= 1 and residual.shape[2] == len(WHEEL_FEATURES),
             "residual_fit must be [n_fit, h, 2]")
    _require(np.isfinite(residual).all(), "residual_fit is not finite")
    horizons = residual.shape[1]
    flat = residual.reshape(fit_rows, horizons * len(WHEEL_FEATURES))
    train_values = np.column_stack((train_wheel, train_task))
    eval_values = np.column_stack((eval_wheel, eval_task))
    result = {}
    result["C1"] = _ridge_correction(train_wheel, flat, eval_wheel, "C1").reshape(
        -1, horizons, len(WHEEL_FEATURES))
    result["C2"] = _ridge_correction(train_values, flat, eval_values, "C2").reshape(
        -1, horizons, len(WHEEL_FEATURES))
    _require(fit_rows > PLACEBO_SHIFT_ORIGINS,
             "C2_time_shift needs more than 37 fit rows")
    shifted = np.roll(train_values, PLACEBO_SHIFT_ORIGINS, axis=0)
    result["C2_time_shift"] = _ridge_correction(
        shifted, flat, eval_values, "C2_time_shift").reshape(
        -1, horizons, len(WHEEL_FEATURES))
    placebo = _within_phase_wheel_placebo(train_values, train_phase)
    result["C2_within_phase_wheel"] = _ridge_correction(
        placebo, flat, eval_values, "C2_within_phase_wheel").reshape(
        -1, horizons, len(WHEEL_FEATURES))
    _require((global_fit is None) == (global_eval is None),
             "C3 requires both global_fit and global_eval")
    if global_fit is not None:
        fit_global = _global_features(global_fit, fit_rows, "global_fit")
        eval_global = _global_features(global_eval, len(eval_wheel), "global_eval")
        result["C3"] = _ridge_correction(
            np.column_stack((train_values, fit_global)), flat,
            np.column_stack((eval_values, eval_global)), "C3").reshape(
            -1, horizons, len(WHEEL_FEATURES))
    return result


def behavior_only(train: Context, eval: Context, targets_fit) -> np.ndarray:
    """Fit-target-mean intercept plus the centered behavior ridge.

    ``targets_fit`` is ``[n_fit, h, 2]`` in physical target units.  The
    returned ``[n_eval, h, 2]`` contains no neural state.  Unlike the C1/C2/C3
    corrections this standalone control legitimately retains the fit target
    mean as its intercept.
    """
    train_wheel, train_task, _ = _context_arrays(train, "train")
    eval_wheel, eval_task, _ = _context_arrays(eval, "eval")
    targets = np.asarray(targets_fit, dtype=np.float64)
    fit_rows = len(train_wheel)
    _require(targets.ndim == 3 and targets.shape[0] == fit_rows
             and targets.shape[1] >= 1 and targets.shape[2] == len(WHEEL_FEATURES),
             "targets_fit must be [n_fit, h, 2]")
    _require(np.isfinite(targets).all(), "targets_fit is not finite")
    horizons = targets.shape[1]
    train_values = np.column_stack((train_wheel, train_task))
    eval_values = np.column_stack((eval_wheel, eval_task))
    prediction = _ridge_prediction(
        train_values,
        targets.reshape(fit_rows, horizons * len(WHEEL_FEATURES)),
        eval_values, "behavior_only")
    return prediction.reshape(-1, horizons, len(WHEEL_FEATURES))


def _horizons(horizons_ms) -> list[int]:
    try:
        horizons = [int(horizon) for horizon in horizons_ms]
    except (TypeError, ValueError) as error:
        raise IntakeError("horizons_ms must be an iterable of integers") from error
    _require(len(horizons) > 0, "horizons_ms must be nonempty")
    _require(all(horizon > 0 for horizon in horizons),
             "horizons_ms must be positive")
    _require(len(set(horizons)) == len(horizons), "horizons_ms must be unique")
    return horizons


def _horizon_values(container, horizons: list[int], rows: int,
                    label: str) -> dict[int, np.ndarray]:
    if isinstance(container, dict):
        picked = {}
        for horizon in horizons:
            key = horizon if horizon in container else str(horizon)
            _require(key in container, f"{label} is missing horizon {horizon} ms")
            picked[horizon] = container[key]
    elif isinstance(container, (list, tuple)):
        _require(len(container) == len(horizons),
                 f"{label} must provide one entry per horizon")
        picked = dict(zip(horizons, container, strict=True))
    else:
        array = np.asarray(container, dtype=np.float64)
        if array.ndim == 2:
            _require(len(horizons) == 1,
                     f"{label} must provide one entry per horizon")
            picked = {horizons[0]: array}
        else:
            _require(array.ndim == 3 and array.shape[1] == len(horizons),
                     f"{label} must be [n, h, 2] or a per-horizon mapping")
            picked = {horizon: array[:, index, :]
                      for index, horizon in enumerate(horizons)}
    result = {}
    for horizon in horizons:
        array = np.asarray(picked[horizon], dtype=np.float64)
        _require(array.shape == (rows, len(WHEEL_FEATURES)),
                 f"{label} at {horizon} ms must be [n, 2]")
        _require(np.isfinite(array).all(),
                 f"{label} at {horizon} ms is not finite")
        result[horizon] = array
    return result


def _origin_pair(values, rows: int, label: str) -> np.ndarray:
    origins = np.asarray(values, dtype=np.float64)
    _require(origins.ndim == 1 and len(origins) == rows,
             f"{label} must have one finite value per context row")
    _require(np.isfinite(origins).all(), f"{label} must be finite")
    _require(bool(np.all(origins[:-1] <= origins[1:])),
             f"{label} must be non-decreasing")
    return origins


def _target_interval(horizon_ms: int) -> tuple[float, float]:
    """Registered target interval offsets in seconds for one horizon."""
    horizon = int(horizon_ms)
    _require(horizon > 0, "Horizon widths must be positive")
    if horizon < TARGET_WIDTH_MS:
        return 0.0, horizon / 1000.0
    return (horizon - TARGET_WIDTH_MS) / 1000.0, horizon / 1000.0


def _future_abs_wheel(behavior: dict, origins: np.ndarray,
                      horizon_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Recorded-only absolute wheel displacement inside each target interval.

    The interval is ``[origin + h - 1 s, origin + h)`` for ``h >= 1 s`` and
    ``[origin, origin + h)`` below one second.  Both samples used lie inside
    the interval; fewer than two samples yields an exact zero and a small
    coverage count, never an intake failure, backfill or future leak.
    """
    wheel_t, wheel_x, _ = _behavior_arrays(behavior)
    origins = np.asarray(origins, dtype=np.float64)
    _require(origins.ndim == 1 and len(origins) > 0,
             "Future label origins must be a nonempty vector")
    _require(np.isfinite(origins).all(), "Future label origins must be finite")
    start_offset, end_offset = _target_interval(horizon_ms)
    start = origins + start_offset
    end = origins + end_offset
    first = np.searchsorted(wheel_t, start, side="left")
    finish = np.searchsorted(wheel_t, end, side="left")
    counts = (finish - first).astype(np.int64)
    labels = np.zeros(len(origins), dtype=np.float64)
    observed = counts >= 2
    if bool(np.any(observed)):
        labels[observed] = np.abs(wheel_x[finish[observed] - 1]
                                  - wheel_x[first[observed]])
    _require(np.isfinite(labels).all(), "Future wheel labels are not finite")
    return labels, counts


def _wheel_coverage(counts: np.ndarray) -> dict:
    return {
        "n_origins": int(len(counts)),
        "n_zero_sample": int(np.sum(counts == 0)),
        "n_single_sample": int(np.sum(counts == 1)),
        "n_observed": int(np.sum(counts >= 2)),
    }


def joint_diagnostic(train: Context, eval: Context, behavior: dict, horizons_ms,
                     fit_origins_s, eval_origins_s, targets_fit, targets_eval,
                     base_fit, base_eval) -> dict:
    """Physical 1 s-bin / d=2 joint diagnostic over the supplied horizons.

    Fixed neural baseline estimates are offsets; the zero-bias ``C2`` fit-only
    correction is added to them.  A separate, independent output head fits
    the future absolute wheel displacement of each horizon's target interval;
    that standalone head retains its observed fit-label mean.  Wheel values
    are labels only.  Each horizon carries its own measured wheel coverage.
    All returned values are JSON-serializable.
    """
    horizons = _horizons(horizons_ms)
    train_wheel, train_task, _ = _context_arrays(train, "train")
    eval_wheel, eval_task, _ = _context_arrays(eval, "eval")
    fit_rows, eval_rows = len(train_wheel), len(eval_wheel)
    fit_origins = _origin_pair(fit_origins_s, fit_rows, "fit_origins_s")
    eval_origins = _origin_pair(eval_origins_s, eval_rows, "eval_origins_s")
    target_fit = _horizon_values(targets_fit, horizons, fit_rows, "targets_fit")
    target_eval = _horizon_values(targets_eval, horizons, eval_rows, "targets_eval")
    fixed_fit = _horizon_values(base_fit, horizons, fit_rows, "base_fit")
    fixed_eval = _horizon_values(base_eval, horizons, eval_rows, "base_eval")
    train_values = np.column_stack((train_wheel, train_task))
    eval_values = np.column_stack((eval_wheel, eval_task))
    summaries = {}
    for horizon in horizons:
        residual = target_fit[horizon] - fixed_fit[horizon]
        correction = _ridge_correction(
            train_values, residual, eval_values,
            f"joint C2 correction at {horizon} ms")
        neural = fixed_eval[horizon] + correction
        neural_mse = float(np.mean(np.square(neural - target_eval[horizon])))
        neural_baseline = float(np.mean(np.square(
            fixed_eval[horizon] - target_eval[horizon])))
        fit_labels, fit_counts = _future_abs_wheel(behavior, fit_origins, horizon)
        eval_labels, eval_counts = _future_abs_wheel(behavior, eval_origins, horizon)
        fit_observed = fit_counts >= 2
        eval_observed = eval_counts >= 2
        wheel_mse = wheel_baseline = wheel_mean = None
        wheel_status = "missing"
        wheel_reason = None
        if int(fit_observed.sum()) >= 2 and int(eval_observed.sum()) >= 1:
            wheel = _ridge_prediction(
                train_values[fit_observed],
                fit_labels[fit_observed][:, None],
                eval_values[eval_observed],
                f"joint wheel label head at {horizon} ms")[:, 0]
            wheel_mse = float(np.mean(np.square(wheel - eval_labels[eval_observed])))
            wheel_mean = float(fit_labels[fit_observed].mean())
            wheel_baseline = float(np.mean(
                np.square(wheel_mean - eval_labels[eval_observed])))
            wheel_status = "observed"
        elif int(fit_observed.sum()) < 2:
            wheel_reason = "fewer than two observed fit intervals"
        else:
            wheel_reason = "no observed evaluation intervals"
        interval = _target_interval(horizon)
        summaries[horizon] = {
            "neural": {
                "mse_hz2": neural_mse,
                "baseline_mse_hz2": neural_baseline,
                "improvement_fraction": (None if neural_baseline <= 0.0
                                         else float(1.0 - neural_mse / neural_baseline)),
                "baseline": "fixed C0 neural estimate",
                "n_origins": int(eval_rows),
            },
            "wheel": {
                "mse_rad2": wheel_mse,
                "baseline_mse_rad2": wheel_baseline,
                "improvement_fraction": (
                    None if wheel_mse is None or wheel_baseline is None
                    or wheel_baseline <= 0.0
                    else float(1.0 - wheel_mse / wheel_baseline)),
                "baseline": "fit mean of observed absolute wheel labels",
                "fit_mean_rad": wheel_mean,
                "n_origins": int(eval_rows),
                "n_scored": int(eval_observed.sum()),
                "status": wheel_status,
                "reason": wheel_reason,
                "coverage": {"fit": _wheel_coverage(fit_counts),
                             "evaluation": _wheel_coverage(eval_counts)},
                "interval_s": [float(interval[0]), float(interval[1])],
                "label": ("absolute wheel displacement, recorded-only zero "
                          "when fewer than two samples lie in the interval"),
            },
            "heads": "independent neural-residual and wheel-label ridges",
        }
    return {
        "schema": "magi_hg.m3_ibl.abc.joint_anchor.v2",
        "anchor": {"bin_ms": TARGET_WIDTH_MS, "dim": 2},
        "horizons_ms": horizons,
        "wheel_label": ("recorded-only absolute wheel displacement in each "
                        "horizon's target interval ([origin+h-1s, origin+h) "
                        "for h>=1s, [origin, origin+h) below 1s); zero below "
                        "two samples; labels only, never an input"),
        "heads": "independent output heads; no shared fitted parameters",
        "horizons": summaries,
    }


def _rows_equal(left: Context, right: Context, mask: np.ndarray) -> bool:
    if not np.any(mask):
        return True
    return bool(np.array_equal(left.wheel[mask], right.wheel[mask])
                and np.array_equal(left.task[mask], right.task[mask])
                and np.array_equal(left.phase[mask], right.phase[mask])
                and np.array_equal(left.moving[mask], right.moving[mask]))


def _changed_rows(left: Context, right: Context) -> np.ndarray:
    return (np.any(left.wheel != right.wheel, axis=1)
            | np.any(left.task != right.task, axis=1)
            | (left.phase != right.phase)
            | (left.moving != right.moving))


def _first_changed(origins: np.ndarray, changed: np.ndarray,
                   mask: np.ndarray):
    index = np.flatnonzero(mask & changed)
    return None if not len(index) else float(origins[index[0]])


def _with_wheel(behavior: dict, wheel_x: np.ndarray) -> dict:
    return {"wheel_t": behavior["wheel_t"], "wheel_x": wheel_x,
            "trials": behavior["trials"]}


def audit_prefix(behavior: dict, eval_origins_s, support_start_s) -> dict:
    """Reconstruct evaluation prefixes independently around +60 s and +120 s.

    Future wheel samples and not-yet-arrived event times are perturbed at and
    after each cut.  Every row before the cut and the row at the cut must be
    exactly unchanged, while later rows must change.  The earlier-delivery
    positive control uses the latest evaluated origin at or before the cut
    whose past window has at least two samples; that window's last sample is
    perturbed and the witness origin must change.  If no such origin exists,
    the check reports a sparse-window status instead of failing the mouse;
    the parent gate can require a witness at both real cuts.  Returns
    ``pass: True`` only when every applicable comparison holds.
    """
    normalized = _normalized_behavior(behavior)
    origins, support = _origins(eval_origins_s, support_start_s)
    wheel_t = normalized["wheel_t"]
    wheel_x = normalized["wheel_x"]
    reference = float(origins[0])
    cuts = [reference + offset for offset in AUDIT_CUT_SECONDS]
    checks = []
    for offset, cut in zip(AUDIT_CUT_SECONDS, cuts, strict=True):
        _require(bool(np.any(origins == cut)),
                 f"Evaluation origins do not include the +{int(offset)} s cut")
        base = make_context(normalized, origins, support)
        before_cut = origins < cut
        at_cut = origins == cut
        after_cut = origins > cut
        first_index, end_index = _window_indices(wheel_t, origins)
        window_counts = end_index - first_index
        future = wheel_t >= cut
        perturbed_count = int(np.sum(future))
        wheel_changed = np.zeros(len(origins), dtype=bool)
        future_possible = np.zeros(len(origins), dtype=bool)
        after_wheel = 0
        if perturbed_count:
            future_x = wheel_x.copy()
            future_x[future] += AUDIT_WHEEL_STEP_RAD * (
                1.0 + np.arange(perturbed_count, dtype=np.float64))
            wheel_context = make_context(_with_wheel(normalized, future_x),
                                         origins, support)
            _require(_rows_equal(base, wheel_context, before_cut),
                     "Future wheel values changed a pre-cut context")
            _require(_rows_equal(base, wheel_context, at_cut),
                     "Future wheel values changed the at-cut context")
            wheel_changed = _changed_rows(base, wheel_context)
            after_wheel = int(np.sum(wheel_changed & after_cut))
            future_start = int(np.searchsorted(wheel_t, cut, side="left"))
            future_possible = (after_cut & (window_counts >= 2)
                               & (end_index - 1 >= future_start))
            if bool(np.any(future_possible)):
                _require(after_wheel > 0,
                         "Future wheel perturbation was not detectable after the cut")
                wheel_status = "detected"
            else:
                wheel_status = "insufficient_wheel_samples_after_cut"
        else:
            wheel_status = "no_future_wheel_samples"

        future_limit = float(origins[-1]) + AUDIT_EVENT_MARGIN_S
        moved_trials = {}
        moved_events = 0
        arriving_events = 0
        for key in TASK_KEYS:
            events = normalized["trials"][key].copy()
            mask = events >= cut
            count = int(np.sum(mask))
            moved_events += count
            arriving_events += int(np.sum(mask & (events < float(origins[-1]))))
            if count:
                events[mask] = future_limit + np.arange(count, dtype=np.float64)
            moved_trials[key] = events
        moved_context = make_context(
            {"wheel_t": wheel_t, "wheel_x": wheel_x, "trials": moved_trials},
            origins, support)
        _require(_rows_equal(base, moved_context, before_cut),
                 "Future event relocation changed a pre-cut context")
        _require(_rows_equal(base, moved_context, at_cut),
                 "Future event relocation changed the at-cut context")
        event_changed = _changed_rows(base, moved_context)
        after_events = int(np.sum(event_changed & after_cut))
        if arriving_events:
            _require(after_events > 0,
                     "Future event relocation was not detectable after the cut")

        witnesses = np.flatnonzero((origins <= cut) & (window_counts >= 2))
        early_changed = np.zeros(len(origins), dtype=bool)
        early_rows = 0
        early_time = None
        witness_origin = None
        witness_changed = False
        if len(witnesses):
            witness_index = int(witnesses[-1])
            witness_origin = float(origins[witness_index])
            early_index = int(end_index[witness_index] - 1)
            early_time = float(wheel_t[early_index])
            early_x = wheel_x.copy()
            early_x[early_index] += AUDIT_EARLY_STEP_RAD
            early_context = make_context(_with_wheel(normalized, early_x),
                                         origins, support)
            _require(_rows_equal(base, early_context, origins <= early_time),
                     "Earlier wheel perturbation changed a context before delivery")
            changed = _changed_rows(base, early_context)
            early_changed = changed & (origins > early_time)
            early_rows = int(np.sum(early_changed))
            witness_changed = bool(changed[witness_index])
            _require(witness_changed,
                     "Earlier delivered wheel perturbation did not change its witness origin")
            early_status = "detected"
        else:
            early_status = "insufficient_wheel_samples_before_cut"
        checks.append({
            "cut_s": float(cut),
            "offset_s": float(offset),
            "wheel_coverage": _wheel_coverage(window_counts),
            "future_wheel": {
                "samples_perturbed": perturbed_count,
                "pre_cut_rows_equal": True,
                "at_cut_rows_equal": True,
                "changed_rows_after_cut": after_wheel,
                "detectable": bool(np.any(future_possible)),
                "status": wheel_status,
                "first_changed_origin_s": _first_changed(
                    origins, wheel_changed, after_cut),
            },
            "future_events": {
                "events_moved": moved_events,
                "arriving_events_moved": arriving_events,
                "pre_cut_rows_equal": True,
                "at_cut_rows_equal": True,
                "changed_rows_after_cut": after_events,
                "first_changed_origin_s": _first_changed(
                    origins, event_changed, after_cut),
            },
            "earlier_wheel": {
                "sample_time_s": early_time,
                "witness_origin_s": witness_origin,
                "witness_changed": witness_changed,
                "pre_delivery_rows_equal": True,
                "changed_rows_after_delivery": early_rows,
                "detectable": witness_changed,
                "status": early_status,
                "first_changed_origin_s": (
                    None if early_time is None else _first_changed(
                        origins, early_changed, origins > early_time)),
            },
        })
    return {
        "schema": "magi_hg.m3_ibl.abc.audit_prefix.v2",
        "pass": True,
        "support_start_s": support,
        "evaluation_origin_s": reference,
        "n_origins": int(len(origins)),
        "cuts_s": [float(cut) for cut in cuts],
        "checks": checks,
        "notes": ("Independent context reconstructions; every comparison uses "
                  "the untouched clocks in the supplied behavior mapping. The "
                  "earlier-delivery control witnesses the latest evaluated "
                  "origin <= cut with at least two past-window samples and "
                  "reports a sparse-window status when no witness exists."),
    }

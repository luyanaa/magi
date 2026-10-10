"""Leakage-aware Toyoshima finite-lag transfer and conditional-NLL primitives.

All calcium inputs are supplied preprocessed arrays. Raw-time splitting occurs
before this module constructs any delay windows; the frozen reference basis is
not refit here.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial import cKDTree
from scipy.special import ndtr
from scipy.stats import chi2


@dataclass(frozen=True)
class RawTimeSplit:
    train_calcium: np.ndarray
    calibration_calcium: np.ndarray
    test_calcium: np.ndarray
    train_stimulus: np.ndarray
    calibration_stimulus: np.ndarray
    test_stimulus: np.ndarray
    train_trials: tuple[tuple[int, int], ...]
    calibration_trials: tuple[tuple[int, int], ...]
    test_trials: tuple[tuple[int, int], ...]
    calibration_boundary_frame: int
    boundary_frame: int
    total_frames: int
    requested_fraction: float
    requested_calibration_fraction: float

    @property
    def realized_fraction(self) -> float:
        return self.boundary_frame / self.total_frames

    @property
    def realized_calibration_fraction(self) -> float:
        return (
            (self.boundary_frame - self.calibration_boundary_frame)
            / self.boundary_frame
            if self.boundary_frame > 0 else 0.0
        )


class InsufficientSplitError(ValueError):
    """Trial boundaries cannot satisfy the requested raw-frame minima."""


def _validate_trials(
    trials: Sequence[Sequence[int]] | None, frame_count: int
) -> tuple[tuple[int, int], ...]:
    parsed: list[tuple[int, int]] = []
    for interval in trials or ():
        if len(interval) != 2:
            raise ValueError("each stimulus trial must be a [start, end) pair")
        lo, hi = int(interval[0]), int(interval[1])
        if lo < 0 or hi <= lo or hi > frame_count:
            raise ValueError("stimulus trial bounds must lie within the recording")
        parsed.append((lo, hi))
    if parsed != sorted(parsed):
        raise ValueError("stimulus trial intervals must be ordered")
    return tuple(parsed)


def _clip_trials(
    trials: Sequence[tuple[int, int]], start: int, stop: int
) -> tuple[tuple[int, int], ...]:
    clipped = []
    for lo, hi in trials:
        a, b = max(lo, start), min(hi, stop)
        if b > a:
            clipped.append((a - start, b - start))
    return tuple(clipped)


def split_raw_time(
    calcium: np.ndarray,
    stimulus: np.ndarray,
    trials: Sequence[Sequence[int]] | None,
    *,
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.0,
    min_train_frames: int = 1,
    min_calibration_frames: int = 1,
    min_test_frames: int = 1,
) -> RawTimeSplit:
    """Split raw frames into fit/calibration/test regions at trial boundaries."""
    signal = np.asarray(calcium)
    control = np.asarray(stimulus)
    if signal.ndim != 2 or signal.shape[1] < 2:
        raise ValueError("calcium must have shape (channels, frames)")
    if control.ndim == 2 and control.shape[0] == 1:
        control = control[0]
    if control.ndim != 1 or control.shape[0] != signal.shape[1]:
        raise ValueError("stimulus must be one scalar value per calcium frame")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one")
    if not 0.0 <= calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in [0, 1)")
    if (
        min_train_frames < 1 or min_calibration_frames < 1 or min_test_frames < 1
    ):
        raise ValueError("minimum split lengths must be positive")

    frame_count = int(signal.shape[1])
    intervals = _validate_trials(trials, frame_count)
    if not intervals:
        raise ValueError("trial intervals are required for trial-aligned splits")
    requested_test_boundary = train_fraction * frame_count
    candidates = {edge for interval in intervals for edge in interval}
    minimum_development = min_train_frames
    valid_test_boundaries = [
        edge for edge in candidates
        if minimum_development <= edge <= frame_count - min_test_frames
    ]
    if not valid_test_boundaries:
        raise InsufficientSplitError(
            "no stimulus boundary satisfies the minimum split lengths")
    test_boundary = min(
        valid_test_boundaries,
        key=lambda edge: (abs(edge - requested_test_boundary), edge),
    )

    if calibration_fraction > 0.0:
        requested_calibration_boundary = (
            test_boundary * (1.0 - calibration_fraction))
        calibration_candidates = {
            edge for interval in intervals for edge in interval
            if edge < test_boundary
        }
        valid_calibration_boundaries = [
            edge for edge in calibration_candidates
            if min_train_frames <= edge <= test_boundary - min_calibration_frames
        ]
        if not valid_calibration_boundaries:
            raise InsufficientSplitError(
                "no stimulus boundary satisfies the minimum "
                "fit/calibration lengths")
        calibration_boundary = min(
            valid_calibration_boundaries,
            key=lambda edge: (
                abs(edge - requested_calibration_boundary), edge)
        )
    else:
        calibration_boundary = test_boundary

    return RawTimeSplit(
        train_calcium=signal[:, :calibration_boundary],
        calibration_calcium=signal[:, calibration_boundary:test_boundary],
        test_calcium=signal[:, test_boundary:],
        train_stimulus=control[:calibration_boundary],
        calibration_stimulus=control[calibration_boundary:test_boundary],
        test_stimulus=control[test_boundary:],
        train_trials=_clip_trials(intervals, 0, calibration_boundary),
        calibration_trials=_clip_trials(
            intervals, calibration_boundary, test_boundary),
        test_trials=_clip_trials(intervals, test_boundary, frame_count),
        calibration_boundary_frame=int(calibration_boundary),
        boundary_frame=int(test_boundary),
        total_frames=frame_count,
        requested_fraction=float(train_fraction),
        requested_calibration_fraction=float(calibration_fraction),
    )

def train_only_channel_zscore(
    train_calcium: np.ndarray,
    test_calcium: np.ndarray,
    *,
    near_constant_threshold: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit channel z-scores on train frames and reuse them on held-out frames."""
    train = np.asarray(train_calcium, dtype=np.float64)
    test = np.asarray(test_calcium, dtype=np.float64)
    if (
        train.ndim != 2 or test.ndim != 2
        or train.shape[0] != test.shape[0]
        or train.shape[1] < 1 or test.shape[1] < 1
        or not np.isfinite(train).all() or not np.isfinite(test).all()
    ):
        raise ValueError("train and held-out calcium must be finite (channels, frames) arrays")
    if not np.isfinite(near_constant_threshold) or near_constant_threshold <= 0:
        raise ValueError("near-constant threshold must be finite and positive")
    mean = train.mean(axis=1)
    scale = train.std(axis=1)
    near_constant = scale < near_constant_threshold
    scale[near_constant] = 1.0
    train_normalized = (train - mean[:, None]) / scale[:, None]
    test_normalized = (test - mean[:, None]) / scale[:, None]
    return train_normalized, test_normalized, {
        "mode": "train_only_normalized",
        "method": "per-channel mean/std fit on raw-time fit prefix (ddof=0)",
        "fit_frame_count": int(train.shape[1]),
        "channel_mean": mean.tolist(),
        "channel_scale": scale.tolist(),
        "near_constant_channel_count": int(np.count_nonzero(near_constant)),
        "near_constant_scale_fallback": 1.0,
        "upstream_preprocessing_verified": False,
        "interpretation_limit": (
            "This refits a per-channel affine normalization on supplied arrays only; "
            "it removes pre-split scaling leakage only if upstream preprocessing was "
            "itself an invertible channelwise affine transform."
        ),
    }

def apply_train_only_channel_zscore(
    calcium: np.ndarray, statistics: dict[str, Any]
) -> np.ndarray:
    """Apply already-fitted channel z-scores to a held-out raw segment."""
    signal = np.asarray(calcium, dtype=np.float64)
    mean = np.asarray(statistics.get("channel_mean"), dtype=np.float64)
    scale = np.asarray(statistics.get("channel_scale"), dtype=np.float64)
    if (
        signal.ndim != 2 or signal.shape[1] < 1
        or mean.shape != (signal.shape[0],)
        or scale.shape != (signal.shape[0],)
        or not np.isfinite(signal).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("calcium and fitted channel statistics must be finite and aligned")
    return (signal - mean[:, None]) / scale[:, None]


def nearest_native_lag(dt_s: float, requested_tau_s: float) -> tuple[int, float]:
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    if not np.isfinite(requested_tau_s) or requested_tau_s <= 0:
        raise ValueError("requested_tau_s must be finite and positive")
    frames = max(1, int(np.floor(requested_tau_s / dt_s + 0.5)))
    return frames, float(frames * dt_s)


def physical_lags_match(
    source_tau_s: float,
    target_tau_s: float,
    requested_tau_s: float,
    tolerance_fraction: float = 0.03,
) -> bool:
    if tolerance_fraction < 0:
        raise ValueError("tolerance_fraction must be nonnegative")
    return abs(source_tau_s - target_tau_s) <= tolerance_fraction * requested_tau_s


def native_lag_error_fraction(actual_tau_s: float, requested_tau_s: float) -> float:
    if (
        not np.isfinite(actual_tau_s)
        or actual_tau_s <= 0
        or not np.isfinite(requested_tau_s)
        or requested_tau_s <= 0
    ):
        raise ValueError("actual and requested lags must be finite and positive")
    return float(abs(actual_tau_s - requested_tau_s) / requested_tau_s)


def physical_lags_match_requested(
    source_tau_s: float,
    target_tau_s: float,
    requested_tau_s: float,
    tolerance_fraction: float = 0.03,
) -> bool:
    """Require pair matching and each native lag to match the requested duration."""
    if not np.isfinite(tolerance_fraction) or tolerance_fraction < 0:
        raise ValueError("tolerance_fraction must be finite and nonnegative")
    return (
        physical_lags_match(
            source_tau_s, target_tau_s, requested_tau_s, tolerance_fraction)
        and native_lag_error_fraction(source_tau_s, requested_tau_s)
        <= tolerance_fraction
        and native_lag_error_fraction(target_tau_s, requested_tau_s)
        <= tolerance_fraction
    )


def _max_subject_group_lag_difference(
    source_subject: str,
    target_subject: str,
    source_taus: Sequence[float],
    target_taus: Sequence[float],
) -> float:
    """Return the pooled source/target lag spread used for matrix matching."""
    if len(source_taus) == 0 or len(target_taus) == 0:
        raise ValueError("subject groups must each contain at least one recording")
    if source_subject == target_subject:
        return 0.0
    return max(
        abs(source_tau - target_tau)
        for source_tau in source_taus
        for target_tau in target_taus
    )


def _effective_rank(values: np.ndarray) -> tuple[float, float]:
    singular = np.asarray(values, dtype=np.float64)
    positive = singular[singular > 0.0]
    if not len(positive):
        return 0.0, 0.0
    probability = positive / positive.sum()
    entropy_rank = float(np.exp(-np.sum(probability * np.log(probability))))
    participation_ratio = float(1.0 / np.sum(probability * probability))
    return entropy_rank, participation_ratio


def shared_basis_projection(
    coefficients: np.ndarray,
    basis_names: Sequence[str],
    channel_name_sets: Sequence[Sequence[str]],
    *,
    shared_channel_names: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], np.ndarray, int, float, dict[str, Any]]:
    """Build a shared least-squares projector and retain its singular spectrum."""
    coeff = np.asarray(coefficients, dtype=np.float64)
    names = tuple(str(name) for name in basis_names)
    if coeff.ndim != 3 or coeff.shape[2] != len(names):
        raise ValueError("coefficients must have shape (K, D, len(basis_names))")
    if not np.isfinite(coeff).all() or len(set(names)) != len(names):
        raise ValueError("basis coefficients and names must be finite and unique")
    sets = [set(map(str, values)) for values in channel_name_sets]
    if not sets:
        raise ValueError("at least one channel set is required")
    if shared_channel_names is None:
        shared = tuple(name for name in names if all(name in values for values in sets))
    else:
        shared = tuple(map(str, shared_channel_names))
        if len(set(shared)) != len(shared):
            raise ValueError("requested shared channel names must be unique")
        if any(name not in names or not all(name in values for values in sets) for name in shared):
            raise ValueError("requested shared channels must exist in the basis and every recording")
    if not shared:
        if shared_channel_names is None:
            raise ValueError("recordings have no shared basis channels")
        empty = {
            "coefficient_design_singular_values": [],
            "projection_matrix_singular_values": [],
            "projection_effective_rank_entropy": 0.0,
            "projection_effective_rank_participation_ratio": 0.0,
            "supported_pseudoinverse_singular_values": [],
        }
        return (), np.empty((0, 0)), 0, float("inf"), empty

    basis_idx = np.fromiter((names.index(name) for name in shared), dtype=np.int64)
    selected = coeff[:, :, basis_idx]
    design = selected.transpose(1, 2, 0).reshape(-1, coeff.shape[0])
    u, singular, vh = np.linalg.svd(design, full_matrices=False)
    tolerance = max(design.shape) * np.finfo(singular.dtype).eps * singular[0]
    supported = singular[singular > tolerance]
    rank = int(len(supported))
    supported_inverse = 1.0 / supported[::-1]
    effective_rank, participation_ratio = _effective_rank(supported_inverse)
    condition = (
        float(singular[0] / singular[-1])
        if rank == coeff.shape[0] and singular.size and singular[-1] > 0
        else float("inf")
    )
    diagnostics = {
        "coefficient_design_singular_values": singular.tolist(),
        "supported_pseudoinverse_singular_values": supported_inverse.tolist(),
        "projection_matrix_singular_values": (
            supported_inverse.tolist() if rank == coeff.shape[0] else []
        ),
        "projection_effective_rank_entropy": (
            effective_rank if rank == coeff.shape[0] else None
        ),
        "projection_effective_rank_participation_ratio": (
            participation_ratio if rank == coeff.shape[0] else None
        ),
        "effective_rank_definition": (
            "entropy and participation ratio of the projection-matrix singular values"
        ),
    }
    if rank < coeff.shape[0]:
        return shared, np.empty((design.shape[0], 0)), rank, condition, diagnostics
    projection = (u / singular[None, :]) @ vh
    return shared, projection, rank, condition, diagnostics


def projection_coverage_sweep(
    coefficients: np.ndarray,
    basis_names: Sequence[str],
    channel_name_sets: Sequence[Sequence[str]],
    channel_counts: Sequence[int],
) -> dict[str, Any]:
    """Measure fixed-basis projection conditioning at nested channel counts."""
    names = tuple(map(str, basis_names))
    sets = [set(map(str, values)) for values in channel_name_sets]
    if not sets:
        raise ValueError("at least one channel set is required")
    available = tuple(name for name in names if all(name in values for values in sets))
    results = {}
    for count in channel_counts:
        if int(count) < 1:
            raise ValueError("channel coverage counts must be positive")
        key = str(int(count))
        if int(count) > len(available):
            results[key] = {
                "status": "unavailable",
                "requested_channel_count": int(count),
                "available_channel_count": len(available),
            }
            continue
        selected = available[:int(count)]
        shared, _, rank, condition, spectrum = shared_basis_projection(
            coefficients,
            names,
            channel_name_sets,
            shared_channel_names=selected,
        )
        results[key] = {
            "status": "scored",
            "requested_channel_count": int(count),
            "shared_channel_names": list(shared),
            "rank": rank,
            "condition_number": float(condition) if np.isfinite(condition) else None,
            "spectrum": spectrum,
        }
    full_shared, _, full_rank, full_condition, full_spectrum = shared_basis_projection(
        coefficients,
        names,
        channel_name_sets,
        shared_channel_names=available,
    )
    return {
        "available_channel_count": len(available),
        "available_channel_names": list(available),
        "selection_order": "nested prefix in frozen basis channel order",
        "full_available_projection": {
            "shared_channel_names": list(full_shared),
            "rank": full_rank,
            "condition_number": (
                float(full_condition) if np.isfinite(full_condition) else None
            ),
            "spectrum": full_spectrum,
        },
        "levels": results,
    }


def state_covariance_diagnostics(states: np.ndarray) -> dict[str, Any]:
    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("states must be a finite (time, components) array")
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = np.square(singular) / max(len(values) - 1, 1)
    entropy_rank, participation_ratio = _effective_rank(eigenvalues)
    return {
        "sample_count": int(len(values)),
        "covariance_eigenvalues_descending": eigenvalues.tolist(),
        "effective_rank_entropy": entropy_rank,
        "effective_rank_participation_ratio": participation_ratio,
    }


def delay_window_reconstruction_metrics(
    train_calcium: np.ndarray,
    test_calcium: np.ndarray,
    channel_names: Sequence[str],
    shared_names: Sequence[str],
    train_states: np.ndarray,
    test_states: np.ndarray,
    *,
    embed_width: int,
    ridge: float = 1e-6,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Fit a train-only linear decoder from projected states to delay windows."""
    names = tuple(map(str, channel_names))
    shared = tuple(map(str, shared_names))
    if not shared or len(set(names)) != len(names) or not set(shared).issubset(names):
        raise ValueError("shared channels must be non-empty, unique, and observed")
    if embed_width < 1 or ridge < 0 or chunk_size < 1:
        raise ValueError("invalid reconstruction settings")
    train = np.asarray(train_calcium, dtype=np.float64)
    test = np.asarray(test_calcium, dtype=np.float64)
    z_train = np.asarray(train_states, dtype=np.float64)
    z_test = np.asarray(test_states, dtype=np.float64)
    if (
        train.ndim != 2 or test.ndim != 2
        or train.shape[0] != len(names) or test.shape[0] != len(names)
        or z_train.ndim != 2 or z_test.ndim != 2
        or z_train.shape[1] != z_test.shape[1]
        or not np.isfinite(z_train).all() or not np.isfinite(z_test).all()
    ):
        raise ValueError("calcium and state arrays have incompatible shapes")
    channel_indices = np.fromiter((names.index(name) for name in shared), dtype=np.int64)
    train_signal = train[channel_indices].T
    test_signal = test[channel_indices].T
    if train_signal.shape[0] < embed_width or test_signal.shape[0] < embed_width:
        raise ValueError("train and test segments must each span the TDE width")
    train_windows = np.lib.stride_tricks.sliding_window_view(
        train_signal, embed_width, axis=0
    ).transpose(0, 2, 1)
    test_windows = np.lib.stride_tricks.sliding_window_view(
        test_signal, embed_width, axis=0
    ).transpose(0, 2, 1)
    if len(train_windows) != len(z_train) or len(test_windows) != len(z_test):
        raise ValueError("state counts must match delay-window counts")

    design_width = z_train.shape[1] + 1
    gram = np.zeros((design_width, design_width), dtype=np.float64)
    cross = np.zeros((design_width, embed_width * len(shared)), dtype=np.float64)
    train_sum = np.zeros(embed_width * len(shared), dtype=np.float64)
    for start in range(0, len(z_train), chunk_size):
        stop = min(start + chunk_size, len(z_train))
        z_block = np.column_stack((np.ones(stop - start), z_train[start:stop]))
        x_block = np.ascontiguousarray(
            train_windows[start:stop].reshape(stop - start, -1)
        )
        gram += z_block.T @ z_block
        cross += z_block.T @ x_block
        train_sum += x_block.sum(axis=0)
    regularization = float(ridge) * max(float(np.trace(gram[1:, 1:])) / max(design_width - 1, 1), 1.0)
    system = gram.copy()
    system[1:, 1:] += regularization * np.eye(design_width - 1)
    decoder = np.linalg.solve(system, cross)
    train_mean = train_sum / len(train_windows)

    model_sse = 0.0
    baseline_sse = 0.0
    for start in range(0, len(z_test), chunk_size):
        stop = min(start + chunk_size, len(z_test))
        z_block = np.column_stack((np.ones(stop - start), z_test[start:stop]))
        x_block = np.ascontiguousarray(
            test_windows[start:stop].reshape(stop - start, -1)
        )
        residual = x_block - z_block @ decoder
        baseline = x_block - train_mean
        model_sse += float(np.sum(residual * residual))
        baseline_sse += float(np.sum(baseline * baseline))
    element_count = len(test_windows) * embed_width * len(shared)
    model_mse = model_sse / element_count
    baseline_mse = baseline_sse / element_count
    return {
        "status": "scored",
        "decoder": "train-only ridge-linear state-to-delay-window decoder",
        "train_window_count": int(len(train_windows)),
        "test_window_count": int(len(test_windows)),
        "output_dimensions": int(embed_width * len(shared)),
        "ridge": float(ridge),
        "normalized_rmse_vs_training_mean": float(np.sqrt(model_sse / baseline_sse))
        if baseline_sse > 0 else None,
        "r2_vs_training_mean": float(1.0 - model_sse / baseline_sse)
        if baseline_sse > 0 else None,
        "test_mse": float(model_mse),
        "training_mean_baseline_test_mse": float(baseline_mse),
    }


def project_delay_windows(
    calcium: np.ndarray,
    channel_names: Sequence[str],
    shared_names: Sequence[str],
    projection: np.ndarray,
    *,
    embed_width: int,
    chunk_size: int = 256,
) -> np.ndarray:
    """Project sliding windows without constructing a full copied TDE tensor."""
    signal = np.asarray(calcium, dtype=np.float64)
    names = tuple(map(str, channel_names))
    shared = tuple(map(str, shared_names))
    if signal.ndim != 2 or signal.shape[0] != len(names):
        raise ValueError("calcium must have shape (len(channel_names), frames)")
    if len(set(names)) != len(names) or not set(shared).issubset(names):
        raise ValueError("channel names must be unique and contain shared_names")
    if embed_width < 1 or chunk_size < 1 or signal.shape[1] < embed_width:
        raise ValueError("recording is too short for the requested TDE width")
    local_idx = np.fromiter((names.index(name) for name in shared), dtype=np.int64)
    selected = signal[local_idx].T
    if not np.isfinite(selected).all():
        raise ValueError("pair-shared calcium channels must be finite over the full recording")
    weights = np.asarray(projection, dtype=np.float64)
    expected = embed_width * len(shared)
    if weights.ndim != 2 or weights.shape[0] != expected:
        raise ValueError("projection rows must equal embed_width * shared_channels")

    windows = sliding_window_view(selected, embed_width, axis=0).transpose(0, 2, 1)
    result = np.empty((len(windows), weights.shape[1]), dtype=np.float64)
    for start in range(0, len(windows), chunk_size):
        stop = min(start + chunk_size, len(windows))
        block = np.ascontiguousarray(windows[start:stop].reshape(stop - start, expected))
        result[start:stop] = block @ weights
    return result


@dataclass(frozen=True)
class TransitionBatch:
    current: np.ndarray
    delta: np.ndarray
    history: np.ndarray
    control_path: np.ndarray
    tau_s: np.ndarray
    start_occurrence_indices: np.ndarray
    start_frame_indices: np.ndarray
    trial_ids: np.ndarray
    lag_frames: int
    embed_width: int = 1
    recording_ids: np.ndarray | None = None

    @property
    def size(self) -> int:
        return int(self.current.shape[0])


def _sample_control_path(
    stimulus: np.ndarray,
    start_frame: np.ndarray,
    lag_frames: int,
    knots: int,
) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, knots)
    positions = start_frame[:, None] + fractions[None, :] * lag_frames
    lo = np.floor(positions).astype(np.int64)
    hi = np.minimum(lo + 1, len(stimulus) - 1)
    weight = positions - lo
    return stimulus[lo] * (1.0 - weight) + stimulus[hi] * weight


def _trial_ids_for_frames(
    frame_indices: np.ndarray,
    trials: Sequence[tuple[int, int]],
) -> np.ndarray:
    labels = np.full(len(frame_indices), -1, dtype=np.int64)
    for trial_id, (lo, hi) in enumerate(trials):
        selected = (frame_indices >= lo) & (frame_indices < hi)
        labels[selected] = trial_id
    return labels


def make_transition_batch(
    occurrences: np.ndarray,
    stimulus: np.ndarray,
    trials: Sequence[tuple[int, int]],
    *,
    dt_s: float,
    lag_frames: int,
    embed_width: int,
    history_count: int = 3,
    control_knots: int = 5,
    raw_frame_offset: int = 0,
    recording_id: int = 0,
) -> TransitionBatch:
    """Create transitions within one raw segment; trials label bootstrap blocks."""
    z = np.asarray(occurrences, dtype=np.float64)
    u = np.asarray(stimulus, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 1 or not np.isfinite(z).all():
        raise ValueError("occurrences must be finite (time, components)")
    if u.ndim != 1 or not np.isfinite(u).all():
        raise ValueError("stimulus must be a finite scalar time series")
    if len(u) != len(z) + embed_width - 1:
        raise ValueError("stimulus length must match the raw segment and TDE width")
    if not np.isfinite(dt_s) or dt_s <= 0 or lag_frames < 1:
        raise ValueError("dt_s and lag_frames must be positive")
    if history_count < 0 or control_knots < 2:
        raise ValueError("invalid history or control-path size")
    if recording_id < 0:
        raise ValueError("recording_id must be nonnegative")
    max_history = history_count * lag_frames
    starts = np.arange(max_history, len(z) - lag_frames, dtype=np.int64)
    end_frame = starts + embed_width - 1
    control_path = _sample_control_path(u, end_frame, lag_frames, control_knots)
    history = np.stack(
        [z[starts - back * lag_frames] for back in range(1, history_count + 1)],
        axis=1,
    ) if history_count else np.empty((len(starts), 0, z.shape[1]))
    absolute_frames = raw_frame_offset + end_frame
    return TransitionBatch(
        current=z[starts],
        delta=z[starts + lag_frames] - z[starts],
        history=history,
        control_path=control_path,
        tau_s=np.full(len(starts), lag_frames * dt_s, dtype=np.float64),
        start_occurrence_indices=starts,
        start_frame_indices=absolute_frames,
        trial_ids=_trial_ids_for_frames(end_frame, trials),
        recording_ids=np.full(len(starts), recording_id, dtype=np.int64),
        lag_frames=int(lag_frames),
        embed_width=int(embed_width),
    )


def transition_frame_envelope(
    batch: TransitionBatch,
    segment_start_frame: int,
    segment_end_frame: int,
) -> dict[str, object]:
    """Report whether TDE context, lag targets, and history stay in one raw split."""
    start = int(segment_start_frame)
    end = int(segment_end_frame)
    if start < 0 or end <= start:
        raise ValueError("segment must be a non-empty half-open frame interval")
    if batch.embed_width < 1 or batch.lag_frames < 1:
        raise ValueError("transition batch must have positive width and lag")
    if batch.size < 1:
        return {
            "status": "empty",
            "segment_frame_interval_half_open": [start, end],
            "transition_count": 0,
            "current_windows_within_segment": False,
            "history_windows_within_segment": False,
            "history_right_edges_strictly_before_current": False,
            "target_windows_within_segment": False,
            "target_strictly_after_current": False,
            "no_future_calcium_leakage": False,
        }

    current_right = np.asarray(batch.start_frame_indices, dtype=np.int64)
    if current_right.shape != (batch.size,):
        raise ValueError("start frame indices must align with the transition batch")
    target_right = current_right + int(batch.lag_frames)
    current_left = current_right - int(batch.embed_width) + 1
    target_left = target_right - int(batch.embed_width) + 1
    history_count = int(batch.history.shape[1])
    history_back = np.arange(1, history_count + 1, dtype=np.int64)
    history_right = current_right[:, None] - (
        history_back[None, :] * int(batch.lag_frames))
    history_left = history_right - int(batch.embed_width) + 1

    current_contained = bool(
        np.all(current_left >= start) and np.all(current_right < end))
    history_contained = bool(
        not history_count
        or (np.all(history_left >= start) and np.all(history_right < end))
    )
    history_causal = bool(
        not history_count or np.all(history_right < current_right[:, None]))
    target_contained = bool(
        np.all(target_left >= start) and np.all(target_right < end))
    target_after_current = bool(np.all(target_right > current_right))
    no_future_leakage = bool(
        current_contained
        and history_contained
        and history_causal
        and target_contained
        and target_after_current
    )
    history_envelope = (
        [
            int(history_left.min()),
            int(history_right.max()) + 1,
        ]
        if history_count else None
    )
    return {
        "status": "contained" if no_future_leakage else "out_of_segment",
        "segment_frame_interval_half_open": [start, end],
        "transition_count": int(batch.size),
        "lag_frames": int(batch.lag_frames),
        "embed_width_frames": int(batch.embed_width),
        "first_current_right_edge_frame": int(current_right.min()),
        "last_current_right_edge_frame": int(current_right.max()),
        "first_target_right_edge_frame": int(target_right.min()),
        "last_target_right_edge_frame": int(target_right.max()),
        "current_window_frame_envelope_half_open": [
            int(current_left.min()),
            int(current_right.max()) + 1,
        ],
        "history_window_frame_envelope_half_open": history_envelope,
        "target_window_frame_envelope_half_open": [
            int(target_left.min()),
            int(target_right.max()) + 1,
        ],
        "control_path_frame_envelope_half_open": [
            int(current_right.min()),
            int(target_right.max()) + 1,
        ],
        "current_windows_within_segment": current_contained,
        "history_windows_within_segment": history_contained,
        "history_right_edges_strictly_before_current": history_causal,
        "target_windows_within_segment": target_contained,
        "target_strictly_after_current": target_after_current,
        "control_path_within_segment": bool(
            current_right.min() >= start and target_right.max() < end),
        "no_future_calcium_leakage": no_future_leakage,
    }


def concatenate_transition_batches(
    batches: Sequence[TransitionBatch],
) -> TransitionBatch:
    """Pool recordings without conflating their stimulus-trial bootstrap blocks."""
    if not batches:
        raise ValueError("at least one transition batch is required")
    first = batches[0]
    if any(
        batch.embed_width != first.embed_width
        or batch.current.shape[1] != first.current.shape[1]
        or batch.history.shape[1:] != first.history.shape[1:]
        or batch.control_path.shape[1] != first.control_path.shape[1]
        for batch in batches
    ):
        raise ValueError("transition batches must share state, history, and control shapes")

    trial_ids = []
    recording_ids = []
    next_trial_id = 0
    next_recording_id = 0
    for batch in batches:
        local_ids = np.asarray(batch.trial_ids, dtype=np.int64)
        remapped_trials = np.full(local_ids.shape, -1, dtype=np.int64)
        for label in np.unique(local_ids[local_ids >= 0]):
            remapped_trials[local_ids == label] = next_trial_id
            next_trial_id += 1
        trial_ids.append(remapped_trials)

        local_recording_ids = batch.recording_ids
        if local_recording_ids is None:
            local_recording_ids = np.zeros(batch.size, dtype=np.int64)
        else:
            local_recording_ids = np.asarray(
                local_recording_ids, dtype=np.int64)
        if local_recording_ids.shape != (batch.size,):
            raise ValueError("recording IDs must align with each transition batch")
        remapped_recordings = np.full(
            local_recording_ids.shape, -1, dtype=np.int64)
        for label in np.unique(local_recording_ids[local_recording_ids >= 0]):
            remapped_recordings[local_recording_ids == label] = next_recording_id
            next_recording_id += 1
        recording_ids.append(remapped_recordings)
    return TransitionBatch(
        current=np.concatenate([batch.current for batch in batches]),
        delta=np.concatenate([batch.delta for batch in batches]),
        history=np.concatenate([batch.history for batch in batches]),
        control_path=np.concatenate([batch.control_path for batch in batches]),
        tau_s=np.concatenate([batch.tau_s for batch in batches]),
        start_occurrence_indices=np.concatenate(
            [batch.start_occurrence_indices for batch in batches]
        ),
        start_frame_indices=np.concatenate(
            [batch.start_frame_indices for batch in batches]
        ),
        trial_ids=np.concatenate(trial_ids),
        recording_ids=np.concatenate(recording_ids),
        lag_frames=max(batch.lag_frames for batch in batches),
        embed_width=first.embed_width,
    )

def _uniformity_summary(values: np.ndarray) -> dict[str, Any]:
    sample = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    sample = sample[np.isfinite(sample)]
    if not len(sample):
        return {
            "sample_count": 0,
            "mean": None,
            "variance": None,
            "ks_distance_from_uniform": None,
        }
    count = len(sample)
    positions = np.arange(1, count + 1, dtype=np.float64) / count
    lower_positions = (np.arange(count, dtype=np.float64)) / count
    return {
        "sample_count": count,
        "mean": float(sample.mean()),
        "variance": float(sample.var()),
        "ks_distance_from_uniform": float(max(
            np.max(positions - sample),
            np.max(sample - lower_positions),
        )),
    }




def _gaussian_calibration_summary(
    mahalanobis_squared: np.ndarray,
    whitened_residual: np.ndarray,
    components: int,
    *,
    seed: int,
) -> dict[str, Any]:
    nominal_levels = (0.5, 0.8, 0.9, 0.95, 0.99)
    coverage = {
        str(level): float(np.mean(
            mahalanobis_squared <= chi2.ppf(level, components)))
        for level in nominal_levels
    }
    coordinate_pit = ndtr(whitened_residual)
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(components, 32))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    projected = whitened_residual @ directions
    return {
        "transition_count": int(len(mahalanobis_squared)),
        "mahalanobis_squared_mean": float(np.mean(mahalanobis_squared)),
        "mahalanobis_squared_per_dimension": float(
            np.mean(mahalanobis_squared) / components),
        "mahalanobis_coverage_by_nominal_probability": coverage,
        "whitened_coordinate_pit": _uniformity_summary(coordinate_pit),
        "random_projection_pit": {
            **_uniformity_summary(ndtr(projected)),
            "projection_count": int(directions.shape[1]),
            "seed": int(seed),
        },
    }


def _fit_shared_residual_covariance(
    residual: np.ndarray,
    *,
    shrinkage: float,
    jitter_scale: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    components = residual.shape[1]
    covariance = residual.T @ residual / max(len(residual), 1)
    covariance = np.atleast_2d(covariance)
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    average_variance = max(float(np.trace(covariance) / components), 0.0)
    jitter = max(
        average_variance * 1e-8 * jitter_scale,
        np.finfo(np.float64).eps,
    )
    covariance += jitter * np.eye(components)
    cholesky = np.linalg.cholesky(covariance)
    logdet = float(2.0 * np.log(np.diag(cholesky)).sum())
    eigenvalues = np.linalg.eigvalsh(covariance)
    return covariance, cholesky, logdet, eigenvalues, jitter


def _shared_gaussian_energy_score(
    prediction: np.ndarray,
    observed: np.ndarray,
    cholesky: np.ndarray,
    calibration_scale: float,
    *,
    draws: int,
    seed: int,
    chunk_size: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty(len(observed), dtype=np.float64)
    factor = cholesky * np.sqrt(max(float(calibration_scale), 1e-8))
    components = observed.shape[1]
    for start in range(0, len(observed), chunk_size):
        stop = min(start + chunk_size, len(observed))
        count = stop - start
        standard_normal = rng.normal(
            size=(2, count, draws, components))
        perturbations = np.einsum(
            "ij,nmj->nmi", factor, standard_normal[0], optimize=True)
        second_perturbations = np.einsum(
            "ij,nmj->nmi", factor, standard_normal[1], optimize=True)
        center = prediction[start:stop, None, :]
        target = observed[start:stop, None, :]
        distance_to_target = np.linalg.norm(
            center + perturbations - target, axis=2).mean(axis=1)
        independent_pair_distance = np.linalg.norm(
            perturbations - second_perturbations, axis=2).mean(axis=1)
        result[start:stop] = (
            distance_to_target - 0.5 * independent_pair_distance)
    return result


class StateConditionalGaussian:
    """RFF conditional mean with either conditional or shared Gaussian scale."""

    COVARIANCE_MODES = ("conditional_variance", "shared_shrinkage")

    def __init__(
        self,
        *,
        n_features: int = 64,
        ridge: float = 1.0,
        shrinkage: float = 0.10,
        seed: int = 42,
        include_history: bool = False,
        variance_floor_scale: float = 1.0,
        covariance_mode: str = "conditional_variance",
    ) -> None:
        if (
            n_features < 4 or ridge <= 0 or not 0.0 <= shrinkage < 1.0
            or not np.isfinite(variance_floor_scale) or variance_floor_scale <= 0
            or covariance_mode not in self.COVARIANCE_MODES
        ):
            raise ValueError("invalid conditional Gaussian model settings")
        self.n_features = int(n_features)
        self.ridge = float(ridge)
        self.shrinkage = float(shrinkage)
        self.seed = int(seed)
        self.include_history = bool(include_history)
        self.variance_floor_scale = float(variance_floor_scale)
        self.covariance_mode = covariance_mode
        self._fitted = False
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None

    def _raw_features(self, batch: TransitionBatch) -> np.ndarray:
        parts = [batch.current, batch.control_path, batch.tau_s[:, None]]
        if self.include_history:
            if batch.history.shape[1] < 1:
                raise ValueError("history model requires past states")
            parts.insert(1, batch.history.reshape(batch.size, -1))
        return np.concatenate(parts, axis=1)

    def _rff(self, raw: np.ndarray, *, fit: bool) -> np.ndarray:
        if fit:
            self.input_center = raw.mean(axis=0)
            self.input_scale = raw.std(axis=0)
            self.input_scale[self.input_scale < 1e-8] = 1.0
            standardized = (raw - self.input_center) / self.input_scale
            rng = np.random.default_rng(self.seed)
            sample = standardized
            if len(sample) > 256:
                sample = sample[rng.choice(len(sample), size=256, replace=False)]
            gram = sample @ sample.T
            diagonal = np.diag(gram)
            distances = np.maximum(diagonal[:, None] + diagonal[None, :] - 2.0 * gram, 0.0)
            upper = distances[np.triu_indices(len(sample), k=1)]
            positive = upper[upper > 1e-12]
            median_distance = float(np.median(positive)) if len(positive) else 1.0
            gamma = 1.0 / max(median_distance, 1e-8)
            self.rff_median_distance = median_distance
            self.rff_gamma = gamma
            self.weights = rng.normal(
                0.0, np.sqrt(2.0 * gamma),
                size=(standardized.shape[1], self.n_features),
            )
            self.phase = rng.uniform(0.0, 2.0 * np.pi, size=self.n_features)
            raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
                standardized @ self.weights + self.phase)
            self.phi_center = raw_phi.mean(axis=0)
            self.phi_scale = raw_phi.std(axis=0)
            self.phi_scale[self.phi_scale < 1e-8] = 1.0
            return (raw_phi - self.phi_center) / self.phi_scale
        standardized = (raw - self.input_center) / self.input_scale
        raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
            standardized @ self.weights + self.phase)
        return (raw_phi - self.phi_center) / self.phi_scale

    def fit(self, batch: TransitionBatch) -> "StateConditionalGaussian":
        if batch.size < self.n_features:
            raise ValueError("too few transitions for the configured RFF model")
        raw = self._raw_features(batch)
        features = self._rff(raw, fit=True)
        target = batch.delta
        self.target_center = target.mean(axis=0)
        gram = features.T @ features
        self.rff_gram_eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0.0)
        self.rff_effective_rank_entropy, self.rff_effective_rank_participation_ratio = (
            _effective_rank(self.rff_gram_eigenvalues)
        )
        positive_gram = self.rff_gram_eigenvalues[
            self.rff_gram_eigenvalues > np.finfo(np.float64).eps
            * max(float(self.rff_gram_eigenvalues[-1]), 1.0)
        ]
        self.rff_gram_condition_number = (
            float(positive_gram[-1] / positive_gram[0])
            if len(positive_gram) == self.n_features and positive_gram[0] > 0
            else None
        )
        self.ridge_system_condition_number = float(
            (self.rff_gram_eigenvalues[-1] + self.ridge)
            / (self.rff_gram_eigenvalues[0] + self.ridge)
        )
        self.effective_degrees_of_freedom = float(np.sum(
            self.rff_gram_eigenvalues
            / (self.rff_gram_eigenvalues + self.ridge)
        ))
        system = gram + self.ridge * np.eye(self.n_features)
        self.mean_coef = np.linalg.solve(
            system, features.T @ (target - self.target_center))
        residual = target - self.target_center - features @ self.mean_coef
        self.components = int(target.shape[1])
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None
        self.shared_covariance = None
        self.shared_covariance_cholesky = None
        self.shared_covariance_logdet = None
        self.shared_covariance_jitter = 0.0
        self.shared_covariance_eigenvalues = None
        self.correlation_matrix = None
        self.correlation_cholesky = None
        self.correlation_logdet = 0.0
        self.correlation_eigenvalues = None
        self.correlation_condition_number = None
        self.logvar_center = None
        self.logvar_coef = None
        if self.covariance_mode == "conditional_variance":
            self.var_floor = np.maximum(
                np.mean(residual * residual, axis=0)
                * 1e-4 * self.variance_floor_scale,
                1e-8,
            )
            log_target = np.log(residual * residual + self.var_floor)
            self.logvar_center = log_target.mean(axis=0)
            self.logvar_coef = np.linalg.solve(
                system, features.T @ (log_target - self.logvar_center))
            log_var = self.logvar_center + features @ self.logvar_coef
            variance = np.maximum(
                np.exp(np.clip(log_var, -30.0, 20.0)), self.var_floor)
            standardized_residual = residual / np.sqrt(variance)
            correlation = np.corrcoef(standardized_residual, rowvar=False)
            if np.ndim(correlation) == 0:
                correlation = np.ones((1, 1), dtype=np.float64)
            correlation = np.nan_to_num(
                correlation, nan=0.0, posinf=0.0, neginf=0.0)
            correlation = (correlation + correlation.T) * 0.5
            np.fill_diagonal(correlation, 1.0)
            correlation = (
                (1.0 - self.shrinkage) * correlation
                + self.shrinkage * np.eye(correlation.shape[0])
            )
            correlation_eigenvalues = np.linalg.eigvalsh(correlation)
            eigen_min = float(correlation_eigenvalues.min())
            if eigen_min <= 1e-8:
                correlation += np.eye(len(correlation)) * (
                    1e-8 - eigen_min + 1e-8)
                diagonal = np.sqrt(np.diag(correlation))
                correlation /= diagonal[:, None] * diagonal[None, :]
            self.correlation_matrix = correlation
            self.correlation_eigenvalues = np.linalg.eigvalsh(correlation)
            self.correlation_condition_number = float(
                self.correlation_eigenvalues[-1]
                / self.correlation_eigenvalues[0]
            )
            self.correlation_cholesky = np.linalg.cholesky(correlation)
            self.correlation_logdet = float(
                2.0 * np.log(np.diag(self.correlation_cholesky)).sum())
        else:
            self.var_floor = None
            (
                self.shared_covariance,
                self.shared_covariance_cholesky,
                self.shared_covariance_logdet,
                self.shared_covariance_eigenvalues,
                self.shared_covariance_jitter,
            ) = _fit_shared_residual_covariance(
                residual,
                shrinkage=self.shrinkage,
                jitter_scale=self.variance_floor_scale,
            )
            self.correlation_eigenvalues = self.shared_covariance_eigenvalues
            self.correlation_condition_number = float(
                self.shared_covariance_eigenvalues[-1]
                / self.shared_covariance_eigenvalues[0]
            )
        self._fitted = True
        return self

    def predict_mean(self, batch: TransitionBatch) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the conditional Gaussian model before predicting")
        features = self._rff(self._raw_features(batch), fit=False)
        return self.target_center + features @ self.mean_coef

    def fit_diagnostics(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the conditional Gaussian model before reading diagnostics")
        return {
            "covariance_mode": self.covariance_mode,
            "rff_feature_count": self.n_features,
            "rff_gamma": float(self.rff_gamma),
            "rff_median_squared_distance": float(self.rff_median_distance),
            "rff_input_scale_min": float(self.input_scale.min()),
            "rff_input_scale_max": float(self.input_scale.max()),
            "rff_gram_eigenvalues_descending": self.rff_gram_eigenvalues[::-1].tolist(),
            "rff_gram_effective_rank_entropy": self.rff_effective_rank_entropy,
            "rff_gram_effective_rank_participation_ratio": (
                self.rff_effective_rank_participation_ratio
            ),
            "rff_gram_condition_number": self.rff_gram_condition_number,
            "ridge_system_condition_number": self.ridge_system_condition_number,
            "effective_degrees_of_freedom": self.effective_degrees_of_freedom,
            "ridge": self.ridge,
            "variance_floor_scale": self.variance_floor_scale,
            "transition_variance_floor_by_state": (
                None if self.covariance_mode == "shared_shrinkage"
                else self.var_floor.tolist()
            ),
            "covariance_calibration_scale": self.covariance_calibration_scale,
            "calibration_transition_count": self.calibration_transition_count,
            "calibration_diagnostics": self.calibration_diagnostics_,
            "residual_correlation_eigenvalues": (
                None if self.covariance_mode == "shared_shrinkage"
                else self.correlation_eigenvalues.tolist()
            ),
            "residual_correlation_condition_number": (
                None if self.covariance_mode == "shared_shrinkage"
                else self.correlation_condition_number
            ),
            "shared_covariance_eigenvalues": (
                None if self.shared_covariance is None
                else self.shared_covariance_eigenvalues.tolist()
            ),
            "shared_covariance_jitter": self.shared_covariance_jitter,
        }

    def score_nll_terms(
        self,
        batch: TransitionBatch,
        *,
        covariance_spectrum_sample_count: int = 0,
    ) -> dict[str, Any]:
        if covariance_spectrum_sample_count < 0:
            raise ValueError("covariance spectrum sample count cannot be negative")
        spectrum_count = min(covariance_spectrum_sample_count, batch.size)
        spectrum_indices = (
            np.linspace(0, batch.size - 1, spectrum_count, dtype=np.int64)
            if spectrum_count else np.empty(0, dtype=np.int64)
        )
        if not self._fitted:
            raise RuntimeError("fit the conditional Gaussian model before scoring")
        raw = self._raw_features(batch)
        features = self._rff(raw, fit=False)
        prediction = self.target_center + features @ self.mean_coef
        residual = batch.delta - prediction
        floor_hit = np.zeros_like(residual, dtype=bool)
        covariance_eigenvalues = None
        calibration_scale = max(
            float(self.covariance_calibration_scale),
            np.finfo(np.float64).tiny,
        )
        if self.covariance_mode == "shared_shrinkage":
            covariance = self.shared_covariance
            whitened = np.linalg.solve(
                self.shared_covariance_cholesky, residual.T).T
            whitened /= np.sqrt(calibration_scale)
            scale = np.sqrt(np.diag(covariance) * calibration_scale)
            standardized = residual / scale
            quadratic = np.sum(whitened * whitened, axis=1)
            logdet = np.full(
                batch.size,
                self.shared_covariance_logdet
                + self.components * np.log(calibration_scale),
            )
            if spectrum_count:
                covariance_eigenvalues = np.broadcast_to(
                    self.shared_covariance_eigenvalues * calibration_scale,
                    (spectrum_count, self.components),
                )
        else:
            log_var = self.logvar_center + features @ self.logvar_coef
            raw_variance = np.exp(np.clip(log_var, -30.0, 20.0))
            floor_hit = raw_variance < self.var_floor
            variance = np.maximum(raw_variance, self.var_floor) * calibration_scale
            scales = np.sqrt(variance)
            standardized = residual / scales
            whitened = np.linalg.solve(
                self.correlation_cholesky, standardized.T).T
            quadratic = np.sum(whitened * whitened, axis=1)
            logdet = self.correlation_logdet + 2.0 * np.log(scales).sum(axis=1)
            if spectrum_count:
                covariance_eigenvalues = np.empty(
                    (spectrum_count, self.components), dtype=np.float64)
                for start in range(0, spectrum_count, 256):
                    stop = min(start + 256, spectrum_count)
                    block_scales = scales[spectrum_indices[start:stop]]
                    covariance = (
                        self.correlation_matrix[None, :, :]
                        * block_scales[:, :, None]
                        * block_scales[:, None, :]
                    )
                    covariance_eigenvalues[start:stop] = np.linalg.eigvalsh(covariance)
        constant = np.full(batch.size, self.components * np.log(2.0 * np.pi))
        half_quadratic = 0.5 * quadratic
        half_logdet = 0.5 * logdet
        half_constant = 0.5 * constant
        return {
            "prediction": prediction,
            "residual": residual,
            "standardized_residual": standardized,
            "whitened_residual": whitened,
            "variance_floor_hit": floor_hit,
            "conditional_covariance_eigenvalues": covariance_eigenvalues,
            "mahalanobis_squared": quadratic,
            "logdet_covariance": logdet,
            "normalization_constant": constant,
            "nll_quadratic_term": half_quadratic,
            "nll_logdet_term": half_logdet,
            "nll_constant_term": half_constant,
            "nll_per_transition": half_quadratic + half_logdet + half_constant,
        }

    def calibrate(
        self, batch: TransitionBatch, *, seed: int = 42
    ) -> dict[str, Any]:
        """Fit one covariance scale on the independent calibration segment."""
        if not self._fitted:
            raise RuntimeError("fit the conditional Gaussian model before calibration")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        terms = self.score_nll_terms(batch)
        scale = max(
            float(terms["mahalanobis_squared"].mean() / self.components),
            1e-8,
        )
        self.covariance_calibration_scale = scale
        self.calibration_transition_count = int(batch.size)
        self.calibration_diagnostics_ = {
            "covariance_calibration_scale": scale,
            **self._calibration_summary(
                terms["mahalanobis_squared"] / scale,
                terms["whitened_residual"] / np.sqrt(scale),
                seed=seed,
            ),
        }
        return self.calibration_diagnostics_

    def _calibration_summary(
        self,
        mahalanobis_squared: np.ndarray,
        whitened_residual: np.ndarray,
        *,
        seed: int,
    ) -> dict[str, Any]:
        return _gaussian_calibration_summary(
            mahalanobis_squared,
            whitened_residual,
            self.components,
            seed=seed,
        )

    def calibration_diagnostics(
        self, batch: TransitionBatch, *, seed: int = 42
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the conditional Gaussian model before calibration diagnostics")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        terms = self.score_nll_terms(batch)
        return {
            "covariance_calibration_scale": float(self.covariance_calibration_scale),
            **self._calibration_summary(
                terms["mahalanobis_squared"],
                terms["whitened_residual"],
                seed=seed,
            ),
        }

    def score_diagnostics(
        self,
        batch: TransitionBatch,
        *,
        terms: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if terms is None:
            terms = self.score_nll_terms(
                batch, covariance_spectrum_sample_count=256)
        elif terms["conditional_covariance_eigenvalues"] is None:
            raise ValueError("score diagnostics require covariance-spectrum score terms")
        eigenvalues = terms["conditional_covariance_eigenvalues"]
        condition = eigenvalues[:, -1] / eigenvalues[:, 0]
        standardized = terms["whitened_residual"]
        floor_hits = terms["variance_floor_hit"]
        floor_applies = self.covariance_mode == "conditional_variance"
        return {
            "transition_count": batch.size,
            "output_dimension": self.components,
            "covariance_spectrum_sample_count": len(eigenvalues),
            "covariance_eigenvalue_min": float(eigenvalues.min()),
            "covariance_eigenvalue_quantiles": np.quantile(
                eigenvalues, (0.0, 0.25, 0.5, 0.75, 1.0), axis=0
            ).tolist(),
            "covariance_condition_number_median": float(np.median(condition)),
            "covariance_condition_number_p95": float(np.quantile(condition, 0.95)),
            "variance_floor_applies": floor_applies,
            "variance_floor_hit_coordinate_fraction": (
                float(floor_hits.mean()) if floor_applies else None
            ),
            "transitions_with_any_variance_floor_hit_fraction": (
                float(np.any(floor_hits, axis=1).mean()) if floor_applies else None
            ),
            "whitened_residual_mean": float(standardized.mean()),
            "whitened_residual_std": float(standardized.std()),
            "whitened_residual_abs_quantiles": np.quantile(
                np.abs(standardized), (0.5, 0.9, 0.95, 0.99)
            ).tolist(),
            "mahalanobis_squared_mean": float(
                terms["mahalanobis_squared"].mean()),
            "mahalanobis_squared_per_dimension": float(
                terms["mahalanobis_squared"].mean() / self.components),
        }

    def score_nll(self, batch: TransitionBatch) -> np.ndarray:
        return self.score_nll_terms(batch)["nll_per_transition"]

    def score_energy(
        self,
        batch: TransitionBatch,
        *,
        draws: int = 32,
        seed: int = 42,
        chunk_size: int = 256,
    ) -> np.ndarray:
        """Estimate the multivariate energy score without matrix inverses."""
        if not self._fitted:
            raise RuntimeError("fit the conditional Gaussian model before scoring")
        if draws < 2 or chunk_size < 1 or batch.size < 1:
            raise ValueError("energy score requires transitions, at least two draws, and positive chunks")
        features = self._rff(self._raw_features(batch), fit=False)
        prediction = self.target_center + features @ self.mean_coef
        calibration_scale = max(float(self.covariance_calibration_scale), 1e-8)
        if self.covariance_mode == "shared_shrinkage":
            return _shared_gaussian_energy_score(
                prediction,
                batch.delta,
                self.shared_covariance_cholesky,
                calibration_scale,
                draws=draws,
                seed=seed,
                chunk_size=chunk_size,
            )
        log_var = self.logvar_center + features @ self.logvar_coef
        raw_variance = np.exp(np.clip(log_var, -30.0, 20.0))
        scales = np.sqrt(
            np.maximum(raw_variance, self.var_floor) * calibration_scale)
        rng = np.random.default_rng(seed)
        result = np.empty(batch.size, dtype=np.float64)
        for start in range(0, batch.size, chunk_size):
            stop = min(start + chunk_size, batch.size)
            count = stop - start
            factor = (
                scales[start:stop, :, None]
                * self.correlation_cholesky[None, :, :]
            )
            standard_normal = rng.normal(
                size=(2, count, draws, self.components))
            perturbations = np.einsum(
                "nij,nmj->nmi", factor, standard_normal[0], optimize=True)
            second_perturbations = np.einsum(
                "nij,nmj->nmi", factor, standard_normal[1], optimize=True)
            center = prediction[start:stop, None, :]
            observed = batch.delta[start:stop, None, :]
            distance_to_observation = np.linalg.norm(
                center + perturbations - observed, axis=2).mean(axis=1)
            independent_pair_distance = np.linalg.norm(
                perturbations - second_perturbations, axis=2).mean(axis=1)
            result[start:stop] = (
                distance_to_observation - 0.5 * independent_pair_distance)
        return result


class LinearConditionalGaussian:
    """Affine transition mean with a shared shrinkage residual covariance."""

    def __init__(
        self,
        *,
        ridge: float = 1.0,
        shrinkage: float = 0.10,
        include_history: bool = False,
        variance_floor_scale: float = 1.0,
    ) -> None:
        if (
            not np.isfinite(ridge)
            or ridge <= 0
            or not 0.0 <= shrinkage < 1.0
            or not np.isfinite(variance_floor_scale)
            or variance_floor_scale <= 0
        ):
            raise ValueError("invalid linear conditional Gaussian settings")
        self.ridge = float(ridge)
        self.shrinkage = float(shrinkage)
        self.include_history = bool(include_history)
        self.variance_floor_scale = float(variance_floor_scale)
        self.covariance_mode = "shared_shrinkage"
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None
        self._fitted = False

    def _raw_features(self, batch: TransitionBatch) -> np.ndarray:
        parts = [batch.current, batch.control_path, batch.tau_s[:, None]]
        if self.include_history:
            if batch.history.shape[1] < 1:
                raise ValueError("history model requires past states")
            parts.insert(1, batch.history.reshape(batch.size, -1))
        return np.concatenate(parts, axis=1)

    def _design(self, batch: TransitionBatch, *, fit: bool) -> np.ndarray:
        raw = self._raw_features(batch)
        if fit:
            self.input_center = raw.mean(axis=0)
            self.input_scale = raw.std(axis=0)
            self.input_scale[self.input_scale < 1e-8] = 1.0
        standardized = (raw - self.input_center) / self.input_scale
        return np.concatenate(
            (np.ones((batch.size, 1), dtype=np.float64), standardized),
            axis=1,
        )

    def fit(self, batch: TransitionBatch) -> "LinearConditionalGaussian":
        if batch.size < 2:
            raise ValueError("linear conditional model needs at least two transitions")
        features = self._design(batch, fit=True)
        self.components = int(batch.delta.shape[1])
        self.design_gram = features.T @ features
        self.design_eigenvalues = np.maximum(
            np.linalg.eigvalsh(self.design_gram), 0.0)
        penalty = self.ridge * np.eye(features.shape[1])
        penalty[0, 0] = 0.0
        system = self.design_gram + penalty
        self.mean_coef = np.linalg.solve(
            system, features.T @ batch.delta)
        residual = batch.delta - features @ self.mean_coef
        (
            self.shared_covariance,
            self.shared_covariance_cholesky,
            self.shared_covariance_logdet,
            self.shared_covariance_eigenvalues,
            self.shared_covariance_jitter,
        ) = _fit_shared_residual_covariance(
            residual,
            shrinkage=self.shrinkage,
            jitter_scale=self.variance_floor_scale,
        )
        self.ridge_system_condition_number = float(np.linalg.cond(system))
        self.effective_degrees_of_freedom = float(
            np.trace(np.linalg.solve(system, self.design_gram)))
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None
        self.covariance_calibration_scale = 1.0
        self._fitted = True
        return self

    def predict_mean(self, batch: TransitionBatch) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the linear conditional model before predicting")
        return self._design(batch, fit=False) @ self.mean_coef

    def fit_diagnostics(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the linear conditional model before diagnostics")
        return {
            "mean_model": "affine_linear",
            "include_history": self.include_history,
            "linear_input_dimension": int(self.mean_coef.shape[0]),
            "linear_coefficient_count": int(self.mean_coef.size),
            "ridge": self.ridge,
            "ridge_system_condition_number": self.ridge_system_condition_number,
            "effective_degrees_of_freedom": self.effective_degrees_of_freedom,
            "shared_covariance_eigenvalues": (
                self.shared_covariance_eigenvalues.tolist()),
            "shared_covariance_condition_number": float(
                self.shared_covariance_eigenvalues[-1]
                / self.shared_covariance_eigenvalues[0]),
            "shared_covariance_jitter": self.shared_covariance_jitter,
            "covariance_calibration_scale": self.covariance_calibration_scale,
            "calibration_transition_count": self.calibration_transition_count,
            "calibration_diagnostics": self.calibration_diagnostics_,
        }

    def score_nll_terms(
        self,
        batch: TransitionBatch,
        *,
        covariance_spectrum_sample_count: int = 0,
    ) -> dict[str, Any]:
        if covariance_spectrum_sample_count < 0:
            raise ValueError("covariance spectrum sample count cannot be negative")
        if not self._fitted:
            raise RuntimeError("fit the linear conditional model before scoring")
        prediction = self.predict_mean(batch)
        residual = batch.delta - prediction
        scale = max(
            float(self.covariance_calibration_scale),
            np.finfo(np.float64).tiny,
        )
        whitened = np.linalg.solve(
            self.shared_covariance_cholesky, residual.T).T / np.sqrt(scale)
        quadratic = np.sum(whitened * whitened, axis=1)
        logdet = np.full(
            batch.size,
            self.shared_covariance_logdet
            + self.components * np.log(scale),
        )
        spectrum_count = min(covariance_spectrum_sample_count, batch.size)
        covariance_eigenvalues = (
            np.broadcast_to(
                self.shared_covariance_eigenvalues * scale,
                (spectrum_count, self.components),
            )
            if spectrum_count else None
        )
        standardized = residual / np.sqrt(
            np.diag(self.shared_covariance) * scale)
        constant = np.full(batch.size, self.components * np.log(2.0 * np.pi))
        half_quadratic = 0.5 * quadratic
        half_logdet = 0.5 * logdet
        half_constant = 0.5 * constant
        return {
            "prediction": prediction,
            "residual": residual,
            "standardized_residual": standardized,
            "whitened_residual": whitened,
            "variance_floor_hit": np.zeros_like(residual, dtype=bool),
            "conditional_covariance_eigenvalues": covariance_eigenvalues,
            "mahalanobis_squared": quadratic,
            "logdet_covariance": logdet,
            "normalization_constant": constant,
            "nll_quadratic_term": half_quadratic,
            "nll_logdet_term": half_logdet,
            "nll_constant_term": half_constant,
            "nll_per_transition": (
                half_quadratic + half_logdet + half_constant),
        }

    def calibrate(
        self, batch: TransitionBatch, *, seed: int = 42
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the linear conditional model before calibration")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        self.covariance_calibration_scale = 1.0
        terms = self.score_nll_terms(batch)
        scale = max(
            float(terms["mahalanobis_squared"].mean() / self.components),
            1e-8,
        )
        self.covariance_calibration_scale = scale
        self.calibration_transition_count = int(batch.size)
        self.calibration_diagnostics_ = {
            "covariance_calibration_scale": scale,
            **_gaussian_calibration_summary(
                terms["mahalanobis_squared"] / scale,
                terms["whitened_residual"] / np.sqrt(scale),
                self.components,
                seed=seed,
            ),
        }
        return self.calibration_diagnostics_

    def calibration_diagnostics(
        self, batch: TransitionBatch, *, seed: int = 42
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the linear conditional model before calibration diagnostics")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        terms = self.score_nll_terms(batch)
        return {
            "covariance_calibration_scale": self.covariance_calibration_scale,
            **_gaussian_calibration_summary(
                terms["mahalanobis_squared"],
                terms["whitened_residual"],
                self.components,
                seed=seed,
            ),
        }

    def score_diagnostics(
        self,
        batch: TransitionBatch,
        *,
        terms: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if terms is None:
            terms = self.score_nll_terms(
                batch, covariance_spectrum_sample_count=256)
        elif terms["conditional_covariance_eigenvalues"] is None:
            raise ValueError("score diagnostics require covariance-spectrum score terms")
        eigenvalues = terms["conditional_covariance_eigenvalues"]
        condition = eigenvalues[:, -1] / eigenvalues[:, 0]
        whitened = terms["whitened_residual"]
        return {
            "transition_count": batch.size,
            "output_dimension": self.components,
            "covariance_spectrum_sample_count": len(eigenvalues),
            "covariance_eigenvalue_min": float(eigenvalues.min()),
            "covariance_eigenvalue_quantiles": np.quantile(
                eigenvalues, (0.0, 0.25, 0.5, 0.75, 1.0), axis=0
            ).tolist(),
            "covariance_condition_number_median": float(np.median(condition)),
            "covariance_condition_number_p95": float(np.quantile(condition, 0.95)),
            "variance_floor_applies": False,
            "variance_floor_hit_coordinate_fraction": None,
            "transitions_with_any_variance_floor_hit_fraction": None,
            "whitened_residual_mean": float(whitened.mean()),
            "whitened_residual_std": float(whitened.std()),
            "whitened_residual_abs_quantiles": np.quantile(
                np.abs(whitened), (0.5, 0.9, 0.95, 0.99)
            ).tolist(),
            "mahalanobis_squared_mean": float(
                terms["mahalanobis_squared"].mean()),
            "mahalanobis_squared_per_dimension": float(
                terms["mahalanobis_squared"].mean() / self.components),
        }

    def score_nll(self, batch: TransitionBatch) -> np.ndarray:
        return self.score_nll_terms(batch)["nll_per_transition"]

    def score_energy(
        self,
        batch: TransitionBatch,
        *,
        draws: int = 32,
        seed: int = 42,
        chunk_size: int = 256,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the linear conditional model before scoring")
        if draws < 2 or chunk_size < 1 or batch.size < 1:
            raise ValueError(
                "energy score requires transitions, at least two draws, and positive chunks")
        return _shared_gaussian_energy_score(
            self.predict_mean(batch),
            batch.delta,
            self.shared_covariance_cholesky,
            self.covariance_calibration_scale,
            draws=draws,
            seed=seed,
            chunk_size=chunk_size,
        )


def block_bootstrap_ci(
    values: np.ndarray,
    block_ids: np.ndarray,
    *,
    draws: int = 250,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Bootstrap trial means, not highly overlapping TDE occurrences."""
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(block_ids)
    if values.ndim != 1 or blocks.shape != values.shape:
        raise ValueError("values and block_ids must be one-dimensional and aligned")
    valid = np.isfinite(values) & (blocks >= 0)
    labels = np.unique(blocks[valid])
    if draws <= 0 or len(labels) < 2:
        return None
    block_means = np.asarray([values[valid & (blocks == label)].mean() for label in labels])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(labels), size=(draws, len(labels)))
    samples = block_means[indices].mean(axis=1)
    low, high = np.quantile(samples, (0.025, 0.975))
    return float(low), float(high)


def recording_block_bootstrap_ci(
    values: np.ndarray,
    block_ids: np.ndarray,
    recording_ids: np.ndarray,
    *,
    draws: int = 250,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Hierarchically resample recordings and their trial/time blocks."""
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(block_ids)
    recordings = np.asarray(recording_ids)
    if (
        values.ndim != 1
        or blocks.shape != values.shape
        or recordings.shape != values.shape
    ):
        raise ValueError("values, block IDs, and recording IDs must align")
    valid = np.isfinite(values) & (blocks >= 0) & (recordings >= 0)
    labels = np.unique(recordings[valid])
    if draws <= 0 or not len(labels):
        return None
    if len(labels) == 1:
        return block_bootstrap_ci(
            values[valid], blocks[valid], draws=draws, seed=seed)

    groups = []
    for recording_id in labels:
        selected = valid & (recordings == recording_id)
        _, block_index = np.unique(blocks[selected], return_inverse=True)
        block_counts = np.bincount(block_index)
        block_sums = np.bincount(block_index, weights=values[selected])
        groups.append((block_sums / block_counts, block_counts))

    recording_counts = np.asarray(
        [int(block_counts.sum()) for _, block_counts in groups],
        dtype=np.float64,
    )
    recording_probabilities = recording_counts / recording_counts.sum()
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        sampled_recordings = rng.choice(
            len(groups),
            size=len(groups),
            replace=True,
            p=recording_probabilities,
        )
        sampled_means = []
        for group_index in sampled_recordings:
            block_means, block_counts = groups[int(group_index)]
            block_probabilities = block_counts / block_counts.sum()
            sampled_blocks = rng.choice(
                len(block_means),
                size=len(block_means),
                replace=True,
                p=block_probabilities,
            )
            sampled_means.append(float(block_means[sampled_blocks].mean()))
        samples[draw] = float(np.mean(sampled_means))
    low, high = np.quantile(samples, (0.025, 0.975))
    return float(low), float(high)


def _valid_recording_count(
    values: np.ndarray,
    block_ids: np.ndarray,
    recording_ids: np.ndarray,
) -> int:
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(block_ids)
    recordings = np.asarray(recording_ids)
    if (
        values.ndim != 1
        or blocks.shape != values.shape
        or recordings.shape != values.shape
    ):
        raise ValueError("values, block IDs, and recording IDs must align")
    valid = np.isfinite(values) & (blocks >= 0) & (recordings >= 0)
    return int(len(np.unique(recordings[valid])))


def _recording_scoped_block_ids(
    block_ids: np.ndarray,
    recording_ids: np.ndarray | None,
) -> np.ndarray:
    blocks = np.asarray(block_ids)
    if recording_ids is None:
        return blocks
    recordings = np.asarray(recording_ids)
    if blocks.ndim != 1 or recordings.shape != blocks.shape:
        raise ValueError("block and recording IDs must be one-dimensional and aligned")
    valid = blocks >= 0
    result = np.full(blocks.shape, -1, dtype=np.int64)
    if np.any(valid):
        pairs = np.column_stack((recordings[valid], blocks[valid])).astype(
            np.int64, copy=False)
        _, result[valid] = np.unique(pairs, axis=0, return_inverse=True)
    return result


def summarize_energy_scores(
    values: np.ndarray,
    block_ids: np.ndarray,
    *,
    draws: int,
    seed: int,
    output_dimension: int,
    recording_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(block_ids)
    if output_dimension < 1 or values.ndim != 1 or blocks.shape != values.shape:
        raise ValueError("energy scores and block IDs must align with a positive dimension")
    bootstrap_blocks = _recording_scoped_block_ids(blocks, recording_ids)
    ci = block_bootstrap_ci(values, bootstrap_blocks, draws=draws, seed=seed)
    recording_ci = None
    recording_count = None
    if recording_ids is not None:
        recording_ci = recording_block_bootstrap_ci(
            values, blocks, recording_ids, draws=draws, seed=seed)
        recording_count = _valid_recording_count(
            values, blocks, recording_ids)
    mean = float(values.mean())
    summary = {
        "score": "multivariate_energy_score",
        "aggregate_energy_score": float(values.sum()),
        "mean_energy_score_per_transition": mean,
        "mean_energy_score_per_projected_dimension": mean / output_dimension,
        "output_dimension": int(output_dimension),
        "transition_count": int(len(values)),
        "trial_block_count": int(
            len(np.unique(bootstrap_blocks[bootstrap_blocks >= 0]))),
        "trial_block_bootstrap_95pct_ci_energy_score_per_transition": (
            None if ci is None else [ci[0], ci[1]]
        ),
    }
    if recording_ids is not None:
        summary["recording_count"] = recording_count
        summary[
            "recording_trial_block_bootstrap_95pct_ci_energy_score_per_transition"
        ] = None if recording_ci is None else [recording_ci[0], recording_ci[1]]
    return summary


def summarize_energy_contrast(
    state_only: np.ndarray,
    state_plus_history: np.ndarray,
    batch: TransitionBatch,
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any]:
    state = np.asarray(state_only, dtype=np.float64)
    history = np.asarray(state_plus_history, dtype=np.float64)
    if state.shape != history.shape or state.shape != (batch.size,):
        raise ValueError("energy-score vectors must align with the transition batch")
    difference = state - history
    recording_ids = batch.recording_ids
    bootstrap_blocks = _recording_scoped_block_ids(
        batch.trial_ids, recording_ids)
    ci = block_bootstrap_ci(
        difference, bootstrap_blocks, draws=bootstrap_draws, seed=seed)
    recording_ci = None
    recording_count = None
    if recording_ids is not None:
        recording_ci = recording_block_bootstrap_ci(
            difference, batch.trial_ids, recording_ids,
            draws=bootstrap_draws, seed=seed)
        recording_count = _valid_recording_count(
            difference, batch.trial_ids, recording_ids)
    summary = {
        "score": "multivariate_energy_score",
        "mean_state_only_minus_state_plus_history": float(difference.mean()),
        "trial_block_bootstrap_95pct_ci": (
            None if ci is None else [ci[0], ci[1]]
        ),
        "interpretation": (
            "positive values indicate that adding history lowers the energy score"
        ),
    }
    if recording_ids is not None:
        summary["recording_count"] = recording_count
        summary["recording_trial_block_bootstrap_95pct_ci"] = (
            None if recording_ci is None else [recording_ci[0], recording_ci[1]]
        )
    return summary


def _take_transition_batch(
    batch: TransitionBatch, indices: np.ndarray
) -> TransitionBatch:
    return TransitionBatch(
        current=batch.current[indices],
        delta=batch.delta[indices],
        history=batch.history[indices],
        control_path=batch.control_path[indices],
        tau_s=batch.tau_s[indices],
        start_occurrence_indices=batch.start_occurrence_indices[indices],
        start_frame_indices=batch.start_frame_indices[indices],
        trial_ids=batch.trial_ids[indices],
        recording_ids=(
            None
            if batch.recording_ids is None
            else batch.recording_ids[indices]
        ),
        lag_frames=batch.lag_frames,
        embed_width=batch.embed_width,
    )


def subset_training_batch_by_trial_blocks(
    batch: TransitionBatch,
    fraction: float,
    *,
    seed: int,
) -> tuple[TransitionBatch, dict[str, Any]]:
    """Select deterministic whole trial blocks independently per recording."""
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("training subset fraction must be in (0, 1]")
    if batch.recording_ids is None:
        recording_ids = np.zeros(batch.size, dtype=np.int64)
    else:
        recording_ids = np.asarray(batch.recording_ids, dtype=np.int64)
    trial_ids = np.asarray(batch.trial_ids, dtype=np.int64)
    if recording_ids.shape != (batch.size,) or trial_ids.shape != (batch.size,):
        raise ValueError("recording and trial IDs must align with the batch")
    if fraction < 1.0 and (
        np.any(recording_ids < 0) or np.any(trial_ids < 0)
    ):
        raise ValueError(
            "partial training subsets require recording and trial IDs on every transition"
        )
    if fraction == 1.0:
        selected = batch
        selected_indices = np.arange(batch.size)
        block_selection = {}
        for recording_id in np.unique(recording_ids[recording_ids >= 0]):
            labels = np.unique(
                trial_ids[(recording_ids == recording_id) & (trial_ids >= 0)])
            block_selection[str(int(recording_id))] = {
                "available_block_count": int(len(labels)),
                "selected_block_ids": list(map(int, labels)),
            }
    else:
        rng = np.random.default_rng(seed)
        keep = np.zeros(batch.size, dtype=bool)
        block_selection = {}
        for recording_id in np.unique(recording_ids):
            recording_mask = recording_ids == recording_id
            labels = np.unique(trial_ids[recording_mask])
            if not len(labels):
                raise ValueError(
                    f"recording {int(recording_id)} has no labeled training blocks")
            selected_count = min(
                len(labels), max(1, int(np.ceil(fraction * len(labels)))))
            selected_labels = np.sort(
                rng.choice(labels, size=selected_count, replace=False))
            keep |= recording_mask & np.isin(trial_ids, selected_labels)
            block_selection[str(int(recording_id))] = {
                "available_block_count": int(len(labels)),
                "selected_block_ids": list(map(int, selected_labels)),
            }
        selected_indices = np.flatnonzero(keep)
        if not len(selected_indices):
            raise ValueError("training subset selected no transition blocks")
        selected = _take_transition_batch(batch, selected_indices)
    metadata = {
        "requested_fraction": float(fraction),
        "available_transition_count": int(batch.size),
        "selected_transition_count": int(len(selected_indices)),
        "block_selection_by_recording": block_selection,
    }
    return selected, metadata


def cross_fitted_mean_probe(
    batch: TransitionBatch,
    *,
    n_features: int,
    ridge: float,
    seed: int = 42,
    max_folds: int = 5,
    bootstrap_draws: int = 250,
) -> dict[str, Any]:
    """Compare predictors on held-out chronological blocks with raw-context embargo."""
    if n_features < 4 or ridge <= 0 or max_folds < 2 or bootstrap_draws < 0:
        raise ValueError("invalid cross-fitted mean-probe settings")
    if batch.size < 2:
        return {"status": "unavailable", "reason": "too_few_transitions"}
    recording_ids = getattr(batch, "recording_ids", None)
    if recording_ids is None:
        recording_ids = np.zeros(batch.size, dtype=np.int64)
    else:
        recording_ids = np.asarray(recording_ids, dtype=np.int64)
    if recording_ids.shape != (batch.size,):
        raise ValueError("recording IDs must align with the transition batch")
    fold_indices = []
    fold_recording_ids = []
    bootstrap_block_ids = np.full(batch.size, -1, dtype=np.int64)
    next_block_id = 0
    for recording_id in np.unique(recording_ids):
        recording_indices = np.flatnonzero(recording_ids == recording_id)
        ordered_indices = recording_indices[
            np.argsort(batch.start_frame_indices[recording_indices], kind="stable")
        ]
        fold_count = min(max_folds, len(ordered_indices))
        chunks = (
            [ordered_indices]
            if fold_count < 2
            else [chunk for chunk in np.array_split(ordered_indices, fold_count) if len(chunk)]
        )
        for chunk in chunks:
            fold_indices.append(chunk)
            fold_recording_ids.append(recording_id)
            bootstrap_block_ids[chunk] = next_block_id
            next_block_id += 1
    if len(fold_indices) < 2:
        return {"status": "unavailable", "reason": "too_few_independent_time_blocks"}

    split_strategy = "contiguous_recording_time_blocks_with_context_embargo"

    state_mse = np.full(batch.size, np.nan)
    history_mse = np.full(batch.size, np.nan)
    state_huber = np.full(batch.size, np.nan)
    history_huber = np.full(batch.size, np.nan)
    state_squared_by_dimension = np.full_like(batch.delta, np.nan, dtype=np.float64)
    history_squared_by_dimension = np.full_like(batch.delta, np.nan, dtype=np.float64)
    state_huber_by_dimension = np.full_like(batch.delta, np.nan, dtype=np.float64)
    history_huber_by_dimension = np.full_like(batch.delta, np.nan, dtype=np.float64)
    fold_assignments = np.full(batch.size, -1, dtype=np.int64)
    fold_train_counts = []
    fold_test_counts = []
    huber_deltas = []
    excluded_transition_count = 0
    context_guard = (
        batch.embed_width - 1
        + (batch.history.shape[1] + 1) * batch.lag_frames
    )
    frame_indices = np.asarray(batch.start_frame_indices, dtype=np.int64)

    for fold_index, (recording_id, test_indices) in enumerate(
        zip(fold_recording_ids, fold_indices)
    ):
        test_mask = np.zeros(batch.size, dtype=bool)
        test_mask[test_indices] = True
        train_mask = ~test_mask
        test_frames = frame_indices[test_indices]
        lo = int(test_frames.min()) - context_guard
        hi = int(test_frames.max()) + context_guard
        embargo = (
            (recording_ids == recording_id)
            & (frame_indices >= lo)
            & (frame_indices <= hi)
        )
        train_mask[embargo] = False
        fold_assignments[test_indices] = fold_index
        train_indices = np.flatnonzero(train_mask)
        excluded_transition_count += int(
            np.count_nonzero(~test_mask & ~train_mask))
        if len(train_indices) < n_features:
            return {
                "status": "unavailable",
                "reason": "too_few_training_transitions_in_crossfit_fold",
                "fold_count": len(fold_indices),
                "minimum_training_transition_count": int(len(train_indices)),
                "required_training_transition_count": int(n_features),
            }
        train = _take_transition_batch(batch, train_indices)
        heldout = _take_transition_batch(batch, test_indices)
        fold_train_counts.append(int(train.size))
        fold_test_counts.append(int(heldout.size))
        huber_delta = np.maximum(
            1.345 * np.std(train.delta, axis=0), 1e-8)
        huber_deltas.append(huber_delta.tolist())
        for include_history in (False, True):
            model = StateConditionalGaussian(
                n_features=n_features,
                ridge=ridge,
                seed=seed + 1009 * fold_index,
                include_history=include_history,
                covariance_mode="shared_shrinkage",
            ).fit(train)
            residual = heldout.delta - model.predict_mean(heldout)
            squared = residual * residual
            absolute = np.abs(residual)
            delta = huber_delta[None, :]
            huber = np.where(
                absolute <= delta,
                0.5 * squared,
                delta * (absolute - 0.5 * delta),
            )
            if include_history:
                history_squared_by_dimension[test_indices] = squared
                history_huber_by_dimension[test_indices] = huber
                history_mse[test_indices] = squared.mean(axis=1)
                history_huber[test_indices] = huber.mean(axis=1)
            else:
                state_squared_by_dimension[test_indices] = squared
                state_huber_by_dimension[test_indices] = huber
                state_mse[test_indices] = squared.mean(axis=1)
                state_huber[test_indices] = huber.mean(axis=1)
    valid = np.isfinite(state_mse) & np.isfinite(history_mse)
    if not np.all(valid):
        return {
            "status": "unavailable",
            "reason": "crossfit_did_not_score_every_transition",
            "scored_transition_count": int(np.count_nonzero(valid)),
            "transition_count": int(batch.size),
        }

    def loss_summary(mse, huber, squared_by_dimension, huber_by_dimension):
        return {
            "mean_squared_error_per_transition": float(mse.mean()),
            "mean_squared_error_by_projected_dimension": (
                squared_by_dimension.mean(axis=0).tolist()),
            "mean_huber_loss_per_transition": float(huber.mean()),
            "mean_huber_loss_by_projected_dimension": (
                huber_by_dimension.mean(axis=0).tolist()),
        }

    mse_difference = state_mse - history_mse
    huber_difference = state_huber - history_huber
    mse_ci = block_bootstrap_ci(
        mse_difference, bootstrap_block_ids,
        draws=bootstrap_draws, seed=seed + 2003)
    huber_ci = block_bootstrap_ci(
        huber_difference, bootstrap_block_ids,
        draws=bootstrap_draws, seed=seed + 3001)
    recording_mse_ci = recording_block_bootstrap_ci(
        mse_difference, bootstrap_block_ids, recording_ids,
        draws=bootstrap_draws, seed=seed + 2003)
    recording_huber_ci = recording_block_bootstrap_ci(
        huber_difference, bootstrap_block_ids, recording_ids,
        draws=bootstrap_draws, seed=seed + 3001)
    return {
        "status": "scored",
        "split_strategy": split_strategy,
        "fold_count": len(fold_indices),
        "recording_count": int(len(np.unique(recording_ids))),
        "recording_id_by_fold": list(map(int, fold_recording_ids)),
        "training_transition_counts_by_fold": fold_train_counts,
        "heldout_transition_counts_by_fold": fold_test_counts,
        "context_embargo_frames": int(context_guard),
        "embargoed_transition_count": excluded_transition_count,
        "scored_transition_count": int(batch.size),
        "bootstrap_block_count": int(
            len(np.unique(bootstrap_block_ids[bootstrap_block_ids >= 0]))),
        "huber_delta_by_fold_and_state": huber_deltas,
        "state_only": loss_summary(
            state_mse, state_huber,
            state_squared_by_dimension, state_huber_by_dimension),
        "state_plus_history": loss_summary(
            history_mse, history_huber,
            history_squared_by_dimension, history_huber_by_dimension),
        "state_minus_history_mean_squared_error": float(mse_difference.mean()),
        "state_minus_history_mean_squared_error_block_bootstrap_95pct_ci": (
            None if mse_ci is None else [mse_ci[0], mse_ci[1]]),
        "state_minus_history_mean_squared_error_recording_trial_block_bootstrap_95pct_ci": (
            None if recording_mse_ci is None
            else [recording_mse_ci[0], recording_mse_ci[1]]),
        "state_minus_history_mean_huber_loss": float(huber_difference.mean()),
        "state_minus_history_mean_huber_loss_block_bootstrap_95pct_ci": (
            None if huber_ci is None else [huber_ci[0], huber_ci[1]]),
        "state_minus_history_mean_huber_loss_recording_trial_block_bootstrap_95pct_ci": (
            None if recording_huber_ci is None
            else [recording_huber_ci[0], recording_huber_ci[1]]),
        "interpretation": (
            "positive state-minus-history loss indicates that history improves "
            "the cross-fitted mean prediction"
        ),
    }


def summarize_scores(
    values: np.ndarray,
    block_ids: np.ndarray,
    *,
    draws: int,
    seed: int,
    output_dimension: int = 1,
    recording_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(block_ids)
    if output_dimension < 1:
        raise ValueError("output dimension must be positive")
    if values.ndim != 1 or blocks.shape != values.shape:
        raise ValueError("values and block_ids must be one-dimensional and aligned")
    bootstrap_blocks = _recording_scoped_block_ids(blocks, recording_ids)
    ci = block_bootstrap_ci(
        values, bootstrap_blocks, draws=draws, seed=seed)
    recording_ci = None
    recording_count = None
    if recording_ids is not None:
        recording_ci = recording_block_bootstrap_ci(
            values, blocks, recording_ids, draws=draws, seed=seed)
        recording_count = _valid_recording_count(
            values, blocks, recording_ids)
    mean = float(values.mean())
    summary = {
        "aggregate_total_nats": float(values.sum()),
        "mean_nats_per_transition": mean,
        "mean_nats_per_projected_dimension": mean / output_dimension,
        "output_dimension": int(output_dimension),
        "transition_count": int(len(values)),
        "trial_block_count": int(
            len(np.unique(bootstrap_blocks[bootstrap_blocks >= 0]))),
        "trial_block_bootstrap_95pct_ci_nats_per_transition": (
            None if ci is None else [ci[0], ci[1]]
        ),
        "trial_block_bootstrap_95pct_ci_nats_per_projected_dimension": (
            None if ci is None else [ci[0] / output_dimension, ci[1] / output_dimension]
        ),
    }
    if recording_ids is not None:
        summary["recording_count"] = recording_count
        summary["recording_trial_block_bootstrap_95pct_ci_nats_per_transition"] = (
            None if recording_ci is None else [recording_ci[0], recording_ci[1]]
        )
        summary[
            "recording_trial_block_bootstrap_95pct_ci_nats_per_projected_dimension"
        ] = (
            None
            if recording_ci is None
            else [
                recording_ci[0] / output_dimension,
                recording_ci[1] / output_dimension,
            ]
        )
    return summary


def summarize_nll_terms(
    terms: dict[str, Any], output_dimension: int
) -> dict[str, Any]:
    if output_dimension < 1:
        raise ValueError("output dimension must be positive")
    contributions = {
        "mahalanobis_quadratic": np.asarray(terms["nll_quadratic_term"]),
        "covariance_logdet": np.asarray(terms["nll_logdet_term"]),
        "normalization_constant": np.asarray(terms["nll_constant_term"]),
    }
    total = np.asarray(terms["nll_per_transition"], dtype=np.float64)
    return {
        "aggregate_total_nats": float(total.sum()),
        "mean_nats_per_transition": float(total.mean()),
        "mean_nats_per_projected_dimension": float(total.mean() / output_dimension),
        "output_dimension": int(output_dimension),
        "transition_count": int(len(total)),
        "mean_mahalanobis_squared": float(
            np.asarray(terms["mahalanobis_squared"]).mean()),
        "mean_logdet_covariance": float(
            np.asarray(terms["logdet_covariance"]).mean()),
        "mean_component_nats_per_transition": {
            name: float(values.mean()) for name, values in contributions.items()
        },
        "aggregate_component_nats": {
            name: float(values.sum()) for name, values in contributions.items()
        },
    }


def summarize_nll_term_contrast(
    left: dict[str, Any],
    right: dict[str, Any],
    output_dimension: int,
) -> dict[str, Any]:
    keys = (
        "mahalanobis_squared",
        "logdet_covariance",
        "normalization_constant",
        "nll_quadratic_term",
        "nll_logdet_term",
        "nll_constant_term",
        "nll_per_transition",
    )
    if any(np.shape(left[key]) != np.shape(right[key]) for key in keys):
        raise ValueError("NLL component contrasts require matched score transitions")
    return summarize_nll_terms(
        {key: np.asarray(left[key]) - np.asarray(right[key]) for key in keys},
        output_dimension,
    )


def support_overlap(
    source_train: TransitionBatch,
    target_test: TransitionBatch,
) -> dict[str, dict[str, Any]]:
    """Compare supports after thinning transitions beyond shared raw context."""
    stride = max(
        source_train.embed_width + source_train.lag_frames,
        target_test.embed_width + target_test.lag_frames,
    )
    source_slice = slice(None, None, stride)
    target_slice = slice(None, None, stride)
    result: dict[str, dict[str, Any]] = {}
    groups = (
        ("state", source_train.current, target_test.current),
        ("control_path", source_train.control_path, target_test.control_path),
        (
            "joint_state_control",
            np.concatenate((source_train.current, source_train.control_path), axis=1),
            np.concatenate((target_test.current, target_test.control_path), axis=1),
        ),
    )
    for label, source_all, target_all in groups:
        source = source_all[source_slice]
        target = target_all[target_slice]
        if len(source) < 2 or len(target) < 1:
            result[label] = {
                "status": "insufficient_nonoverlapping_support_samples",
                "source_support_sample_count": int(len(source)),
                "target_support_sample_count": int(len(target)),
                "support_subsample_stride_frames": int(stride),
            }
            continue
        center = source.mean(axis=0)
        scale = source.std(axis=0)
        scale[scale < 1e-8] = 1.0
        source_scaled = (source - center) / scale
        target_scaled = (target - center) / scale
        tree = cKDTree(source_scaled)
        source_distances = tree.query(source_scaled, k=2)[0]
        source_reference = source_distances[:, 1]
        target_distances = tree.query(target_scaled, k=1)[0]
        reference95 = float(np.quantile(source_reference, 0.95))
        result[label] = {
            "status": "scored",
            "source_support_sample_count": int(len(source)),
            "target_support_sample_count": int(len(target)),
            "support_subsample_stride_frames": int(stride),
            "source_leave_one_out_nn_median": float(np.median(source_reference)),
            "source_leave_one_out_nn_p95": reference95,
            "target_nn_median": float(np.median(target_distances)),
            "target_nn_p95": float(np.quantile(target_distances, 0.95)),
            "target_within_source_p95_fraction": float(np.mean(target_distances <= reference95)),
        }
    return result


def summarize_transfer_cell(
    source_model: StateConditionalGaussian,
    source_train: TransitionBatch,
    target_test: TransitionBatch,
    *,
    bootstrap_draws: int = 250,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    terms = source_model.score_nll_terms(
        target_test, covariance_spectrum_sample_count=256)
    scores = terms["nll_per_transition"]
    output_dimension = int(target_test.delta.shape[1])
    summary = summarize_scores(
        scores,
        target_test.trial_ids,
        draws=bootstrap_draws,
        seed=seed,
        output_dimension=output_dimension,
        recording_ids=target_test.recording_ids,
    )
    summary["nll_decomposition"] = summarize_nll_terms(terms, output_dimension)
    summary["score_diagnostics"] = source_model.score_diagnostics(
        target_test, terms=terms)
    summary["support_overlap"] = support_overlap(source_train, target_test)
    summary["actual_tau_s_source"] = float(source_train.tau_s[0])
    summary["actual_tau_s_target"] = float(target_test.tau_s[0])
    return summary, scores

def summarize_transfer_contrast(
    cross_scores: np.ndarray,
    within_scores: np.ndarray,
    target_test: TransitionBatch,
    *,
    bootstrap_draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    if cross_scores.shape != within_scores.shape or len(cross_scores) != target_test.size:
        raise ValueError("cross/within scores must use identical target transitions")
    gap = cross_scores - within_scores
    summary = summarize_scores(
        gap,
        target_test.trial_ids,
        draws=bootstrap_draws,
        seed=seed,
        output_dimension=int(target_test.delta.shape[1]),
        recording_ids=target_test.recording_ids,
    )
    summary["definition"] = "cross-operator NLL minus within-operator NLL on the same target transitions"
    summary["interpretation"] = "positive means the transferred operator has higher held-out NLL"
    return summary


def summarize_history_contrast(
    state_scores: np.ndarray,
    history_scores: np.ndarray,
    target_test: TransitionBatch,
    *,
    bootstrap_draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    if state_scores.shape != history_scores.shape or len(state_scores) != target_test.size:
        raise ValueError("state/history scores must use identical target transitions")
    gain = state_scores - history_scores
    summary = summarize_scores(
        gain,
        target_test.trial_ids,
        draws=bootstrap_draws,
        seed=seed,
        output_dimension=int(target_test.delta.shape[1]),
        recording_ids=target_test.recording_ids,
    )
    summary["definition"] = "state-only NLL minus state-plus-history NLL"
    summary["interpretation"] = "positive means history lowers held-out conditional NLL"
    return summary


def assess_closure_stability(
    scores_by_target: dict[str, dict[str, Sequence[dict[str, Any]]]],
    axis_values: dict[str, Sequence[Any]],
    *,
    expected_configuration_count: int,
) -> dict[str, Any]:
    """Apply a per-target sign-and-uncertainty gate to paired closure scores."""
    if expected_configuration_count < 1:
        raise ValueError("expected configuration count must be positive")
    required_axes = (
        "feature_counts",
        "ridge_values",
        "random_seeds",
        "variance_floor_scales",
        "training_subset_hashes",
    )
    axis_counts = {
        axis: len(set(axis_values.get(axis, ())))
        for axis in required_axes
    }
    grid_complete = all(count >= 2 for count in axis_counts.values())
    per_target = {}
    all_runs_complete = True
    any_unstable = False
    all_stable = bool(scores_by_target)
    for target, metrics in sorted(scores_by_target.items()):
        per_metric = {}
        metric_statuses = []
        for metric_name in ("nll", "energy"):
            samples = list(metrics.get(metric_name, ()))
            means = [
                float(sample["mean"])
                for sample in samples
                if sample.get("mean") is not None
                and np.isfinite(sample["mean"])
            ]
            all_runs_complete &= (
                len(samples) == expected_configuration_count
                and len(means) == expected_configuration_count
            )
            signs = [
                "positive" if mean > 0 else "negative" if mean < 0 else "zero"
                for mean in means
            ]
            sign_set = set(signs)
            sign_stable = (
                len(means) == expected_configuration_count
                and len(sign_set) == 1
                and signs[0] != "zero"
            )
            direction = signs[0] if sign_stable else (
                "mixed" if len(sign_set) > 1 else
                signs[0] if signs else "unavailable"
            )
            intervals = []
            for sample in samples:
                interval = sample.get("ci")
                if (
                    isinstance(interval, (list, tuple))
                    and len(interval) == 2
                    and np.isfinite(interval[0])
                    and np.isfinite(interval[1])
                    and interval[0] <= interval[1]
                ):
                    intervals.append((float(interval[0]), float(interval[1])))
            intervals_exclude_zero = (
                sign_stable
                and len(intervals) == expected_configuration_count
                and all(
                    low > 0.0 if direction == "positive" else high < 0.0
                    for low, high in intervals
                )
            )
            if len(sign_set) > 1 or "zero" in sign_set:
                status = "unstable"
            elif len(samples) != expected_configuration_count or len(means) != len(samples):
                status = "incomplete_runs"
            elif not intervals_exclude_zero:
                status = "inconclusive"
            else:
                status = "stable"
            metric_statuses.append(status)
            any_unstable |= status == "unstable"
            all_stable &= status == "stable"
            per_metric[metric_name] = {
                "status": status,
                "configuration_count": len(samples),
                "direction": direction,
                "mean_range": (
                    [min(means), max(means)] if means else None
                ),
                "signs": signs,
                "interval_count": len(intervals),
                "intervals_exclude_zero_in_same_direction": (
                    bool(intervals_exclude_zero)
                ),
            }
        if "unstable" in metric_statuses:
            target_status = "unstable"
        elif "incomplete_runs" in metric_statuses:
            target_status = "incomplete_runs"
        elif all(status == "stable" for status in metric_statuses):
            target_status = "stable"
        else:
            target_status = "inconclusive"
        per_target[target] = {
            "status": target_status,
            "metrics": per_metric,
        }

    if not grid_complete:
        status = "incomplete_grid"
    elif not all_runs_complete:
        status = "incomplete_runs"
    elif any_unstable:
        status = "unstable"
    elif all_stable:
        status = "pass"
    else:
        status = "inconclusive"
    return {
        "status": status,
        "scope": "per-target closure stability on one fixed projection and test split",
        "required_axes": list(required_axes),
        "unique_axis_value_counts": axis_counts,
        "grid_complete": grid_complete,
        "expected_configuration_count": int(expected_configuration_count),
        "cross_target_sign_agreement_required": False,
        "per_target": per_target,
    }

def summarize_full_factorial_effects(
    configurations: Sequence[dict[str, Any]],
    outcome_values: Sequence[float],
    factor_names: Sequence[str],
) -> dict[str, Any]:
    """Return saturated orthogonal contrasts for a complete two-level design."""
    names = tuple(factor_names)
    values = np.asarray(outcome_values, dtype=np.float64)
    if (
        not names
        or len(set(names)) != len(names)
        or len(configurations) != len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("factorial inputs must be unique, finite, and row-aligned")
    try:
        levels = {
            name: sorted({configuration[name] for configuration in configurations})
            for name in names
        }
    except KeyError as error:
        raise ValueError(
            f"factorial configuration is missing {error.args[0]!r}") from error
    expected_count = 2 ** len(names)
    if len(configurations) != expected_count or any(
        len(levels[name]) != 2 for name in names
    ):
        return {
            "status": "incomplete_two_level_full_factorial",
            "configuration_count": len(configurations),
            "expected_configuration_count": expected_count,
            "factor_levels": levels,
        }
    expected_rows = {
        tuple(levels[name][bit] for name, bit in zip(names, bits))
        for bits in product((0, 1), repeat=len(names))
    }
    observed_rows = [
        tuple(configuration[name] for name in names)
        for configuration in configurations
    ]
    if len(set(observed_rows)) != expected_count or set(observed_rows) != expected_rows:
        return {
            "status": "incomplete_two_level_full_factorial",
            "configuration_count": len(configurations),
            "expected_configuration_count": expected_count,
            "factor_levels": levels,
        }

    coded = np.column_stack([
        np.where(
            np.asarray([row[name] for row in configurations]) == levels[name][0],
            -1.0,
            1.0,
        )
        for name in names
    ])
    mean = float(values.mean())
    total_sum_squares = float(np.sum((values - mean) ** 2))
    terms = []
    for mask in range(1, 2 ** len(names)):
        indices = [
            index for index in range(len(names))
            if mask & (1 << index)
        ]
        product_code = np.prod(coded[:, indices], axis=1)
        coefficient = float(np.mean(values * product_code))
        sum_squares = float(len(values) * coefficient * coefficient)
        terms.append({
            "factors": [names[index] for index in indices],
            "order": len(indices),
            "orthogonal_contrast": 2.0 * coefficient,
            "sum_squares": sum_squares,
            "fraction_of_observed_factorial_sum_squares": (
                sum_squares / total_sum_squares
                if total_sum_squares > 0.0 else None
            ),
        })
    terms.sort(
        key=lambda term: (-term["sum_squares"], term["factors"]))
    return {
        "status": "complete_saturated_design",
        "configuration_count": len(configurations),
        "expected_configuration_count": expected_count,
        "factor_levels": levels,
        "grand_mean": mean,
        "total_sum_squares": total_sum_squares,
        "residual_degrees_of_freedom": 0,
        "inferential_tests_performed": False,
        "configuration_rows_are_independent_biological_replicates": False,
        "interpretation": (
            "descriptive orthogonal contrasts over repeated fits on shared "
            "held-out transitions; no residual error degrees of freedom"
        ),
        "effects": terms,
    }

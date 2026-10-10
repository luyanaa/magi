"""Finite-sample Gaussian VAR(1) null for G3 controls.

This is a first-order Gaussian channel null for matched finite-sample controls,
not a biological generative model.  The fitted object stores parameters and
numerical-stabilization metadata only; it never stores the training samples.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


_FLOAT_EPS = np.finfo(float).eps


def _finite_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _condition_covariance(
    covariance: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Symmetrize and make a covariance strictly positive definite.

    The returned metadata is (conditioned covariance, minimum eigenvalue before
    conditioning, eigenvalue floor).  The floor is deliberately recorded by
    the caller so that a null realization cannot silently hide regularization.
    """
    symmetric = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    floor = max(1e-12 * scale, 32.0 * _FLOAT_EPS * scale)
    conditioned_values = np.maximum(eigenvalues, floor)
    conditioned = (eigenvectors * conditioned_values) @ eigenvectors.T
    return 0.5 * (conditioned + conditioned.T), float(eigenvalues.min()), float(floor)


def _spectral_radius(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def fit_gaussian_var1(
    calcium: np.ndarray,
    stimulus: np.ndarray,
    *,
    ridge: float = 1e-6,
    stability_radius: float = 0.98,
    trial_intervals: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Fit a centered affine Gaussian VAR(1) from a training prefix.

    Parameters
    ----------
    calcium:
        Raw or preprocessed calcium with shape ``(channels, frames)``.  The
        supplied array is the complete training prefix used by this fit.
    stimulus:
        One finite scalar exogenous stimulus per frame, shape ``(frames,)``.
        Stimulus values are centered for fitting and the resulting raw-space
        affine intercept is returned explicitly.
    ridge:
        Non-negative Tikhonov penalty on the centered lag and stimulus design.
    stability_radius:
        Strictly positive target below one.  If the fitted transition exceeds
        it, all transition entries are scaled by one common shrink factor.
    trial_intervals:
        Optional sorted, non-overlapping half-open training-trial frame ranges.
        Transitions crossing interval edges are excluded; omitted intervals
        default to one continuous training sequence.

    Returns
    -------
    dict[str, Any]
        A parameter-only specification.  Its raw-space conditional mean is
        ``intercept + transition_matrix @ calcium_prev +
        stimulus_coefficient * stimulus_now``.  ``stationary_covariance`` is
        the centered state covariance solving the discrete Lyapunov equation
        with exogenous stimulus held at its centered mean.
    """
    observations = _finite_array(calcium, "calcium")
    exogenous = _finite_array(stimulus, "stimulus")
    if observations.ndim != 2:
        raise ValueError(
            f"calcium must have shape (channels, frames); got {observations.shape}"
        )
    channels, frames = observations.shape
    if channels < 1 or frames < 2:
        raise ValueError("calcium must have at least one channel and two frames")
    if exogenous.ndim != 1 or exogenous.shape[0] != frames:
        raise ValueError("stimulus must have shape (frames,)")
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError("ridge must be finite and non-negative")
    if (not np.isfinite(stability_radius)
            or stability_radius <= 0.0
            or stability_radius >= 1.0):
        raise ValueError("stability_radius must be finite and strictly between 0 and 1")
    if trial_intervals is None:
        intervals = [(0, frames)]
    else:
        intervals = []
        previous_hi = 0
        for raw_interval in trial_intervals:
            bounds = np.asarray(raw_interval)
            if bounds.shape != (2,):
                raise ValueError("trial_intervals must contain (lo, hi) pairs")
            lo, hi = int(bounds[0]), int(bounds[1])
            if (float(bounds[0]) != lo or float(bounds[1]) != hi
                    or lo < previous_hi or hi <= lo or hi > frames):
                raise ValueError("trial intervals must be sorted valid half-open frame ranges")
            intervals.append((lo, hi))
            previous_hi = hi
        if not intervals:
            raise ValueError("trial_intervals must contain at least one training trial")
    transition_indices = [
        np.arange(lo + 1, hi, dtype=np.int64)
        for lo, hi in intervals if hi - lo > 1
    ]
    current_indices = (
        np.concatenate(transition_indices) if transition_indices
        else np.empty(0, dtype=np.int64))
    if current_indices.size == 0:
        raise ValueError("training trials must contain at least one transition")

    mean = observations.mean(axis=1)
    stimulus_mean = float(exogenous.mean())
    centered = observations - mean[:, None]
    centered_stimulus = exogenous - stimulus_mean

    # Rows are transitions t-1 -> t inside the supplied training trials.
    # Regressors have no free intercept because both arrays are centered.
    previous_indices = current_indices - 1
    design = np.column_stack((
        centered[:, previous_indices].T, centered_stimulus[current_indices]))
    normal = design.T @ design
    targets = centered[:, current_indices].T
    if ridge:
        normal = normal + float(ridge) * np.eye(normal.shape[0])
        coefficients = np.linalg.solve(normal, design.T @ targets)
    else:
        coefficients, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)

    transition_unstabilized = coefficients[:channels, :].T
    stimulus_coefficient = coefficients[channels, :].copy()
    residuals = targets - design @ coefficients
    innovation_raw = (residuals.T @ residuals) / float(len(current_indices))
    innovation_covariance, innovation_min_eigenvalue, innovation_floor = (
        _condition_covariance(innovation_raw)
    )

    pre_radius = _spectral_radius(transition_unstabilized)
    if pre_radius > stability_radius:
        shrink_factor = float(stability_radius / pre_radius)
    else:
        shrink_factor = 1.0
    transition = transition_unstabilized * shrink_factor
    post_radius = _spectral_radius(transition)
    intercept = (
        mean
        - transition @ mean
        - stimulus_coefficient * stimulus_mean
    )

    # P = A P A^T + Q, solved directly in column-major vectorization.  A has
    # already been stabilized, so the Kronecker system is nonsingular.
    identity = np.eye(channels * channels)
    lyapunov = identity - np.kron(transition, transition)
    stationary_raw = np.linalg.solve(
        lyapunov, innovation_covariance.reshape(-1, order="F")
    ).reshape((channels, channels), order="F")
    stationary_covariance, stationary_min_eigenvalue, stationary_floor = (
        _condition_covariance(stationary_raw)
    )

    return {
        "mean": mean,
        "transition_matrix": transition,
        "stimulus_coefficient": stimulus_coefficient,
        "stimulus_mean": stimulus_mean,
        "intercept": intercept,
        "innovation_covariance": innovation_covariance,
        "stationary_covariance": stationary_covariance,
        "pre_stabilization_spectral_radius": pre_radius,
        "post_stabilization_spectral_radius": post_radius,
        "stability_radius": float(stability_radius),
        "stability_shrink_factor": shrink_factor,
        "fit_count": int(len(current_indices)),
        "fit_trial_count": int(len(intervals)),
        "ridge": float(ridge),
        "innovation_min_eigenvalue_before_floor": innovation_min_eigenvalue,
        "innovation_eigenvalue_floor": innovation_floor,
        "stationary_min_eigenvalue_before_floor": stationary_min_eigenvalue,
        "stationary_eigenvalue_floor": stationary_floor,
        "equation_semantics": {
            "raw_conditional_mean": (
                "intercept + transition_matrix @ calcium_{t-1} "
                "+ stimulus_coefficient * stimulus_t"
            ),
            "centered_conditional_mean": (
                "mean + transition_matrix @ (calcium_{t-1} - mean) "
                "+ stimulus_coefficient * (stimulus_t - stimulus_mean)"
            ),
            "innovation": (
                "independent zero-mean Gaussian innovation with covariance "
                "innovation_covariance"
            ),
            "stationary_covariance": (
                "centered state covariance solving P = A P A.T + Q with "
                "centered exogenous stimulus held at zero"
            ),
            "null_scope": (
                "first-order Gaussian channel null, not a biological generative model"
            ),
        },
    }


def _spec_arrays(spec: Mapping[str, Any]) -> tuple[np.ndarray, ...]:
    try:
        mean = _finite_array(spec["mean"], "spec['mean']")
        transition = _finite_array(
            spec["transition_matrix"], "spec['transition_matrix']"
        )
        stimulus_coefficient = _finite_array(
            spec["stimulus_coefficient"], "spec['stimulus_coefficient']"
        )
        intercept = _finite_array(spec["intercept"], "spec['intercept']")
        innovation = _finite_array(
            spec["innovation_covariance"], "spec['innovation_covariance']"
        )
        stationary = _finite_array(
            spec["stationary_covariance"], "spec['stationary_covariance']"
        )
    except KeyError as error:
        raise ValueError(f"spec is missing required key {error.args[0]!r}") from error
    if mean.ndim != 1:
        raise ValueError("spec['mean'] must be one-dimensional")
    channels = mean.shape[0]
    if (
        transition.shape != (channels, channels)
        or stimulus_coefficient.shape != (channels,)
        or intercept.shape != (channels,)
        or innovation.shape != (channels, channels)
        or stationary.shape != (channels, channels)
    ):
        raise ValueError("spec arrays have inconsistent channel dimensions")
    return mean, transition, stimulus_coefficient, intercept, innovation, stationary


def projected_var1_covariances(
    spec: Mapping[str, Any],
    projection: np.ndarray,
    embed_width: int,
    lags: Sequence[int],
) -> dict[int, np.ndarray]:
    """Analytic covariances after applying a frozen linear delay projection.

    The raw Gaussian VAR(1) is stationary with its exogenous stimulus held at
    the centered mean. `projection` has the same delay-major row layout as
    `project_delay_windows`: `(embed_width * channels, components)`.
    """
    _, transition, _, _, _, stationary = _spec_arrays(spec)
    weights = _finite_array(projection, "projection")
    if weights.ndim != 2 or weights.shape[0] != int(embed_width) * len(transition):
        raise ValueError("projection rows must equal embed_width * raw channels")
    if int(embed_width) < 1 or int(embed_width) != embed_width:
        raise ValueError("embed_width must be a positive integer")
    requested = [int(lag) for lag in lags]
    if not requested or any(lag < 0 for lag in requested):
        raise ValueError("lags must contain non-negative integers")
    if any(float(lag) != original for lag, original in zip(requested, lags)):
        raise ValueError("lags must contain integers")

    delay_weights = weights.reshape(int(embed_width), len(transition), -1)
    powers = [np.eye(len(transition))]
    for _ in range(max(requested) + int(embed_width)):
        powers.append(powers[-1] @ transition)
    raw_covariances = [power @ stationary for power in powers]
    result = {}
    for lag in requested:
        covariance = np.zeros((weights.shape[1], weights.shape[1]), dtype=np.float64)
        for future_delay in range(int(embed_width)):
            for present_delay in range(int(embed_width)):
                offset = lag + future_delay - present_delay
                raw_covariance = (raw_covariances[offset] if offset >= 0
                                  else raw_covariances[-offset].T)
                covariance += (delay_weights[future_delay].T
                               @ raw_covariance
                               @ delay_weights[present_delay])
        result[lag] = covariance
    return result


def simulate_gaussian_var1(
    spec: Mapping[str, Any],
    stimulus: np.ndarray,
    trial_intervals: Sequence[Sequence[int]],
    *,
    seed: int,
) -> np.ndarray:
    """Simulate independent finite trials from a fitted Gaussian VAR(1).

    Each half-open interval is initialized independently from the fitted
    stationary Gaussian and then recursively simulated only within that
    interval.  Intervals must be valid, sorted, and non-overlapping.  Frames
    outside listed trials are independent stationary draws, never transitions,
    so a gap cannot create an accidental cross-trial transition.
    """
    if not isinstance(spec, Mapping):
        raise TypeError("spec must be a mapping returned by fit_gaussian_var1")
    mean, transition, stimulus_coefficient, intercept, innovation, stationary = (
        _spec_arrays(spec)
    )
    exogenous = _finite_array(stimulus, "stimulus")
    if exogenous.ndim != 1:
        raise ValueError("stimulus must have shape (frames,)")
    frames = exogenous.shape[0]
    if frames < 1:
        raise ValueError("stimulus must contain at least one frame")
    if not np.isfinite(seed):
        raise ValueError("seed must be finite")
    if _spectral_radius(transition) >= 1.0:
        raise ValueError("spec transition_matrix must have spectral radius below one")

    for name, covariance in (
        ("innovation_covariance", innovation),
        ("stationary_covariance", stationary),
    ):
        symmetric = 0.5 * (covariance + covariance.T)
        eigenvalues = np.linalg.eigvalsh(symmetric)
        scale = max(1.0, float(np.max(np.abs(eigenvalues))))
        if not np.allclose(covariance, covariance.T, rtol=1e-8, atol=1e-12 * scale):
            raise ValueError(f"spec['{name}'] must be symmetric")
        if float(eigenvalues.min()) < -1e-10 * scale:
            raise ValueError(f"spec['{name}'] must be positive semidefinite")

    intervals: list[tuple[int, int]] = []
    covered_until = 0
    for raw_interval in trial_intervals:
        interval = np.asarray(raw_interval)
        if interval.shape != (2,):
            raise ValueError("trial_intervals must contain (lo, hi) pairs")
        try:
            lo, hi = int(interval[0]), int(interval[1])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("trial interval bounds must be integers") from error
        if (float(interval[0]) != lo or float(interval[1]) != hi
                or lo < 0 or hi <= lo or hi > frames):
            raise ValueError("trial intervals must be valid half-open frame ranges")
        if lo < covered_until:
            raise ValueError("trial intervals must be sorted and non-overlapping")
        intervals.append((lo, hi))
        covered_until = hi
    if not intervals:
        raise ValueError("trial_intervals must contain at least one trial")

    rng = np.random.default_rng(seed)
    generated = np.empty((mean.shape[0], frames), dtype=float)

    def draw_stationary(frame: int) -> None:
        generated[:, frame] = rng.multivariate_normal(mean, stationary)

    covered_until = 0
    for lo, hi in intervals:
        for frame in range(covered_until, lo):
            draw_stationary(frame)
        draw_stationary(lo)
        for frame in range(lo + 1, hi):
            conditional_mean = (
                intercept
                + transition @ generated[:, frame - 1]
                + stimulus_coefficient * exogenous[frame]
            )
            generated[:, frame] = rng.multivariate_normal(
                conditional_mean, innovation
            )
        covered_until = hi
    for frame in range(covered_until, frames):
        draw_stationary(frame)
    return generated


def gaussian_var1_conditional_mean(
    spec: Mapping[str, Any],
    stimulus: np.ndarray,
    trial_intervals: Sequence[Sequence[int]],
) -> np.ndarray:
    """Return the finite-sample conditional mean path for the supplied controls."""
    mean, transition, coefficient, intercept, _, _ = _spec_arrays(spec)
    exogenous = _finite_array(stimulus, "stimulus")
    if exogenous.ndim != 1 or len(exogenous) < 1:
        raise ValueError("stimulus must be a non-empty one-dimensional array")
    result = np.broadcast_to(mean[:, None], (len(mean), len(exogenous))).copy()
    previous_hi = 0
    intervals = list(trial_intervals)
    if not intervals:
        raise ValueError("trial_intervals must contain at least one trial")
    for raw_interval in intervals:
        bounds = np.asarray(raw_interval)
        if bounds.shape != (2,):
            raise ValueError("trial_intervals must contain (lo, hi) pairs")
        lo, hi = int(bounds[0]), int(bounds[1])
        if (float(bounds[0]) != lo or float(bounds[1]) != hi
                or lo < previous_hi or hi <= lo or hi > len(exogenous)):
            raise ValueError("trial intervals must be sorted valid half-open ranges")
        result[:, lo] = mean
        for frame in range(lo + 1, hi):
            result[:, frame] = (
                intercept + transition @ result[:, frame - 1]
                + coefficient * exogenous[frame]
            )
        previous_hi = hi
    return result

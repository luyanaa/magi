"""Source-only two-dimensional exchangeable prefix-background observer."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np




EPS = float(np.finfo(np.float64).eps)
DIMENSION = 2
WEIGHT_SUM_TOLERANCE = 1e-12


class BackgroundError(RuntimeError):
    """A background-moment or prefix-observer failure with context."""

    def __init__(self, message: str, *, status: str = "g_background_failure", context: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def _symmetric(matrix: Any, name: str) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (DIMENSION, DIMENSION) or not np.isfinite(value).all():
        raise BackgroundError(f"{name} must be a finite 2x2 matrix", context={"name": name, "shape": list(value.shape)})
    return (value + value.T) / 2.0


def _spectral_norm(matrix: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh(_symmetric(matrix, "matrix"))
    return float(np.max(np.abs(eigenvalues)))


def _psd_tolerance(matrix: np.ndarray) -> float:
    return float(64.0 * EPS * max(1.0, _spectral_norm(matrix)))


def _project_b_raw(matrix: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = _symmetric(matrix, "B_raw")
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.maximum(eigenvalues, 0.0)
    projected = (eigenvectors * clipped) @ eigenvectors.T
    projected = _symmetric(projected, "projected B")
    return projected, {
        "eigenvalues_before": [float(value) for value in eigenvalues],
        "eigenvalues_after": [float(value) for value in clipped],
        "negative_clipped": int(np.sum(eigenvalues < 0.0)),
        "tolerance": _psd_tolerance(symmetric),
    }


def _check_roundoff_psd(matrix: np.ndarray, name: str) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = _symmetric(matrix, name)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    tolerance = _psd_tolerance(symmetric)
    if float(eigenvalues[0]) < -tolerance:
        raise BackgroundError(
            f"{name} violates PSD roundoff tolerance",
            context={"minimum_eigenvalue": float(eigenvalues[0]), "negative_tolerance": -tolerance},
        )
    clipped = np.maximum(eigenvalues, 0.0)
    checked = (eigenvectors * clipped) @ eigenvectors.T
    checked = _symmetric(checked, name)
    return checked, {
        "eigenvalues_before": [float(value) for value in eigenvalues],
        "eigenvalues_after": [float(value) for value in clipped],
        "negative_clipped": int(np.sum(eigenvalues < 0.0)),
        "tolerance": float(tolerance),
    }


def _symmetric_pinv(matrix: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = _symmetric(matrix, "C_n")
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    largest = float(np.max(eigenvalues))
    if largest <= 0.0:
        return np.zeros_like(symmetric), {
            "rank": 0,
            "lambda_max": largest,
            "threshold": 0.0,
            "eigenvalues": [float(value) for value in eigenvalues],
        }
    threshold = float(3.0 * EPS * largest)
    keep = eigenvalues > threshold
    inverse = np.zeros_like(symmetric)
    if np.any(keep):
        inverse = (eigenvectors[:, keep] * (1.0 / eigenvalues[keep])) @ eigenvectors[:, keep].T
    inverse = _symmetric(inverse, "C_n pseudoinverse")
    return inverse, {
        "rank": int(np.sum(keep)),
        "lambda_max": largest,
        "threshold": threshold,
        "eigenvalues": [float(value) for value in eigenvalues],
    }


@dataclass(frozen=True)
class BackgroundNuisance:
    """Source-only raw-coordinate moments defining the G prefix observer."""

    mu: np.ndarray
    B: np.ndarray
    W: np.ndarray
    V: np.ndarray
    q: float
    record_weights: np.ndarray
    record_lengths: tuple[int, ...]
    diagnostics: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema": "toyoshima_mode_transition_background_v1",
            "status": "ok",
            "mu": self.mu.tolist(),
            "B": self.B.tolist(),
            "W": self.W.tolist(),
            "V": self.V.tolist(),
            "q": float(self.q),
            "record_weights": self.record_weights.tolist(),
            "record_lengths": [int(value) for value in self.record_lengths],
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "BackgroundNuisance":
        if not isinstance(payload, Mapping):
            raise BackgroundError("serialized background must be a JSON object", status="invalid_serialized_background")
        try:
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise BackgroundError("serialized background contains non-JSON or nonfinite values", status="invalid_serialized_background") from error
        if payload.get("schema") != "toyoshima_mode_transition_background_v1" or payload.get("status") != "ok":
            raise BackgroundError("serialized background schema or status is unsupported", status="invalid_serialized_background")
        try:
            mu = np.asarray(payload["mu"], dtype=np.float64)
            B = np.asarray(payload["B"], dtype=np.float64)
            W = np.asarray(payload["W"], dtype=np.float64)
            V = np.asarray(payload["V"], dtype=np.float64)
            q = float(payload["q"])
            weights = np.asarray(payload["record_weights"], dtype=np.float64)
            raw_lengths = np.asarray(payload["record_lengths"], dtype=np.float64)
            diagnostics = payload["diagnostics"]
        except (TypeError, ValueError, KeyError) as error:
            raise BackgroundError("serialized background parameters are malformed", status="invalid_serialized_background") from error
        if mu.shape != (DIMENSION,) or not np.isfinite(mu).all():
            raise BackgroundError("serialized background mean is invalid", status="invalid_serialized_background")
        for name, matrix in (("B", B), ("W", W), ("V", V)):

            if matrix.shape != (DIMENSION, DIMENSION) or not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
                raise BackgroundError(f"serialized background {name} matrix is invalid", status="invalid_serialized_background")
            if float(np.linalg.eigvalsh(matrix)[0]) < -_psd_tolerance(matrix):
                raise BackgroundError(f"serialized background {name} matrix violates PSD tolerance", status="invalid_serialized_background")
        if not math.isfinite(q) or q <= 0.0:
            raise BackgroundError("serialized background q is invalid", status="invalid_serialized_background")
        if weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights <= 0.0):
            raise BackgroundError("serialized background record weights are invalid", status="invalid_serialized_background")
        if raw_lengths.ndim != 1 or raw_lengths.size != weights.size or not np.isfinite(raw_lengths).all():
            raise BackgroundError("serialized background record lengths are invalid", status="invalid_serialized_background")
        if np.any(raw_lengths != np.floor(raw_lengths)) or np.any(raw_lengths < 2.0):
            raise BackgroundError("serialized background record lengths must be integers >= 2", status="invalid_serialized_background")
        if abs(float(np.sum(weights)) - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise BackgroundError("serialized background record weights do not sum to one", status="invalid_serialized_background")
        if not isinstance(diagnostics, Mapping):
            raise BackgroundError("serialized background diagnostics must be a JSON object", status="invalid_serialized_background")
        return cls(
            mu=mu,
            B=B,
            W=W,
            V=V,
            q=q,
            record_weights=weights,
            record_lengths=tuple(int(value) for value in raw_lengths),
            diagnostics=dict(diagnostics),
        )


def fit_background(record_states: Sequence[Any], record_weights: Any) -> BackgroundNuisance:
    """Fit source G moments with equal state weights within each equally weighted record."""
    if not record_states:
        raise BackgroundError("source pool contains no records", status="no_source_records")
    weights = np.asarray(record_weights, dtype=np.float64)
    if weights.ndim != 1 or weights.shape[0] != len(record_states):
        raise BackgroundError("record_weights must have one value per source record", context={"record_count": len(record_states), "weight_shape": list(weights.shape)})
    if not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise BackgroundError("source record weights must be finite and positive")
    weight_sum = float(np.sum(weights))
    if not math.isfinite(weight_sum) or abs(weight_sum - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise BackgroundError("source record weights must sum to one", context={"record_weight_sum": weight_sum if math.isfinite(weight_sum) else None, "tolerance": WEIGHT_SUM_TOLERANCE})

    means: list[np.ndarray] = []
    within_covariances: list[np.ndarray] = []
    lengths: list[int] = []
    for record_index, record in enumerate(record_states):
        states = np.asarray(record, dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != DIMENSION or states.shape[0] < 2:
            raise BackgroundError(
                "source record states must have shape (L>=2, 2)",
                context={"record_index": record_index, "shape": list(states.shape)},
            )
        if not np.isfinite(states).all():
            raise BackgroundError("source record states contain nonfinite values", context={"record_index": record_index})
        length = int(states.shape[0])
        mean = np.mean(states, axis=0)
        centered = states - mean
        within = (centered.T @ centered) / float(length - 1)
        if not np.isfinite(mean).all() or not np.isfinite(within).all():
            raise BackgroundError("nonfinite source record moments", context={"record_index": record_index})
        means.append(mean)
        within_covariances.append((within + within.T) / 2.0)
        lengths.append(length)

    means_array = np.asarray(means, dtype=np.float64)
    mu = np.sum(means_array * weights[:, None], axis=0)
    W_raw = np.sum(np.asarray(within_covariances) * weights[:, None, None], axis=0)
    W, W_check = _check_roundoff_psd(W_raw, "W")
    centered_means = means_array - mu
    V = np.sum((centered_means[:, :, None] * centered_means[:, None, :]) * weights[:, None, None], axis=0)
    V = (V + V.T) / 2.0
    q = float(np.sum(weights / np.asarray(lengths, dtype=np.float64)))
    B_raw = (V - q * W + (V - q * W).T) / 2.0
    B, B_projection = _project_b_raw(B_raw)
    if not np.isfinite(mu).all() or not np.isfinite(V).all() or not math.isfinite(q) or not np.isfinite(B_raw).all():
        raise BackgroundError("nonfinite source background moments")
    return BackgroundNuisance(
        mu=mu,
        B=B,
        W=W,
        V=V,
        q=q,
        record_weights=weights.copy(),
        record_lengths=tuple(lengths),
        diagnostics={
            "record_count": int(len(record_states)),
            "record_weight_sum": float(weight_sum),
            "record_lengths": [int(value) for value in lengths],
            "B_raw": B_raw.tolist(),
            "B_projection": B_projection,
            "W_check": W_check,
        },
    )


def _gain_for_prefix_length(nuisance: BackgroundNuisance, n: int) -> tuple[np.ndarray, dict[str, Any]]:
    if n < 1:
        raise BackgroundError("prefix length must be positive", context={"n": int(n)})
    C_raw = nuisance.B + nuisance.W / float(n)
    C_n, C_check = _check_roundoff_psd(C_raw, "C_n")
    C_pinv, pinv_info = _symmetric_pinv(C_n)
    gain = nuisance.B @ C_pinv
    if not np.isfinite(gain).all():
        raise BackgroundError("nonfinite prefix gain", context={"n": int(n)})
    return gain, {
        "n": int(n),
        "C_n": C_n.tolist(),
        "C_n_check": C_check,
        "C_n_pseudoinverse": C_pinv.tolist(),
        "pseudoinverse": pinv_info,
        "gain": gain.tolist(),
    }


def prefix_background(nuisance: BackgroundNuisance, target_states: Any, prefix_counts: Any) -> np.ndarray:
    """Return g for each origin using exactly the first ``prefix_counts[i]`` target states.

    ``target_states`` may include future suffix rows; those rows enter neither moment fitting
    nor an earlier prefix mean. Prefix counts are one-based (including the current state).
    """
    if not isinstance(nuisance, BackgroundNuisance):
        raise BackgroundError("prefix_background requires a fitted source nuisance")
    states = np.asarray(target_states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != DIMENSION or states.shape[0] == 0:
        raise BackgroundError("target_states must have shape (L>=1, 2)", context={"shape": list(states.shape)})
    counts = np.asarray(prefix_counts)
    if counts.ndim == 0:
        counts = counts.reshape(1)
    if counts.ndim != 1 or counts.size == 0:
        raise BackgroundError("prefix_counts must be a nonempty one-dimensional sequence", context={"shape": list(counts.shape)})
    try:
        numeric_counts = counts.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise BackgroundError("prefix_counts must be integers") from error
    if not np.isfinite(numeric_counts).all() or np.any(numeric_counts != np.floor(numeric_counts)):
        raise BackgroundError("prefix_counts must be finite integers")
    if np.any(numeric_counts < 1.0) or np.any(numeric_counts > states.shape[0]):
        raise BackgroundError("prefix count is outside target state range", context={"minimum": float(np.min(numeric_counts)), "maximum": float(np.max(numeric_counts)), "target_length": int(states.shape[0])})
    integer_counts = numeric_counts.astype(np.int64)

    max_count = int(np.max(integer_counts))
    consumed_states = states[:max_count]
    nonfinite_indices = np.flatnonzero(~np.isfinite(consumed_states).all(axis=1))
    if nonfinite_indices.size:
        state_index = int(nonfinite_indices[0])
        origin_index = int(np.flatnonzero(integer_counts > state_index)[0])
        raise BackgroundError(
            "target prefix contains nonfinite values",
            context={"origin_index": origin_index, "prefix_count": int(integer_counts[origin_index]), "state_index": state_index},
        )
    try:
        with np.errstate(over="raise", invalid="raise"):
            cumulative = np.cumsum(consumed_states, axis=0)
    except FloatingPointError as error:
        running = np.zeros(DIMENSION, dtype=np.float64)
        for state_index, state in enumerate(consumed_states):
            try:
                with np.errstate(over="raise", invalid="raise"):
                    running = np.add(running, state)
            except FloatingPointError as cumulative_error:
                origin_index = int(np.flatnonzero(integer_counts > state_index)[0])
                raise BackgroundError(
                    "target prefix cumulative sum is nonfinite",
                    context={"origin_index": origin_index, "prefix_count": int(integer_counts[origin_index]), "state_index": state_index},
                ) from cumulative_error
        raise BackgroundError("target prefix cumulative sum is nonfinite") from error

    predictions = np.empty((integer_counts.size, DIMENSION), dtype=np.float64)
    gain_cache: dict[int, np.ndarray] = {}
    for row, n_value in enumerate(integer_counts):
        n = int(n_value)
        gain = gain_cache.get(n)
        if gain is None:
            gain, _ = _gain_for_prefix_length(nuisance, n)
            gain_cache[n] = gain
        prefix_mean = cumulative[n - 1] / float(n)
        prediction = nuisance.mu + gain @ (prefix_mean - nuisance.mu)
        if not np.isfinite(prediction).all():
            raise BackgroundError("nonfinite prefix background point", context={"origin_index": row, "prefix_count": n})
        predictions[row] = prediction
    return predictions

"""Replayable NumPy/SciPy numerical primitives for the B1 state-kernel design."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, ndtr


ETA_GRID = (0.05, 0.10, 0.25, 0.50, 1.00)
GMM_COMPONENTS = (1, 2)
START_SEEDS = tuple(range(8))
MAX_EM_ITERATIONS = 500
EM_TOLERANCE = 1e-8
MIXTURE_WEIGHT_BOUNDS = (0.05, 0.95)


class NumericalFailure(RuntimeError):
    """An explicit numerical failure with a stable status and diagnostic context."""

    def __init__(self, message: str, status: str = "numerical_failure", context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def _matrix(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise NumericalFailure(f"{name} must be a nonempty two-dimensional matrix", "invalid_shape", {"shape": list(array.shape)})
    if not np.isfinite(array).all():
        raise NumericalFailure(f"{name} contains nonfinite values", "nonfinite_data")
    return array


def _weights(values: Any, rows: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] != rows or not np.isfinite(array).all() or np.any(array <= 0.0):
        raise NumericalFailure("weights must be finite, positive, and aligned with rows", "invalid_weights")
    total = float(np.sum(array))
    if not math.isfinite(total) or total <= 0.0:
        raise NumericalFailure("weight sum must be finite and positive", "invalid_weights")
    normalized = array / total
    if np.any(normalized <= 0.0) or not np.isfinite(normalized).all():
        raise NumericalFailure("weights cannot be normalized to finite positive values", "invalid_weights")
    return normalized


def _require_spd(covariance: np.ndarray, context: str) -> np.ndarray:
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
        raise NumericalFailure(f"{context} covariance is nonfinite or nonsquare", "nonfinite_covariance")
    cov = (cov + cov.T) * 0.5
    try:
        lower = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise NumericalFailure(f"{context} covariance is not positive definite", "cholesky_failure") from error
    if not np.isfinite(lower).all() or np.any(np.diag(lower) <= 0.0):
        raise NumericalFailure(f"{context} Cholesky factor is invalid", "cholesky_failure")
    return cov


def _chol_solve(lower: np.ndarray, right: np.ndarray) -> np.ndarray:
    intermediate = solve_triangular(lower, right, lower=True, check_finite=False)
    return solve_triangular(lower.T, intermediate, lower=False, check_finite=False)


def _logpdf_cholesky(values: np.ndarray, means: np.ndarray, lower: np.ndarray) -> np.ndarray:
    residual = np.asarray(values, dtype=np.float64) - np.asarray(means, dtype=np.float64)
    if residual.ndim != 2 or residual.shape[1] != lower.shape[0]:
        raise NumericalFailure("Gaussian values and covariance dimensions differ", "invalid_shape")
    whitened = solve_triangular(lower, residual.T, lower=True, check_finite=False).T
    quadratic = np.einsum("ij,ij->i", whitened, whitened)
    logdet = 2.0 * float(np.sum(np.log(np.diag(lower))))
    result = -0.5 * (residual.shape[1] * math.log(2.0 * math.pi) + logdet + quadratic)
    if not np.isfinite(result).all():
        raise NumericalFailure("Gaussian log density is nonfinite", "nonfinite_score")
    return result

def _normalize_log_weights(log_values: Any, context: str) -> tuple[np.ndarray, np.ndarray]:
    """Normalize finite component log masses while preserving both stable logs and unit linear mass."""
    logs = np.asarray(log_values, dtype=np.float64)
    if logs.ndim != 2 or logs.shape[1] < 1 or not np.isfinite(logs).all():
        raise NumericalFailure(f"{context} component log masses are invalid", "invalid_probability")
    row_max = np.max(logs, axis=1, keepdims=True)
    shifted = logs - row_max
    scaled = np.exp(shifted)
    mass = np.sum(scaled, axis=1, keepdims=True)
    if not np.isfinite(mass).all() or np.any(mass <= 0.0):
        raise NumericalFailure(f"{context} component mass is invalid", "invalid_probability")
    weights = scaled / mass
    if logs.shape[1] == 1:
        weights[:, 0] = 1.0
    else:
        # Close the final floating-point remainder without clipping a bad probability.
        weights[:, -1] = 1.0 - np.sum(weights[:, :-1], axis=1)
    normalized_logs = shifted - np.log(mass)
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or not np.isfinite(normalized_logs).all():
        raise NumericalFailure(f"{context} normalized component probabilities are invalid", "invalid_probability")
    return weights, normalized_logs


@dataclass(frozen=True)
class PCAChart:
    """Fit-only three-dimensional whitened PCA coordinate chart."""

    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    nonconstant_channels: int

    @classmethod
    def fit(cls, frames: Any) -> "PCAChart":
        data = _matrix(frames, "PCA fit frames")
        if data.shape[0] < 2:
            raise NumericalFailure("PCA fit block needs at least two frames", "pca_rank_failure")
        mean = np.mean(data, axis=0)
        raw_sd = np.std(data, axis=0, ddof=0)
        nonconstant_count = int(np.count_nonzero(raw_sd > 0.0))
        if nonconstant_count < 3:
            raise NumericalFailure("fewer than three nonconstant fit channels", "pca_rank_failure", {"nonconstant_channels": nonconstant_count})
        scale = np.where(raw_sd < 1e-6, 1.0, raw_sd)
        standardized = (data - mean) / scale
        covariance = (standardized.T @ standardized) / data.shape[0]
        if not np.isfinite(covariance).all():
            raise NumericalFailure("PCA covariance is nonfinite", "pca_rank_failure")
        try:
            eigenvalues_all, eigenvectors_all = np.linalg.eigh(covariance)
        except np.linalg.LinAlgError as error:
            raise NumericalFailure("PCA symmetric eigendecomposition failed", "pca_rank_failure") from error
        order = np.argsort(-eigenvalues_all, kind="stable")[:3]
        eigenvalues = eigenvalues_all[order]
        components = eigenvectors_all[:, order].copy()
        if eigenvalues.shape != (3,) or np.any(eigenvalues <= 1e-12) or not np.isfinite(eigenvalues).all():
            raise NumericalFailure("top-three PCA eigenvalues must each exceed 1e-12", "pca_rank_failure", {"eigenvalues": eigenvalues.tolist()})
        for column in range(3):
            pivot = int(np.argmax(np.abs(components[:, column])))
            if components[pivot, column] < 0.0:
                components[:, column] *= -1.0
        return cls(mean, scale, components, eigenvalues, nonconstant_count)

    def transform(self, values: Any) -> np.ndarray:
        data = _matrix(values, "PCA transform values")
        if data.shape[1] != self.mean.size:
            raise NumericalFailure("PCA transform channel count differs from chart", "invalid_shape")
        projected = ((data - self.mean) / self.scale) @ self.components
        projected = projected / np.sqrt(self.eigenvalues)
        if not np.isfinite(projected).all():
            raise NumericalFailure("whitened PCA coordinates are nonfinite", "nonfinite_prediction")
        return projected

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "components": self.components.tolist(), "eigenvalues": self.eigenvalues.tolist(),
            "nonconstant_channels": int(self.nonconstant_channels),
            "coordinate": "((Y-mean)/scale @ components)/sqrt(eigenvalues)",
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "PCAChart":
        mean = np.asarray(payload["mean"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        components = np.asarray(payload["components"], dtype=np.float64)
        eigenvalues = np.asarray(payload["eigenvalues"], dtype=np.float64)
        if mean.ndim != 1 or scale.shape != mean.shape or components.shape != (mean.size, 3) or eigenvalues.shape != (3,):
            raise NumericalFailure("serialized PCA chart dimensions are inconsistent", "invalid_serialization")
        if not all(np.isfinite(x).all() for x in (mean, scale, components, eigenvalues)) or np.any(scale <= 0.0) or np.any(eigenvalues <= 1e-12):
            raise NumericalFailure("serialized PCA chart contains invalid values", "invalid_serialization")
        return cls(mean, scale, components, eigenvalues, int(payload["nonconstant_channels"]))


@dataclass(frozen=True)
class WeightedScaler:
    """Fit-only weighted scaler; the zero-scale policy is selected by its caller."""

    mean: np.ndarray
    scale: np.ndarray
    mode: str

    @classmethod
    def fit(cls, values: Any, weights: Any, mode: str = "variance") -> "WeightedScaler":
        matrix = _matrix(values, "scaler values")
        normalized = _weights(weights, matrix.shape[0])
        mean = np.sum(matrix * normalized[:, None], axis=0)
        centered = matrix - mean
        variance = np.sum(centered * centered * normalized[:, None], axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance < 0.0):
            raise NumericalFailure("weighted scaler fit produced invalid moments", "nonfinite_source_mean_or_variance")
        raw_scale = np.sqrt(variance)
        if mode == "variance":
            scale = np.where(variance == 0.0, 1.0, raw_scale)
        elif mode == "standard_deviation":
            scale = np.where(raw_scale <= 1e-12, 1.0, raw_scale)
        else:
            raise ValueError("scaler mode must be variance or standard_deviation")
        if not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise NumericalFailure("weighted scaler fit produced invalid scales", "nonfinite_source_mean_or_variance")
        return cls(mean, scale, mode)

    @property
    def dimension(self) -> int:
        return int(self.mean.size)

    def transform(self, values: Any) -> np.ndarray:
        matrix = _matrix(values, "scaled values")
        if matrix.shape[1] != self.dimension:
            raise NumericalFailure("scaler dimension does not match values", "invalid_shape")
        transformed = (matrix - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise NumericalFailure("scaled values are nonfinite", "nonfinite_prediction")
        return transformed

    def to_json_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "mode": self.mode}

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "WeightedScaler":
        mean = np.asarray(payload["mean"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        mode = str(payload["mode"])
        if mean.ndim != 1 or scale.shape != mean.shape or mean.size < 1 or mode not in ("variance", "standard_deviation"):
            raise NumericalFailure("serialized scaler dimensions or mode are invalid", "invalid_serialization")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise NumericalFailure("serialized scaler values are invalid", "invalid_serialization")
        return cls(mean, scale, mode)


def _shrink_covariance(raw: np.ndarray, eta: float) -> np.ndarray:
    if not (0.0 < eta <= 1.0) or not math.isfinite(eta):
        raise ValueError("eta must lie in (0,1]")
    covariance = (1.0 - eta) * raw + eta * np.eye(raw.shape[0], dtype=np.float64)
    return _require_spd(covariance, "shrinkage")


def _component_logdensities(values: np.ndarray, means: np.ndarray, covariances: np.ndarray, mixture_weights: np.ndarray) -> np.ndarray:
    rows = values.shape[0]
    components = mixture_weights.size
    logs = np.empty((rows, components), dtype=np.float64)
    for component in range(components):
        lower = np.linalg.cholesky(covariances[component])
        logs[:, component] = math.log(float(mixture_weights[component])) + _logpdf_cholesky(values, means[component], lower)
    return logs


def _weighted_joint_loglikelihood(values: np.ndarray, row_weights: np.ndarray, mixture_weights: np.ndarray, means: np.ndarray, covariances: np.ndarray) -> float:
    result = float(np.sum(row_weights * logsumexp(_component_logdensities(values, means, covariances, mixture_weights), axis=1)))
    if not math.isfinite(result):
        raise NumericalFailure("weighted joint likelihood is nonfinite", "gmm_no_valid_start")
    return result


def _initialize_k2(values: np.ndarray, row_weights: np.ndarray, eta: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    first_index = int(rng.choice(values.shape[0], p=row_weights))
    first = values[first_index]
    distances = np.sum((values - first) ** 2, axis=1)
    probabilities = row_weights * distances
    total = float(np.sum(probabilities))
    if not math.isfinite(total) or total <= 0.0:
        raise NumericalFailure("weighted k-means++ has no positive second-center mass", "invalid_start", {"seed": seed})
    second_index = int(rng.choice(values.shape[0], p=probabilities / total))
    centers = np.stack((first, values[second_index]), axis=0)
    squared = np.sum((values[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    if not np.isfinite(squared).all():
        raise NumericalFailure("k-means++ distances are nonfinite", "invalid_start", {"seed": seed})
    assignment = np.argmin(squared, axis=1)  # ties are assigned to component 0
    means = np.empty((2, values.shape[1]), dtype=np.float64)
    covariances = np.empty((2, values.shape[1], values.shape[1]), dtype=np.float64)
    masses = np.empty(2, dtype=np.float64)
    for component in range(2):
        selected = assignment == component
        component_weights = row_weights[selected]
        mass = float(np.sum(component_weights))
        if not math.isfinite(mass) or mass <= 0.0:
            raise NumericalFailure("k-means++ start contains an empty hard cluster", "invalid_start", {"seed": seed, "component": component})
        rows = values[selected]
        mean = np.sum(rows * component_weights[:, None], axis=0) / mass
        centered = rows - mean
        covariance = (centered.T @ (centered * component_weights[:, None])) / mass
        means[component] = mean
        covariances[component] = _shrink_covariance(covariance, eta)
        masses[component] = mass
    first_weight = float(np.clip(masses[0] / float(np.sum(masses)), *MIXTURE_WEIGHT_BOUNDS))
    return np.asarray((first_weight, 1.0 - first_weight)), means, covariances


def _fit_k2_start(values: np.ndarray, row_weights: np.ndarray, eta: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    mixture, means, covariances = _initialize_k2(values, row_weights, eta, seed)
    status = "finite_at_iteration_cap"
    iterations = 0
    for iteration in range(1, MAX_EM_ITERATIONS + 1):
        component_logs = _component_logdensities(values, means, covariances, mixture)
        normalizer = logsumexp(component_logs, axis=1)
        responsibilities = np.exp(component_logs - normalizer[:, None])
        weighted_resp = responsibilities * row_weights[:, None]
        masses = np.sum(weighted_resp, axis=0)
        if not np.isfinite(masses).all() or np.any(masses <= 0.0):
            raise NumericalFailure("EM update has an empty or invalid component", "invalid_start", {"seed": seed, "iteration": iteration})
        new_mixture = masses / float(np.sum(masses))
        first_weight = float(np.clip(new_mixture[0], *MIXTURE_WEIGHT_BOUNDS))
        new_mixture = np.asarray((first_weight, 1.0 - first_weight), dtype=np.float64)
        new_means = np.empty_like(means)
        new_covariances = np.empty_like(covariances)
        for component in range(2):
            normalized_component_weights = weighted_resp[:, component] / masses[component]
            mean = np.sum(values * normalized_component_weights[:, None], axis=0)
            centered = values - mean
            covariance = (centered.T @ (centered * normalized_component_weights[:, None]))
            new_means[component] = mean
            new_covariances[component] = _shrink_covariance(covariance, eta)
        delta = max(
            float(np.max(np.abs(new_mixture - mixture))),
            float(np.max(np.abs(new_means - means))),
            float(np.max(np.abs(new_covariances - covariances))),
        )
        if not math.isfinite(delta) or not np.isfinite(new_means).all():
            raise NumericalFailure("EM update produced nonfinite parameters", "invalid_start", {"seed": seed, "iteration": iteration})
        mixture, means, covariances = new_mixture, new_means, new_covariances
        iterations = iteration
        if delta <= EM_TOLERANCE:
            status = "converged"
            break
    for covariance in covariances:
        _require_spd(covariance, "final GMM component")
    if not np.isfinite(mixture).all() or np.any(mixture <= 0.0) or not np.isclose(np.sum(mixture), 1.0, rtol=0.0, atol=1e-15):
        raise NumericalFailure("EM mixture weights are invalid", "invalid_start", {"seed": seed})
    diagnostics = {"seed": int(seed), "status": status, "iterations": int(iterations), "max_iterations": MAX_EM_ITERATIONS}
    return mixture, means, covariances, diagnostics


def _as_row_matrix(values: Any, dimension: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != dimension or array.shape[0] < 1 or not np.isfinite(array).all():
        raise NumericalFailure(f"{name} must be a finite matrix with {dimension} columns", "invalid_shape", {"shape": list(array.shape)})
    return array


@dataclass(frozen=True)
class ConditionalMixture:
    """Row-wise conditional Gaussian mixture in identity-scaled output coordinates."""

    weights: np.ndarray
    log_weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    temperature: float
    lower_cholesky: tuple[np.ndarray, ...]

    def logpdf(self, values: Any) -> np.ndarray:
        y = _as_row_matrix(values, self.means.shape[2], "conditional outputs")
        if y.shape[0] != self.means.shape[0]:
            raise NumericalFailure("conditional output rows do not align", "invalid_shape")
        component_logs = np.empty_like(self.log_weights)
        for component in range(self.log_weights.shape[1]):
            component_logs[:, component] = self.log_weights[:, component] + _logpdf_cholesky(
                y, self.means[:, component, :], self.lower_cholesky[component]
            )
        result = logsumexp(component_logs, axis=1)
        if not np.isfinite(result).all():
            raise NumericalFailure("conditional mixture log density is nonfinite", "nonfinite_score")
        return result

    @property
    def mean(self) -> np.ndarray:
        return np.einsum("nk,nkd->nd", self.weights, self.means)

    def sample_one(self, row: int, rng: np.random.Generator) -> np.ndarray:
        if row < 0 or row >= self.weights.shape[0]:
            raise IndexError("conditional sample row is out of bounds")
        if self.weights.shape[1] == 1:
            component = 0  # K=1 consumes no categorical uniform
        else:
            uniform = float(rng.random())
            component = 0 if uniform < float(self.weights[row, 0]) else 1
        normal = rng.standard_normal(self.means.shape[2])
        sample = self.means[row, component] + self.lower_cholesky[component] @ normal
        if not np.isfinite(sample).all():
            raise NumericalFailure("conditional Gaussian sample is nonfinite", "nonfinite_sample")
        return sample

    def rosenblatt(self, values: Any, coordinate_order: Sequence[int] | None = None) -> np.ndarray:
        observed_native = _as_row_matrix(values, self.means.shape[2], "Rosenblatt outputs")
        if observed_native.shape[0] != self.means.shape[0]:
            raise NumericalFailure("Rosenblatt rows do not align", "invalid_shape")
        dimension = self.means.shape[2]
        order = np.arange(dimension, dtype=np.int64) if coordinate_order is None else np.asarray(coordinate_order, dtype=np.int64)
        if order.shape != (dimension,) or not np.array_equal(np.sort(order), np.arange(dimension)):
            raise NumericalFailure("Rosenblatt coordinate order must be a permutation", "invalid_coordinate_order")
        observed = observed_native[:, order]
        ordered_means = self.means[:, :, order]
        ordered_covariances = self.covariances[:, order][:, :, order]
        rows, components, dimension = ordered_means.shape
        output = np.empty((rows, dimension), dtype=np.float64)
        for coordinate in range(dimension):
            if coordinate == 0:
                posterior = self.weights
            else:
                prefix_logs = np.empty((rows, components), dtype=np.float64)
                for component in range(components):
                    prefix_cov = self.temperature * ordered_covariances[component, :coordinate, :coordinate]
                    lower = np.linalg.cholesky(_require_spd(prefix_cov, "Rosenblatt prefix"))
                    prefix_logs[:, component] = self.log_weights[:, component] + _logpdf_cholesky(
                        observed[:, :coordinate], ordered_means[:, component, :coordinate], lower
                    )
                posterior, _ = _normalize_log_weights(prefix_logs, "Rosenblatt prefix")
            cdfs = np.empty((rows, components), dtype=np.float64)
            for component in range(components):
                covariance = ordered_covariances[component]
                if coordinate == 0:
                    conditional_mean = ordered_means[:, component, 0]
                    conditional_variance = self.temperature * covariance[0, 0]
                else:
                    prefix_cov = covariance[:coordinate, :coordinate]
                    lower = np.linalg.cholesky(_require_spd(prefix_cov, "Rosenblatt Schur prefix"))
                    cross = covariance[coordinate, :coordinate]
                    solved = _chol_solve(lower, cross)
                    residual = observed[:, :coordinate] - ordered_means[:, component, :coordinate]
                    conditional_mean = ordered_means[:, component, coordinate] + residual @ solved
                    conditional_variance = self.temperature * (covariance[coordinate, coordinate] - float(cross @ solved))
                if not math.isfinite(float(conditional_variance)) or float(conditional_variance) <= 0.0:
                    raise NumericalFailure("Rosenblatt Schur variance is not positive and finite", "cholesky_failure", {"coordinate": coordinate, "component": component})
                cdfs[:, component] = ndtr((observed[:, coordinate] - conditional_mean) / math.sqrt(float(conditional_variance)))
            posterior_mass = np.sum(posterior, axis=1)
            if not np.isfinite(posterior_mass).all() or np.any(posterior_mass <= 0.0):
                raise NumericalFailure("Rosenblatt component posterior mass is invalid", "invalid_probability")
            output[:, coordinate] = np.sum(posterior * cdfs, axis=1) / posterior_mass
        if not np.isfinite(output).all() or np.any(output < 0.0) or np.any(output > 1.0):
            raise NumericalFailure("Rosenblatt PIT value is invalid", "nonfinite_score")
        return output

@dataclass(frozen=True)
class ConditionalGMM:
    """Serialized weighted shrinkage joint-GMM with analytic conditional laws."""

    input_scaler: WeightedScaler
    mixture_weights: np.ndarray
    joint_means: np.ndarray
    joint_covariances: np.ndarray
    output_dimension: int
    components: int
    eta: float
    chosen_seed: int | None
    start_diagnostics: tuple[Mapping[str, Any], ...]
    source_weighted_joint_loglikelihood: float
    _temperature_factor_cache: dict[float, tuple[np.ndarray, ...]] = field(default_factory=dict, compare=False, repr=False)

    @property
    def input_dimension(self) -> int:
        return int(self.input_scaler.dimension)

    @cached_property
    def _conditional_blocks(self) -> tuple[tuple[np.ndarray, ...], ...]:
        d_x = self.input_dimension
        blocks: list[tuple[np.ndarray, ...]] = []
        for component in range(self.components):
            mu = self.joint_means[component]
            covariance = self.joint_covariances[component]
            input_covariance = _require_spd(covariance[:d_x, :d_x], "GMM input block")
            lower_x = np.linalg.cholesky(input_covariance)
            beta = _chol_solve(lower_x, covariance[:d_x, d_x:])
            conditional_covariance = _require_spd(covariance[d_x:, d_x:] - covariance[d_x:, :d_x] @ beta, "GMM conditional")
            lower_y = np.linalg.cholesky(conditional_covariance)
            blocks.append((mu[:d_x], mu[d_x:], lower_x, beta, conditional_covariance, lower_y))
        return tuple(blocks)

    def _temperature_factors(self, temperature: float) -> tuple[np.ndarray, ...]:
        key = float(temperature)
        factors = self._temperature_factor_cache.get(key)
        if factors is None:
            factors = tuple(math.sqrt(key) * block[5] for block in self._conditional_blocks)
            self._temperature_factor_cache[key] = factors
        return factors

    def conditional(self, inputs: Any, temperature: float = 1.0) -> ConditionalMixture:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise NumericalFailure("temperature must be positive and finite", "invalid_temperature")
        raw = _as_row_matrix(inputs, self.input_dimension, "conditional inputs")
        x = self.input_scaler.transform(raw)
        rows = x.shape[0]
        means = np.empty((rows, self.components, self.output_dimension), dtype=np.float64)
        covariances = np.empty((self.components, self.output_dimension, self.output_dimension), dtype=np.float64)
        input_logs = np.empty((rows, self.components), dtype=np.float64)
        for component, (mu_x, mu_y, lower_x, beta, covariance_y, _lower_y) in enumerate(self._conditional_blocks):
            means[:, component, :] = mu_y + (x - mu_x) @ beta
            covariances[component] = covariance_y
            input_logs[:, component] = math.log(float(self.mixture_weights[component])) + _logpdf_cholesky(x, mu_x, lower_x)
        weights, log_weights = _normalize_log_weights(input_logs, "conditional GMM")
        if not np.isfinite(log_weights).all() or not np.isfinite(weights).all() or not np.isfinite(means).all():
            raise NumericalFailure("conditional GMM parameters are nonfinite", "nonfinite_prediction")
        return ConditionalMixture(weights, log_weights, means, covariances, float(temperature), self._temperature_factors(float(temperature)))

    def logpdf(self, inputs: Any, outputs: Any, temperature: float = 1.0) -> np.ndarray:
        return self.conditional(inputs, temperature).logpdf(outputs)

    def sample_one(self, inputs: Any, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
        distribution = self.conditional(inputs, temperature)
        if distribution.weights.shape[0] != 1:
            raise NumericalFailure("sample_one requires exactly one input row", "invalid_shape")
        return distribution.sample_one(0, rng)

    def rosenblatt(self, inputs: Any, outputs: Any, temperature: float = 1.0, coordinate_order: Sequence[int] | None = None) -> np.ndarray:
        return self.conditional(inputs, temperature).rosenblatt(outputs, coordinate_order)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "kind": "conditional_shrinkage_joint_gmm_v1",
            "input_scaler": self.input_scaler.to_json_dict(),
            "mixture_weights": self.mixture_weights.tolist(),
            "joint_means": self.joint_means.tolist(),
            "joint_covariances": self.joint_covariances.tolist(),
            "input_dimension": self.input_dimension,
            "output_dimension": int(self.output_dimension),
            "components": int(self.components), "eta": float(self.eta),
            "chosen_seed": self.chosen_seed,
            "start_diagnostics": [dict(item) for item in self.start_diagnostics],
            "source_weighted_joint_loglikelihood": float(self.source_weighted_joint_loglikelihood),
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "ConditionalGMM":
        if payload.get("kind") != "conditional_shrinkage_joint_gmm_v1":
            raise NumericalFailure("serialized GMM kind is unsupported", "invalid_serialization")
        scaler = WeightedScaler.from_json_dict(payload["input_scaler"])
        weights = np.asarray(payload["mixture_weights"], dtype=np.float64)
        means = np.asarray(payload["joint_means"], dtype=np.float64)
        covariances = np.asarray(payload["joint_covariances"], dtype=np.float64)
        components = int(payload["components"])
        output_dimension = int(payload["output_dimension"])
        joint_dimension = scaler.dimension + output_dimension
        if weights.shape != (components,) or means.shape != (components, joint_dimension) or covariances.shape != (components, joint_dimension, joint_dimension):
            raise NumericalFailure("serialized GMM parameter dimensions are inconsistent", "invalid_serialization")
        if components not in (1, 2) or output_dimension < 1 or not np.isfinite(weights).all() or np.any(weights <= 0.0) or not np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=1e-15):
            raise NumericalFailure("serialized GMM weights are invalid", "invalid_serialization")
        if not np.isfinite(means).all():
            raise NumericalFailure("serialized GMM means are invalid", "invalid_serialization")
        checked_covariances = np.stack([_require_spd(cov, "serialized GMM") for cov in covariances])
        eta = float(payload["eta"])
        loglik = float(payload["source_weighted_joint_loglikelihood"])
        if not math.isfinite(eta) or eta not in ETA_GRID or not math.isfinite(loglik):
            raise NumericalFailure("serialized GMM metadata is invalid", "invalid_serialization")
        return cls(scaler, weights, means, checked_covariances, output_dimension, components, eta, payload.get("chosen_seed"), tuple(payload.get("start_diagnostics", ())), loglik)


def fit_conditional_gmm(inputs: Any, outputs: Any, weights: Any, *, components: int, eta: float) -> ConditionalGMM:
    """Fit a frozen K=1 or K=2 cycle-weighted shrinkage joint-GMM."""
    x = _matrix(inputs, "GMM input")
    y = _matrix(outputs, "GMM output")
    if x.shape[0] != y.shape[0] or components not in GMM_COMPONENTS or eta not in ETA_GRID:
        raise NumericalFailure("GMM data dimensions or frozen configuration are invalid", "invalid_configuration")
    row_weights = _weights(weights, x.shape[0])
    input_scaler = WeightedScaler.fit(x, row_weights, "variance")
    joint = np.column_stack((input_scaler.transform(x), y))
    if not np.isfinite(joint).all():
        raise NumericalFailure("standardized joint training rows are nonfinite", "nonfinite_data")
    if components == 1:
        mean = np.sum(joint * row_weights[:, None], axis=0)
        centered = joint - mean
        raw_cov = centered.T @ (centered * row_weights[:, None])
        covariance = _shrink_covariance(raw_cov, eta)
        mixture = np.asarray([1.0])
        means = mean[None, :]
        covariances = covariance[None, :, :]
        seed = None
        diagnostics: tuple[Mapping[str, Any], ...] = ()
    else:
        successful: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
        diagnostics_list: list[dict[str, Any]] = []
        for seed in START_SEEDS:
            try:
                start_mixture, start_means, start_covariances, info = _fit_k2_start(joint, row_weights, eta, seed)
                score = _weighted_joint_loglikelihood(joint, row_weights, start_mixture, start_means, start_covariances)
                info = {**info, "source_weighted_joint_loglikelihood": score}
                diagnostics_list.append(info)
                successful.append((score, seed, start_mixture, start_means, start_covariances, info))
            except NumericalFailure as error:
                diagnostics_list.append({"seed": int(seed), "status": error.status, "error": str(error), "context": error.context})
        if not successful:
            raise NumericalFailure("all eight K=2 starts were invalid", "gmm_no_valid_start", {"starts": diagnostics_list})
        best = successful[0]
        for candidate in successful[1:]:
            if candidate[0] > best[0]:  # exact ties retain the lower seed
                best = candidate
        score, seed, mixture, means, covariances, _ = best
        diagnostics = tuple(diagnostics_list)
    source_ll = _weighted_joint_loglikelihood(joint, row_weights, mixture, means, covariances)
    return ConditionalGMM(input_scaler, mixture, means, covariances, y.shape[1], components, float(eta), seed, diagnostics, source_ll)


@dataclass(frozen=True)
class GaussianRidge:
    """Cycle-weighted affine Gaussian regression with fit-only residual covariance."""

    input_scaler: WeightedScaler
    intercept: np.ndarray
    coefficients: np.ndarray
    covariance: np.ndarray
    regularization: float
    residual_mean: np.ndarray
    residual_covariance: np.ndarray
    _temperature_cholesky_cache: dict[float, np.ndarray] = field(default_factory=dict, compare=False, repr=False)

    @property
    def input_dimension(self) -> int:
        return self.input_scaler.dimension

    @property
    def output_dimension(self) -> int:
        return int(self.intercept.size)

    def _temperature_factor(self, temperature: float) -> np.ndarray:
        key = float(temperature)
        lower = self._temperature_cholesky_cache.get(key)
        if lower is None:
            covariance = _require_spd(key * self.covariance, "ridge temperature")
            lower = np.linalg.cholesky(covariance)
            self._temperature_cholesky_cache[key] = lower
        return lower

    def predict(self, inputs: Any) -> np.ndarray:
        x = self.input_scaler.transform(_as_row_matrix(inputs, self.input_dimension, "ridge inputs"))
        predictions = self.intercept + x @ self.coefficients
        if not np.isfinite(predictions).all():
            raise NumericalFailure("ridge predictions are nonfinite", "nonfinite_prediction")
        return predictions

    def logpdf(self, inputs: Any, outputs: Any, temperature: float = 1.0) -> np.ndarray:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise NumericalFailure("temperature must be positive and finite", "invalid_temperature")
        y = _as_row_matrix(outputs, self.output_dimension, "ridge outputs")
        means = self.predict(inputs)
        if y.shape[0] != means.shape[0]:
            raise NumericalFailure("ridge output rows do not align", "invalid_shape")
        return _logpdf_cholesky(y, means, self._temperature_factor(temperature))

    def sample_one(self, inputs: Any, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise NumericalFailure("temperature must be positive and finite", "invalid_temperature")
        mean = self.predict(inputs)
        if mean.shape[0] != 1:
            raise NumericalFailure("sample_one requires exactly one input row", "invalid_shape")
        lower = self._temperature_factor(temperature)
        normal = rng.standard_normal(self.output_dimension)
        result = mean[0] + lower @ normal
        if not np.isfinite(result).all():
            raise NumericalFailure("ridge sample is nonfinite", "nonfinite_sample")
        return result

    def rosenblatt(self, inputs: Any, outputs: Any, temperature: float = 1.0, coordinate_order: Sequence[int] | None = None) -> np.ndarray:
        means = self.predict(inputs)
        values = _as_row_matrix(outputs, self.output_dimension, "ridge PIT outputs")
        if means.shape[0] != values.shape[0]:
            raise NumericalFailure("ridge PIT rows do not align", "invalid_shape")
        return gaussian_rosenblatt(means, values, self.covariance, temperature, coordinate_order)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "kind": "gaussian_ridge_v1", "input_scaler": self.input_scaler.to_json_dict(),
            "intercept": self.intercept.tolist(), "coefficients": self.coefficients.tolist(),
            "covariance": self.covariance.tolist(), "regularization": float(self.regularization),
            "residual_mean": self.residual_mean.tolist(), "residual_covariance": self.residual_covariance.tolist(),
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "GaussianRidge":
        if payload.get("kind") != "gaussian_ridge_v1":
            raise NumericalFailure("serialized Ridge kind is unsupported", "invalid_serialization")
        scaler = WeightedScaler.from_json_dict(payload["input_scaler"])
        intercept = np.asarray(payload["intercept"], dtype=np.float64)
        coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        covariance = np.asarray(payload["covariance"], dtype=np.float64)
        residual_mean = np.asarray(payload["residual_mean"], dtype=np.float64)
        residual_covariance = np.asarray(payload["residual_covariance"], dtype=np.float64)
        if intercept.ndim != 1 or coefficients.shape != (scaler.dimension, intercept.size) or covariance.shape != (intercept.size, intercept.size) or residual_mean.shape != intercept.shape or residual_covariance.shape != covariance.shape:
            raise NumericalFailure("serialized Ridge dimensions are inconsistent", "invalid_serialization")
        if not all(np.isfinite(value).all() for value in (intercept, coefficients, residual_mean, residual_covariance)):
            raise NumericalFailure("serialized Ridge contains nonfinite coefficients", "invalid_serialization")
        covariance = _require_spd(covariance, "serialized Ridge")
        residual_covariance = np.asarray(residual_covariance, dtype=np.float64)
        return cls(scaler, intercept, coefficients, covariance, float(payload["regularization"]), residual_mean, residual_covariance)


def fit_gaussian_ridge(inputs: Any, outputs: Any, weights: Any, regularization: float) -> GaussianRidge:
    x = _matrix(inputs, "Ridge input")
    y = _matrix(outputs, "Ridge output")
    if x.shape[0] != y.shape[0] or x.shape[0] <= 1 or not math.isfinite(regularization) or regularization <= 0.0:
        raise NumericalFailure("Ridge fit dimensions or lambda are invalid", "invalid_configuration")
    row_weights = _weights(weights, x.shape[0])
    scaler = WeightedScaler.fit(x, row_weights, "standard_deviation")
    standardized = scaler.transform(x)
    target_mean = np.sum(y * row_weights[:, None], axis=0)
    centered_y = y - target_mean
    gram = standardized.T @ (standardized * row_weights[:, None])
    rhs = standardized.T @ (centered_y * row_weights[:, None])
    penalized = gram + float(regularization) * np.eye(x.shape[1])
    try:
        lower = np.linalg.cholesky((penalized + penalized.T) * 0.5)
        coefficients = _chol_solve(lower, rhs)
    except np.linalg.LinAlgError as error:
        raise NumericalFailure("Ridge normal-equation Cholesky failed", "cholesky_failure") from error
    residuals = y - (target_mean + standardized @ coefficients)
    residual_mean = np.sum(residuals * row_weights[:, None], axis=0)
    centered_residuals = residuals - residual_mean
    raw_covariance = centered_residuals.T @ (centered_residuals * row_weights[:, None])
    covariance = 0.9 * raw_covariance + 0.1 * np.diag(np.diag(raw_covariance)) + 1e-6 * np.eye(y.shape[1])
    covariance = _require_spd(covariance, "fit-only Ridge residual")
    if not np.isfinite(coefficients).all() or not np.isfinite(target_mean).all():
        raise NumericalFailure("Ridge parameters are nonfinite", "nonfinite_prediction")
    return GaussianRidge(scaler, target_mean, coefficients, covariance, float(regularization), residual_mean, raw_covariance)


def gaussian_rosenblatt(means: Any, values: Any, covariance: Any, temperature: float = 1.0, coordinate_order: Sequence[int] | None = None) -> np.ndarray:
    mean_matrix = _matrix(means, "Gaussian Rosenblatt means")
    observed_native = _as_row_matrix(values, mean_matrix.shape[1], "Gaussian Rosenblatt values")
    if observed_native.shape[0] != mean_matrix.shape[0] or not math.isfinite(temperature) or temperature <= 0.0:
        raise NumericalFailure("Gaussian Rosenblatt inputs or temperature are invalid", "invalid_shape")
    dimension = mean_matrix.shape[1]
    order = np.arange(dimension, dtype=np.int64) if coordinate_order is None else np.asarray(coordinate_order, dtype=np.int64)
    if order.shape != (dimension,) or not np.array_equal(np.sort(order), np.arange(dimension)):
        raise NumericalFailure("Gaussian Rosenblatt coordinate order must be a permutation", "invalid_coordinate_order")
    mean_matrix = mean_matrix[:, order]
    observed = observed_native[:, order]
    cov = _require_spd(np.asarray(covariance, dtype=np.float64), "Gaussian Rosenblatt")
    if cov.shape != (dimension, dimension):
        raise NumericalFailure("Gaussian Rosenblatt covariance dimension differs", "invalid_shape")
    cov = cov[np.ix_(order, order)]
    output = np.empty_like(observed)
    for coordinate in range(dimension):
        if coordinate == 0:
            conditional_mean = mean_matrix[:, 0]
            variance = temperature * cov[0, 0]
        else:
            prefix = cov[:coordinate, :coordinate]
            lower = np.linalg.cholesky(_require_spd(prefix, "Gaussian Rosenblatt prefix"))
            cross = cov[coordinate, :coordinate]
            solved = _chol_solve(lower, cross)
            conditional_mean = mean_matrix[:, coordinate] + (observed[:, :coordinate] - mean_matrix[:, :coordinate]) @ solved
            variance = temperature * (cov[coordinate, coordinate] - float(cross @ solved))
        if not math.isfinite(float(variance)) or float(variance) <= 0.0:
            raise NumericalFailure("Gaussian Rosenblatt conditional variance is invalid", "cholesky_failure")
        output[:, coordinate] = ndtr((observed[:, coordinate] - conditional_mean) / math.sqrt(float(variance)))
    if not np.isfinite(output).all():
        raise NumericalFailure("Gaussian Rosenblatt PIT is nonfinite", "nonfinite_score")
    return output

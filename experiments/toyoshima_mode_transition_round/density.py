"""Fixed two-component weighted shrinkage GMMs for conditional joint densities."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import logsumexp, ndtr



ETA_GRID = (0.05, 0.10, 0.25, 0.50, 1.00)
START_SEEDS = tuple(range(8))
MAX_ITERATIONS = 500
CONVERGENCE_TOLERANCE = 1e-8
MIXTURE_WEIGHT_BOUNDS = (0.05, 0.95)


class DensityError(RuntimeError):
    """A density calculation failure with a machine-readable failure status."""

    def __init__(self, message: str, *, status: str = "density_failure", context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def _as_matrix(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise DensityError(f"{name} must be a nonempty 2D array", context={"name": name, "shape": list(array.shape)})
    if not np.isfinite(array).all():
        raise DensityError(f"{name} contains nonfinite values", context={"name": name})
    return array


def _normalized_weights(weights: Any, n_rows: int, name: str = "weights") -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] != n_rows:
        raise DensityError(f"{name} must have one value per row", context={"name": name, "shape": list(array.shape), "rows": int(n_rows)})
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise DensityError(f"{name} must be finite and positive", context={"name": name})
    total = float(np.sum(array))
    if not math.isfinite(total) or total <= 0.0:
        raise DensityError(f"{name} have a nonfinite or nonpositive sum", context={"name": name, "sum": total if math.isfinite(total) else None})
    normalized = array / total
    if not np.isfinite(normalized).all() or np.any(normalized <= 0.0):
        raise DensityError(f"{name} cannot be normalized to finite positive values", context={"name": name})
    return normalized


@dataclass(frozen=True)
class WeightedScaler:
    """Source-only weighted population center and scale; constant coordinates use scale 1."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: Any, weights: Any) -> "WeightedScaler":
        matrix = _as_matrix(values, "values")
        normalized = _normalized_weights(weights, matrix.shape[0])
        mean = np.sum(matrix * normalized[:, None], axis=0)
        centered = matrix - mean
        variance = np.sum((centered * centered) * normalized[:, None], axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(variance).all():
            raise DensityError("nonfinite source weighted mean or variance", status="nonfinite_source_mean_or_variance")
        if np.any(variance < 0.0):
            raise DensityError("negative source weighted population variance", status="nonfinite_source_mean_or_variance")
        scale = np.sqrt(variance)
        scale = np.where(variance == 0.0, 1.0, scale)
        if not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise DensityError("invalid source weighted scale", status="nonfinite_source_mean_or_variance")
        return cls(mean=mean, scale=scale)

    @property
    def dimension(self) -> int:
        return int(self.mean.size)

    @property
    def log_abs_det_jacobian(self) -> float:
        """Log absolute Jacobian determinant from standardized to raw coordinates."""
        return float(np.sum(np.log(self.scale)))

    def transform(self, values: Any) -> np.ndarray:
        matrix = _as_matrix(values, "values")
        if matrix.shape[1] != self.dimension:
            raise DensityError("scaler dimension does not match values", context={"expected": self.dimension, "actual": int(matrix.shape[1])})
        transformed = (matrix - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise DensityError("nonfinite scaled values", context={"dimension": self.dimension})
        return transformed

    def inverse_transform(self, values: Any) -> np.ndarray:
        matrix = _as_matrix(values, "scaled_values")
        if matrix.shape[1] != self.dimension:
            raise DensityError("scaler dimension does not match scaled values", context={"expected": self.dimension, "actual": int(matrix.shape[1])})
        raw = matrix * self.scale + self.mean
        if not np.isfinite(raw).all():
            raise DensityError("nonfinite inverse-scaled values", context={"dimension": self.dimension})
        return raw

    def to_json_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "log_abs_det_jacobian": self.log_abs_det_jacobian}

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "WeightedScaler":
        try:
            json.dumps(payload, allow_nan=False)
            mean = np.asarray(payload["mean"], dtype=np.float64)
            scale = np.asarray(payload["scale"], dtype=np.float64)
        except (TypeError, ValueError, KeyError) as error:
            raise DensityError("invalid weighted scaler JSON parameters") from error
        if mean.ndim != 1 or scale.shape != mean.shape or mean.size == 0:
            raise DensityError("weighted scaler JSON has inconsistent dimensions")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise DensityError("weighted scaler JSON has nonfinite or nonpositive parameters")
        scaler = cls(mean=mean, scale=scale)
        serialized_jacobian = payload.get("log_abs_det_jacobian")
        if serialized_jacobian is not None:
            try:
                jacobian = float(serialized_jacobian)
            except (TypeError, ValueError) as error:
                raise DensityError("weighted scaler JSON has an invalid Jacobian") from error
            if not math.isfinite(jacobian) or not math.isclose(jacobian, scaler.log_abs_det_jacobian, rel_tol=0.0, abs_tol=1e-12):
                raise DensityError("weighted scaler JSON Jacobian does not match its scales")
        return scaler



@dataclass(frozen=True)
class PreparedJoint:
    """Source-standardized joint (X,Y) training data and its source-only weights."""

    joint: np.ndarray
    weights: np.ndarray
    input_scaler: WeightedScaler
    output_scaler: WeightedScaler
    input_dimension: int
    output_dimension: int


def prepare_joint(X: Any, Y: Any, weights: Any, y_scaler: WeightedScaler | None = None) -> PreparedJoint:
    """Standardize source X and Y; pass one shared ``y_scaler`` for Mb/Mt parity."""
    x = _as_matrix(X, "X")
    y = _as_matrix(Y, "Y")
    if x.shape[0] != y.shape[0]:
        raise DensityError("X and Y row counts differ", context={"X_rows": int(x.shape[0]), "Y_rows": int(y.shape[0])})
    normalized = _normalized_weights(weights, x.shape[0])
    x_scaler = WeightedScaler.fit(x, normalized)
    output_scaler = WeightedScaler.fit(y, normalized) if y_scaler is None else y_scaler
    if output_scaler.dimension != y.shape[1]:
        raise DensityError("shared output scaler dimension does not match Y", context={"scaler_dimension": output_scaler.dimension, "Y_dimension": int(y.shape[1])})
    x_scaled = x_scaler.transform(x)
    y_scaled = output_scaler.transform(y)
    joint = np.column_stack((x_scaled, y_scaled))
    if not np.isfinite(joint).all():
        raise DensityError("source-standardized joint data are nonfinite")
    return PreparedJoint(
        joint=joint,
        weights=normalized,
        input_scaler=x_scaler,
        output_scaler=output_scaler,
        input_dimension=int(x.shape[1]),
        output_dimension=int(y.shape[1]),
    )


def _logpdf_from_cholesky(values: np.ndarray, means: np.ndarray, cholesky: np.ndarray) -> np.ndarray:
    """Gaussian log density; means may be shared (d,) or row-specific (n,d)."""
    residual = values - means
    whitened = solve_triangular(cholesky, residual.T, lower=True, check_finite=False).T

    quadratic = np.einsum("ij,ij->i", whitened, whitened)
    dimension = values.shape[1]
    log_determinant = 2.0 * float(np.sum(np.log(np.diag(cholesky))))
    return -0.5 * (dimension * math.log(2.0 * math.pi) + log_determinant + quadratic)


def _joint_log_components(values: np.ndarray, means: np.ndarray, covariances: np.ndarray, mixture_weights: np.ndarray) -> np.ndarray:
    component_logs = np.empty((values.shape[0], 2), dtype=np.float64)
    for component in range(2):
        cholesky = np.linalg.cholesky(covariances[component])
        component_logs[:, component] = math.log(float(mixture_weights[component])) + _logpdf_from_cholesky(values, means[component], cholesky)
    return component_logs


def _weighted_loglikelihood(values: np.ndarray, row_weights: np.ndarray, mixture_weights: np.ndarray, means: np.ndarray, covariances: np.ndarray) -> float:
    component_logs = _joint_log_components(values, means, covariances, mixture_weights)
    result = float(np.sum(row_weights * logsumexp(component_logs, axis=1)))
    if not math.isfinite(result):
        raise DensityError("nonfinite source weighted joint log likelihood", status="gmm_no_valid_start")
    return result


def _regularized_covariance(raw_covariance: np.ndarray, eta: float) -> np.ndarray:
    covariance = (1.0 - eta) * raw_covariance + eta * np.eye(raw_covariance.shape[0], dtype=np.float64)
    covariance = (covariance + covariance.T) / 2.0
    if not np.isfinite(covariance).all():
        raise DensityError("nonfinite shrinkage covariance", status="gmm_no_valid_start")
    np.linalg.cholesky(covariance)
    return covariance


def _initialize_start(values: np.ndarray, row_weights: np.ndarray, eta: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    first_index = int(rng.choice(values.shape[0], p=row_weights))
    first = values[first_index]
    first_distances = np.sum((values - first) ** 2, axis=1)
    second_probabilities = row_weights * first_distances
    probability_sum = float(np.sum(second_probabilities))
    if not math.isfinite(probability_sum) or probability_sum <= 0.0:
        raise DensityError("all weighted k-means++ second-center distances are zero", context={"seed": seed})
    second_index = int(rng.choice(values.shape[0], p=second_probabilities / probability_sum))
    centers = np.stack((first, values[second_index]), axis=0)
    squared_distances = np.sum((values[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    if not np.isfinite(squared_distances).all():
        raise DensityError("nonfinite weighted k-means++ distances", context={"seed": seed})
    assignments = np.argmin(squared_distances, axis=1)
    if np.all(np.min(squared_distances, axis=1) == 0.0):
        raise DensityError("all nearest-center distances are zero", context={"seed": seed})

    dimension = values.shape[1]
    means = np.empty((2, dimension), dtype=np.float64)
    covariances = np.empty((2, dimension, dimension), dtype=np.float64)
    masses = np.empty(2, dtype=np.float64)
    for component in range(2):
        selected = assignments == component
        component_weights = row_weights[selected]
        mass = float(np.sum(component_weights))
        if mass <= 0.0 or not math.isfinite(mass):
            raise DensityError("weighted k-means++ start has an empty hard cluster", context={"seed": seed, "component": component})
        component_values = values[selected]
        mean = np.sum(component_values * component_weights[:, None], axis=0) / mass
        centered = component_values - mean
        raw_covariance = (centered.T @ (centered * component_weights[:, None])) / mass
        means[component] = mean
        covariances[component] = _regularized_covariance(raw_covariance, eta)
        masses[component] = mass
    first_weight = float(np.clip(masses[0] / float(np.sum(masses)), *MIXTURE_WEIGHT_BOUNDS))
    mixture_weights = np.array((first_weight, 1.0 - first_weight), dtype=np.float64)
    return mixture_weights, means, covariances


def _em_start(values: np.ndarray, row_weights: np.ndarray, eta: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    mixture_weights, means, covariances = _initialize_start(values, row_weights, eta, seed)
    converged = False
    iterations = 0
    for iteration in range(1, MAX_ITERATIONS + 1):
        component_logs = _joint_log_components(values, means, covariances, mixture_weights)
        row_log_normalizer = logsumexp(component_logs, axis=1)
        responsibilities = np.exp(component_logs - row_log_normalizer[:, None])
        if not np.isfinite(responsibilities).all():
            raise DensityError("nonfinite log-domain responsibilities", context={"seed": seed, "iteration": iteration})
        weighted_responsibilities = responsibilities * row_weights[:, None]
        masses = np.sum(weighted_responsibilities, axis=0)
        if not np.isfinite(masses).all() or np.any(masses <= 0.0):
            raise DensityError("zero or nonfinite weighted component mass", context={"seed": seed, "iteration": iteration})

        updated_means = np.empty_like(means)
        updated_covariances = np.empty_like(covariances)
        for component in range(2):
            component_weights = weighted_responsibilities[:, component]
            mass = float(masses[component])
            mean = np.sum(values * component_weights[:, None], axis=0) / mass
            centered = values - mean
            raw_covariance = (centered.T @ (centered * component_weights[:, None])) / mass
            updated_means[component] = mean
            updated_covariances[component] = _regularized_covariance(raw_covariance, eta)
        first_weight = float(np.clip(masses[0] / float(np.sum(masses)), *MIXTURE_WEIGHT_BOUNDS))
        updated_weights = np.array((first_weight, 1.0 - first_weight), dtype=np.float64)
        change = max(
            float(np.max(np.abs(updated_weights - mixture_weights))),
            float(np.max(np.abs(updated_means - means))),
            float(np.max(np.abs(updated_covariances - covariances))),
        )
        if not math.isfinite(change):
            raise DensityError("nonfinite fixed-point parameter change", context={"seed": seed, "iteration": iteration})
        mixture_weights, means, covariances = updated_weights, updated_means, updated_covariances
        iterations = iteration
        if change <= CONVERGENCE_TOLERANCE:
            converged = True
            break

    if not np.isfinite(mixture_weights).all() or not np.isfinite(means).all() or not np.isfinite(covariances).all():
        raise DensityError("nonfinite final GMM iterate", context={"seed": seed})
    if np.any(mixture_weights <= 0.0) or not math.isclose(float(np.sum(mixture_weights)), 1.0, rel_tol=0.0, abs_tol=1e-14):
        raise DensityError("invalid final GMM mixture weights", context={"seed": seed})
    for covariance in covariances:
        np.linalg.cholesky(covariance)
    loglikelihood = _weighted_loglikelihood(values, row_weights, mixture_weights, means, covariances)
    start_info = {
        "seed": int(seed),
        "status": "converged" if converged else "not_converged",
        "iterations": int(iterations),
        "converged": bool(converged),
        "source_weighted_joint_loglikelihood": float(loglikelihood),
    }
    return mixture_weights, means, covariances, start_info


@dataclass(frozen=True)
class ConditionalGMM:
    """Selected source-fitted joint GMM with analytic raw-coordinate conditioning."""

    mixture_weights: np.ndarray
    joint_means: np.ndarray
    joint_covariances: np.ndarray
    input_scaler: WeightedScaler
    output_scaler: WeightedScaler
    eta: float
    diagnostics: Mapping[str, Any]

    @property
    def input_dimension(self) -> int:
        return self.input_scaler.dimension

    @property
    def output_dimension(self) -> int:
        return self.output_scaler.dimension

    def conditional(self, X: Any, shift: Any | None = None) -> "ConditionalMixture":
        x = _as_matrix(X, "X")
        if x.shape[1] != self.input_dimension:
            raise DensityError("conditional X has wrong dimension", context={"expected": self.input_dimension, "actual": int(x.shape[1])})
        x_scaled = self.input_scaler.transform(x)
        n_rows = x.shape[0]
        n_x = self.input_dimension
        n_y = self.output_dimension
        component_logs = np.empty((n_rows, 2), dtype=np.float64)
        component_means_scaled = np.empty((n_rows, 2, n_y), dtype=np.float64)
        component_covariances_scaled = np.empty((2, n_y, n_y), dtype=np.float64)
        component_cholesky_scaled = np.empty((2, n_y, n_y), dtype=np.float64)

        for component in range(2):
            mean_x = self.joint_means[component, :n_x]
            mean_y = self.joint_means[component, n_x:]
            covariance = self.joint_covariances[component]
            covariance_xx = covariance[:n_x, :n_x]
            covariance_xy = covariance[:n_x, n_x:]
            covariance_yx = covariance[n_x:, :n_x]
            covariance_yy = covariance[n_x:, n_x:]
            cholesky_xx = np.linalg.cholesky(covariance_xx)
            component_logs[:, component] = math.log(float(self.mixture_weights[component])) + _logpdf_from_cholesky(
                x_scaled, mean_x, cholesky_xx
            )
            regression = cho_solve((cholesky_xx, True), covariance_xy, check_finite=False)

            component_means_scaled[:, component, :] = mean_y + (x_scaled - mean_x) @ regression
            conditional_covariance = covariance_yy - covariance_yx @ regression
            conditional_covariance = (conditional_covariance + conditional_covariance.T) / 2.0
            if not np.isfinite(conditional_covariance).all():
                raise DensityError("nonfinite conditional covariance", context={"component": component})
            cholesky_y = np.linalg.cholesky(conditional_covariance)
            component_covariances_scaled[component] = conditional_covariance
            component_cholesky_scaled[component] = cholesky_y

        log_normalizer = logsumexp(component_logs, axis=1)
        if not np.isfinite(log_normalizer).all():
            raise DensityError("nonfinite conditional mixture normalizer", status="nonfinite_conditional_log_density")
        log_posterior_weights = component_logs - log_normalizer[:, None]
        posterior_weights = np.exp(log_posterior_weights)
        if not np.isfinite(posterior_weights).all():
            raise DensityError("nonfinite conditional mixture weights", status="nonfinite_conditional_log_density")


        if shift is None:
            raw_shift = np.zeros((n_rows, n_y), dtype=np.float64)
        else:
            raw_shift = np.asarray(shift, dtype=np.float64)
            if raw_shift.ndim == 1 and raw_shift.shape == (n_y,):
                raw_shift = np.broadcast_to(raw_shift, (n_rows, n_y)).copy()
            if raw_shift.shape != (n_rows, n_y) or not np.isfinite(raw_shift).all():
                raise DensityError("shift must be a finite output vector or one vector per X row", context={"shape": list(raw_shift.shape), "rows": n_rows, "output_dimension": n_y})

        raw_means = component_means_scaled * self.output_scaler.scale[None, None, :] + self.output_scaler.mean[None, None, :] + raw_shift[:, None, :]
        raw_covariances = component_covariances_scaled * self.output_scaler.scale[None, :, None] * self.output_scaler.scale[None, None, :]
        if not np.isfinite(raw_means).all() or not np.isfinite(raw_covariances).all():
            raise DensityError("nonfinite raw-coordinate conditional distribution", status="nonfinite_conditional_log_density")
        return ConditionalMixture(
            weights=posterior_weights,
            _log_weights=log_posterior_weights,
            means=raw_means,
            covariances=raw_covariances,
            _means_scaled=component_means_scaled,
            _cholesky_scaled=component_cholesky_scaled,
            _shift=raw_shift,
            _output_scaler=self.output_scaler,
        )


    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema": "weighted_shrinkage_conditional_gmm_v1",
            "component_count": 2,
            "eta": float(self.eta),
            "mixture_weights": self.mixture_weights.tolist(),
            "standardized_joint_means": self.joint_means.tolist(),
            "standardized_joint_covariances": self.joint_covariances.tolist(),
            "input_scaler": self.input_scaler.to_json_dict(),
            "output_scaler": self.output_scaler.to_json_dict(),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "ConditionalGMM":
        if not isinstance(payload, Mapping):
            raise DensityError("serialized model must be a JSON object", status="invalid_serialized_model")
        try:
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise DensityError("serialized model contains non-JSON or nonfinite values", status="invalid_serialized_model") from error
        if payload.get("schema") != "weighted_shrinkage_conditional_gmm_v1" or payload.get("component_count") != 2:
            raise DensityError("serialized model schema or component count is unsupported", status="invalid_serialized_model")
        try:
            eta = float(payload["eta"])
            mixture_weights = np.asarray(payload["mixture_weights"], dtype=np.float64)
            joint_means = np.asarray(payload["standardized_joint_means"], dtype=np.float64)
            joint_covariances = np.asarray(payload["standardized_joint_covariances"], dtype=np.float64)
            input_scaler = WeightedScaler.from_json_dict(payload["input_scaler"])
            output_scaler = WeightedScaler.from_json_dict(payload["output_scaler"])
            diagnostics = payload["diagnostics"]
        except (TypeError, ValueError, KeyError) as error:
            raise DensityError("serialized model parameters are malformed", status="invalid_serialized_model") from error
        dimension = input_scaler.dimension + output_scaler.dimension
        if eta not in ETA_GRID or mixture_weights.shape != (2,) or np.any(mixture_weights <= 0.0):
            raise DensityError("serialized model has invalid eta or mixture weights", status="invalid_serialized_model")
        if not math.isclose(float(np.sum(mixture_weights)), 1.0, rel_tol=0.0, abs_tol=1e-14):
            raise DensityError("serialized model mixture weights do not sum to one", status="invalid_serialized_model")
        if joint_means.shape != (2, dimension) or joint_covariances.shape != (2, dimension, dimension):
            raise DensityError("serialized model joint parameter dimensions do not match scalers", status="invalid_serialized_model")
        if not np.isfinite(mixture_weights).all() or not np.isfinite(joint_means).all() or not np.isfinite(joint_covariances).all():
            raise DensityError("serialized model parameters contain nonfinite values", status="invalid_serialized_model")
        for covariance in joint_covariances:
            if not np.array_equal(covariance, covariance.T):
                raise DensityError("serialized model covariance is not symmetric", status="invalid_serialized_model")
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as error:
                raise DensityError("serialized model covariance is not positive definite", status="invalid_serialized_model") from error
        if not isinstance(diagnostics, Mapping):
            raise DensityError("serialized model diagnostics must be a JSON object", status="invalid_serialized_model")
        return cls(
            mixture_weights=mixture_weights,
            joint_means=joint_means,
            joint_covariances=joint_covariances,
            input_scaler=input_scaler,
            output_scaler=output_scaler,
            eta=eta,
            diagnostics=dict(diagnostics),
        )



def fit_prepared(prepared: PreparedJoint, eta: float) -> ConditionalGMM:
    """Fit all eight frozen PCG64 starts and select by weighted source joint log likelihood."""
    if not isinstance(prepared, PreparedJoint):
        raise DensityError("fit_prepared requires PreparedJoint data")
    eta_value = float(eta)
    if eta_value not in ETA_GRID:
        raise DensityError("eta is not on the frozen shrinkage grid", context={"eta": eta_value, "allowed": list(ETA_GRID)})
    if prepared.joint.ndim != 2 or prepared.joint.shape[1] != prepared.input_dimension + prepared.output_dimension:
        raise DensityError("prepared joint data have inconsistent dimensions")
    if not np.isfinite(prepared.joint).all():
        raise DensityError("prepared joint data contain nonfinite values")
    row_weights = _normalized_weights(prepared.weights, prepared.joint.shape[0])

    valid: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    start_diagnostics: list[dict[str, Any]] = []
    for seed in START_SEEDS:
        try:
            mixture_weights, means, covariances, info = _em_start(prepared.joint, row_weights, eta_value, seed)
            valid.append((seed, float(info["source_weighted_joint_loglikelihood"]), mixture_weights, means, covariances, info))
            start_diagnostics.append(info)
        except (DensityError, np.linalg.LinAlgError, FloatingPointError) as error:
            if isinstance(error, DensityError):
                reason = str(error)
                context = error.context
            else:
                reason = str(error)
                context = {}
            start_diagnostics.append({"seed": int(seed), "status": "invalid", "iterations": None, "converged": False, "reason": reason, "context": context})

    if not valid:
        raise DensityError(
            "all eight fixed weighted shrinkage-EM starts are invalid",
            status="gmm_no_valid_start",
            context={"eta": eta_value, "starts": start_diagnostics},
        )
    # Iteration order is ascending seed and exact ties retain the lower seed.
    selected = valid[0]
    for candidate in valid[1:]:
        if candidate[1] > selected[1]:
            selected = candidate
    seed, loglikelihood, mixture_weights, means, covariances, selected_info = selected
    diagnostics = {
        "status": "ok",
        "eta": eta_value,
        "selected_seed": int(seed),
        "selected_start_status": selected_info["status"],
        "selected_start_iterations": int(selected_info["iterations"]),
        "selected_source_weighted_joint_loglikelihood": float(loglikelihood),
        "valid_start_count": len(valid),
        "invalid_start_count": len(START_SEEDS) - len(valid),
        "starts": start_diagnostics,
        "selection_rule": "maximum source-weighted standardized joint log likelihood; exact ties retain lowest seed",
        "convergence_rule": "max absolute full-parameter change <= 1e-8 after a complete update; cap 500; finite SPD cap iterates remain valid",
    }
    return ConditionalGMM(
        mixture_weights=mixture_weights,
        joint_means=means,
        joint_covariances=covariances,
        input_scaler=prepared.input_scaler,
        output_scaler=prepared.output_scaler,
        eta=eta_value,
        diagnostics=diagnostics,
    )


@dataclass(frozen=True)
class ConditionalMixture:
    """Analytic row-wise conditional Gaussian mixture, represented in raw output units."""

    weights: np.ndarray
    _log_weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    _means_scaled: np.ndarray
    _cholesky_scaled: np.ndarray
    _shift: np.ndarray
    _output_scaler: WeightedScaler


    @property
    def mean(self) -> np.ndarray:
        return np.sum(self.weights[:, :, None] * self.means, axis=1)

    def logpdf(self, Y: Any) -> np.ndarray:
        y = _as_matrix(Y, "Y")
        if y.shape != (self.weights.shape[0], self._output_scaler.dimension):
            raise DensityError("Y shape does not match conditional mixture", context={"expected": [int(self.weights.shape[0]), self._output_scaler.dimension], "actual": list(y.shape)})
        y_scaled = self._output_scaler.transform(y - self._shift)
        component_logs = np.empty_like(self.weights)

        for component in range(2):
            component_logs[:, component] = self._log_weights[:, component] + _logpdf_from_cholesky(
                y_scaled, self._means_scaled[:, component, :], self._cholesky_scaled[component]
            )

        log_density_scaled = logsumexp(component_logs, axis=1)
        # Convert from standardized target coordinates to raw coordinates.
        log_density_raw = log_density_scaled - self._output_scaler.log_abs_det_jacobian
        if not np.isfinite(log_density_raw).all():
            raise DensityError("nonfinite raw conditional log density", status="nonfinite_conditional_log_density")
        return log_density_raw

    def marginal_interval(self, level: float) -> np.ndarray:
        """Central marginal interval, shape (rows, output_dimension, 2), via fixed 64-step bisection."""
        central_level = float(level)
        if not math.isfinite(central_level) or not (0.0 < central_level < 1.0):
            raise DensityError("interval level must be finite and strictly between zero and one", context={"level": central_level if math.isfinite(central_level) else None})
        lower_probability = (1.0 - central_level) / 2.0
        upper_probability = 1.0 - lower_probability
        probabilities = np.array([lower_probability, upper_probability], dtype=np.float64)
        n_rows, _, n_outputs = self.means.shape
        component_sd = np.sqrt(np.diagonal(self.covariances, axis1=1, axis2=2))
        lower_bound = np.min(self.means - 10.0 * component_sd[None, :, :], axis=1)
        upper_bound = np.max(self.means + 10.0 * component_sd[None, :, :], axis=1)
        left = np.broadcast_to(lower_bound[:, :, None], (n_rows, n_outputs, 2)).copy()
        right = np.broadcast_to(upper_bound[:, :, None], (n_rows, n_outputs, 2)).copy()
        component_means = self.means[:, :, :, None]
        component_sd_for_cdf = component_sd[None, :, :, None]
        component_weights = self.weights[:, :, None, None]
        for _ in range(64):
            midpoint = left + (right - left) / 2.0
            component_cdf = ndtr((midpoint[:, None, :, :] - component_means) / component_sd_for_cdf)
            mixture_cdf = np.sum(component_weights * component_cdf, axis=1)
            below_quantile = mixture_cdf < probabilities[None, None, :]
            left = np.where(below_quantile, midpoint, left)
            right = np.where(below_quantile, right, midpoint)
        intervals = left + (right - left) / 2.0
        if not np.isfinite(intervals).all():
            raise DensityError("nonfinite marginal interval endpoints", status="nonfinite_conditional_log_density")
        return intervals

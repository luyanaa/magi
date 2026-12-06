"""Fixed weighted multi-output ridge correction for H_mean.

Pure numeric module: no file access and no dataset knowledge.  It implements
exactly the frozen estimator

    min_{b0, beta}  sum_i w_i ||u_z,i - b0 - beta^T x_z,i||^2
                    + lambda ||beta||_F^2,        lambda = 0.1

with an unpenalized intercept, solved through the penalized normal equations via
Cholesky.  Feature and output coordinates are standardized by weighted
population mean/SD first; a coordinate with exactly zero weighted variance keeps
scale 1 and stays in the model.  The penalty is never scaled by the row count
and the intercept column is never penalized.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

LAMBDA = 0.1


class RidgeError(RuntimeError):
    """A ridge-fit contract violation with a machine-readable status."""

    def __init__(self, message: str, *, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = str(status)
        self.context = dict(context or {})


def _as_matrix(values: Any, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise RidgeError(f"{name} must be a 2-D matrix", status="invalid_matrix",
                         context={"name": name, "shape": list(matrix.shape)})
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise RidgeError(f"{name} must be non-empty", status="invalid_matrix",
                         context={"name": name, "shape": list(matrix.shape)})
    if not np.isfinite(matrix).all():
        raise RidgeError(f"{name} contains non-finite values", status="nonfinite_input",
                         context={"name": name, "shape": list(matrix.shape)})
    return matrix


def _normalized_weights(weights: Any, n_rows: int) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] != n_rows:
        raise RidgeError("weights must have one value per row", status="invalid_weights",
                         context={"shape": list(array.shape), "rows": int(n_rows)})
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise RidgeError("weights must be finite and strictly positive",
                         status="invalid_weights", context={"rows": int(n_rows)})
    total = float(array.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise RidgeError("weights must have a finite positive sum",
                         status="invalid_weights", context={"sum": total})
    return array / total


@dataclass(frozen=True)
class WeightedStandardizer:
    """Weighted population center and scale; constant coordinates keep scale 1."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: Any, weights: Any) -> "WeightedStandardizer":
        matrix = _as_matrix(values, "values")
        normalized = _normalized_weights(weights, matrix.shape[0])
        mean = np.sum(matrix * normalized[:, None], axis=0)
        centered = matrix - mean
        variance = np.sum((centered * centered) * normalized[:, None], axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(variance).all():
            raise RidgeError("non-finite weighted mean or variance",
                             status="nonfinite_standardizer")
        # A literal constant column (every stored value identical) keeps its own
        # value as center and scale 1, which removes the weighted-mean rounding
        # residual exactly.  Any genuinely non-zero variance keeps its true SD,
        # however small: there is no epsilon floor and no near-constant rule.
        constant = np.all(matrix == matrix[0:1, :], axis=0)
        mean = np.where(constant, matrix[0, :], mean)
        variance = np.where(constant, 0.0, variance)
        if np.any(variance < 0.0):
            raise RidgeError("negative weighted population variance",
                             status="nonfinite_standardizer")
        scale = np.where(constant, 1.0, np.sqrt(variance))
        if not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise RidgeError("invalid weighted scale", status="nonfinite_standardizer")
        return cls(mean=mean.copy(), scale=scale.copy())

    @property
    def dimension(self) -> int:
        return int(self.mean.size)

    def transform(self, values: Any) -> np.ndarray:
        matrix = _as_matrix(values, "values")
        if matrix.shape[1] != self.dimension:
            raise RidgeError("value dimension disagrees with the standardizer",
                             status="dimension_mismatch",
                             context={"expected": self.dimension,
                                      "actual": int(matrix.shape[1])})
        return (matrix - self.mean[None, :]) / self.scale[None, :]

    def inverse(self, values: Any) -> np.ndarray:
        matrix = _as_matrix(values, "values")
        if matrix.shape[1] != self.dimension:
            raise RidgeError("value dimension disagrees with the standardizer",
                             status="dimension_mismatch",
                             context={"expected": self.dimension,
                                      "actual": int(matrix.shape[1])})
        return matrix * self.scale[None, :] + self.mean[None, :]

    def to_json_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "WeightedStandardizer":
        mean = np.asarray(payload["mean"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        if mean.ndim != 1 or scale.shape != mean.shape or not np.isfinite(
                np.concatenate([mean, scale])).all():
            raise RidgeError("invalid serialized standardizer",
                             status="invalid_serialized_ridge")
        return cls(mean=mean.copy(), scale=scale.copy())


def solve_penalized_least_squares(
    design: Any,
    targets: Any,
    weights: Any,
    lam: float,
    penalized: Any,
) -> dict[str, Any]:
    """Solve ``min_B sum_i w_i ||t_i - d_i B||^2 + lam ||B_pen||^2``.

    ``design`` includes any intercept column; ``penalized`` marks the coefficient
    rows that receive the ridge penalty.  Returns the coefficient matrix plus the
    realized objective so callers can assert the algebra independently.
    """
    d = _as_matrix(design, "design")
    t = _as_matrix(targets, "targets")
    if d.shape[0] != t.shape[0]:
        raise RidgeError("design and targets disagree on rows",
                         status="dimension_mismatch")
    w = _normalized_weights(weights, d.shape[0])
    mask = np.asarray(penalized, dtype=bool)
    if mask.shape != (d.shape[1],):
        raise RidgeError("penalized mask must mark one entry per design column",
                         status="invalid_penalty_mask")
    penalty = float(lam)
    if not math.isfinite(penalty) or penalty < 0.0:
        raise RidgeError("penalty must be finite and non-negative",
                         status="invalid_penalty")
    weighted_design = d * w[:, None]
    lhs = d.T @ weighted_design
    lhs = lhs + np.diag(np.where(mask, penalty, 0.0))
    rhs = d.T @ (t * w[:, None])
    lhs = (lhs + lhs.T) / 2.0
    try:
        cholesky = np.linalg.cholesky(lhs)
    except np.linalg.LinAlgError as error:
        raise RidgeError("penalized normal-equation matrix is not positive definite",
                         status="ridge_not_positive_definite",
                         context={"columns": int(d.shape[1]), "lambda": penalty}) from error
    coefficients = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, rhs))
    if not np.isfinite(coefficients).all():
        raise RidgeError("non-finite ridge coefficients", status="nonfinite_ridge")
    residual = t - d @ coefficients
    squared = np.sum(residual * residual, axis=1)
    objective = float(np.sum(w * squared)) + penalty * float(
        np.sum(coefficients[mask] ** 2))
    return {
        "coefficients": coefficients,
        "objective": objective,
        "penalty": penalty,
        "penalized": mask.tolist(),
        "weight_sum": 1.0,
        "rows": int(d.shape[0]),
    }


@dataclass(frozen=True)
class RidgeModel:
    """Fitted weighted ridge in standardized coordinates with raw predictors."""

    feature: WeightedStandardizer
    output: WeightedStandardizer
    coefficients: np.ndarray
    lam: float
    diagnostics: Mapping[str, Any]

    @property
    def slopes(self) -> np.ndarray:
        return self.coefficients[1:]

    @property
    def intercept(self) -> np.ndarray:
        return self.coefficients[0]

    def predict_raw(self, values: Any) -> np.ndarray:
        """Raw-coordinate correction for raw feature rows."""
        matrix = _as_matrix(values, "values")
        standardized = self.feature.transform(matrix)
        predicted = self.intercept[None, :] + standardized @ self.slopes
        return self.output.inverse(predicted)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema": "toyoshima_residual_cards_ridge_v1",
            "lambda": float(self.lam),
            "feature": self.feature.to_json_dict(),
            "output": self.output.to_json_dict(),
            "coefficients": self.coefficients.tolist(),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "RidgeModel":
        if payload.get("schema") != "toyoshima_residual_cards_ridge_v1":
            raise RidgeError("unexpected ridge schema", status="invalid_serialized_ridge")
        coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        if coefficients.ndim != 2 or not np.isfinite(coefficients).all():
            raise RidgeError("invalid serialized ridge coefficients",
                             status="invalid_serialized_ridge")
        return cls(
            feature=WeightedStandardizer.from_json_dict(payload["feature"]),
            output=WeightedStandardizer.from_json_dict(payload["output"]),
            coefficients=coefficients,
            lam=float(payload["lambda"]),
            diagnostics=dict(payload.get("diagnostics", {})),
        )


def fit_weighted_ridge(
    features: Any,
    targets: Any,
    weights: Any,
    lam: float = LAMBDA,
) -> RidgeModel:
    """Fit the frozen fixed-lambda ridge on source rows.

    Features and residual outputs are standardized with the same source weights;
    the intercept is unpenalized and the slopes receive ``lam`` exactly once.
    """
    x = _as_matrix(features, "features")
    u = _as_matrix(targets, "targets")
    if x.shape[0] != u.shape[0]:
        raise RidgeError("features and targets disagree on rows",
                         status="dimension_mismatch")
    w = _normalized_weights(weights, x.shape[0])
    feature_scaler = WeightedStandardizer.fit(x, w)
    output_scaler = WeightedStandardizer.fit(u, w)
    design = np.concatenate(
        [np.ones((x.shape[0], 1), dtype=np.float64), feature_scaler.transform(x)],
        axis=1)
    penalized = np.concatenate([[False], np.ones(design.shape[1] - 1, dtype=bool)])
    solved = solve_penalized_least_squares(
        design, output_scaler.transform(u), w, lam, penalized)
    return RidgeModel(
        feature=feature_scaler,
        output=output_scaler,
        coefficients=solved["coefficients"],
        lam=float(lam),
        diagnostics={
            "objective": solved["objective"],
            "rows": solved["rows"],
            "weight_sum": solved["weight_sum"],
            "penalized": solved["penalized"],
            "feature_dimension": int(x.shape[1]),
            "output_dimension": int(u.shape[1]),
            "lambda_penalized_rows": 1,
            "intercept_penalized": False,
        },
    )

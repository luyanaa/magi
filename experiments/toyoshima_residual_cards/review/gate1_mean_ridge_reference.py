"""Independent synthetic-only weighted-ridge reference for H_mean Gate 1.

This deliberately imports no experiment/producer code. It implements the frozen
weighted, standardized, multi-output ridge objective two ways: augmented WLS and
its KKT normal equations. Running this file uses only deterministic synthetic
arrays and prints a compact numerical certificate.
"""
from __future__ import annotations

import json

import numpy as np

RIDGE_LAMBDA = 0.1


def fit_reference(features: np.ndarray, residuals: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray | float | int]:
    """Fit the frozen weighted ridge and return independent solver diagnostics."""
    x = np.asarray(features, dtype=np.float64)
    u = np.asarray(residuals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or u.ndim != 2 or w.ndim != 1:
        raise ValueError("features/residuals must be matrices and weights a vector")
    n, p = x.shape
    if u.shape[0] != n or w.shape[0] != n or n <= p:
        raise ValueError("incompatible or undersized synthetic/source stack")
    if not (np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(w).all()):
        raise ValueError("reference accepts finite inputs only")
    if np.any(w <= 0.0):
        raise ValueError("all registered source-row weights must be positive")
    w = w / w.sum()

    x_mean = w @ x
    x_constant = np.all(x == x[0], axis=0)
    x_mean[x_constant] = x[0, x_constant]  # exact constant columns have this exact weighted mean
    x_var = w @ ((x - x_mean) ** 2)
    x_sd = np.sqrt(x_var)
    x_sd[x_constant] = 0.0  # exact equality, not a small-variance threshold
    x_scale = np.where(x_sd == 0.0, 1.0, x_sd)  # retain exact-zero-SD columns
    u_mean = w @ u
    u_constant = np.all(u == u[0], axis=0)
    u_mean[u_constant] = u[0, u_constant]
    u_var = w @ ((u - u_mean) ** 2)
    u_sd = np.sqrt(u_var)
    u_sd[u_constant] = 0.0
    u_scale = np.where(u_sd == 0.0, 1.0, u_sd)
    x_z = (x - x_mean) / x_scale
    u_z = (u - u_mean) / u_scale

    design = np.column_stack((np.ones(n, dtype=np.float64), x_z))
    sqrt_w = np.sqrt(w)
    penalty_rows = np.zeros((p, p + 1), dtype=np.float64)
    penalty_rows[:, 1:] = np.eye(p, dtype=np.float64)  # intercept column is unpenalized
    augmented_design = np.vstack((sqrt_w[:, None] * design, np.sqrt(RIDGE_LAMBDA) * penalty_rows))
    augmented_response = np.vstack((sqrt_w[:, None] * u_z, np.zeros((p, u.shape[1]))))
    theta_wls = np.linalg.lstsq(augmented_design, augmented_response, rcond=None)[0]

    penalty = np.diag(np.r_[0.0, np.full(p, RIDGE_LAMBDA)])
    normal_matrix = design.T @ (w[:, None] * design) + penalty
    normal_rhs = design.T @ (w[:, None] * u_z)
    theta_kkt = np.linalg.solve(normal_matrix, normal_rhs)
    kkt_gradient = normal_matrix @ theta_wls - normal_rhs

    prediction_z = design @ theta_wls
    prediction = u_mean + u_scale * prediction_z
    source_residual = u - prediction
    return {
        "weights": w,
        "x_mean": x_mean,
        "x_scale": x_scale,
        "u_mean": u_mean,
        "u_scale": u_scale,
        "x_z": x_z,
        "u_z": u_z,
        "theta_wls": theta_wls,
        "theta_kkt": theta_kkt,
        "prediction": prediction,
        "objective": float(np.sum(w[:, None] * (u_z - prediction_z) ** 2) + RIDGE_LAMBDA * np.sum(theta_wls[1:] ** 2)),
        "kkt_gradient_inf": float(np.max(np.abs(kkt_gradient))),
        "wls_kkt_theta_inf": float(np.max(np.abs(theta_wls - theta_kkt))),
        "weighted_residual_sum": w @ source_residual,
        "retained_feature_count": int(x_z.shape[1]),
    }


def row_mse2(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Raw-coordinate, per-row MSE2=||prediction-target||^2/2."""
    pred = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if pred.shape != y.shape or pred.ndim != 2:
        raise ValueError("prediction and target must be identically shaped matrices")
    return 0.5 * np.sum((pred - y) ** 2, axis=1)


def synthetic_probe() -> dict[str, object]:
    """Exercise nonuniform weights, zero-variance retention, intercept, and scaling."""
    t = np.arange(9, dtype=np.float64)
    features = np.column_stack((t - 3.0, np.array([0, 1, -1, 2, 0, -2, 1, 3, -1.0]), np.full(9, 4.25)))
    residuals = np.column_stack((
        0.7 + 0.35 * t - 0.4 * np.array([0, 1, -1, 2, 0, -2, 1, 3, -1.0]) + np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.2, -0.3, 0.1, -0.1]),
        -0.5 + 0.15 * t + 0.6 * np.array([0, 1, -1, 2, 0, -2, 1, 3, -1.0]) + np.array([-0.1, 0.1, 0.2, -0.2, 0.0, 0.1, -0.1, 0.2, -0.2]),
    ))
    weights = np.array([1, 2, 1, 5, 3, 8, 2, 7, 4], dtype=np.float64)
    fitted = fit_reference(features, residuals, weights)

    assert fitted["retained_feature_count"] == 3
    assert fitted["x_scale"][2] == 1.0
    assert np.all(fitted["x_z"][:, 2] == 0.0)
    assert fitted["kkt_gradient_inf"] < 1e-11
    assert fitted["wls_kkt_theta_inf"] < 1e-11
    assert np.max(np.abs(fitted["weighted_residual_sum"])) < 1e-11

    constant_output = np.column_stack((residuals[:, 0], np.full(9, 2.25)))
    constant_fit = fit_reference(features, constant_output, weights)
    assert constant_fit["u_scale"][1] == 1.0
    assert np.max(np.abs(constant_fit["prediction"][:, 1] - 2.25)) < 1e-12
    assert np.max(np.abs(constant_fit["weighted_residual_sum"])) < 1e-11

    return {
        "synthetic_only": True,
        "rows": int(features.shape[0]),
        "nonuniform_weights_normalized_sum": float(fitted["weights"].sum()),
        "fixed_lambda": RIDGE_LAMBDA,
        "retained_feature_count_including_zero_variance": fitted["retained_feature_count"],
        "zero_variance_feature_scale": float(fitted["x_scale"][2]),
        "augmented_wls_vs_kkt_max_abs_theta_difference": fitted["wls_kkt_theta_inf"],
        "kkt_gradient_inf_norm": fitted["kkt_gradient_inf"],
        "weighted_raw_residual_sums": fitted["weighted_residual_sum"].tolist(),
        "objective": fitted["objective"],
        "zero_sd_output_scale": float(constant_fit["u_scale"][1]),
        "constant_output_max_abs_prediction_error": float(np.max(np.abs(constant_fit["prediction"][:, 1] - 2.25))),
    }


if __name__ == "__main__":
    print(json.dumps(synthetic_probe(), sort_keys=True, indent=2))

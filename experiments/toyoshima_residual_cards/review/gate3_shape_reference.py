"""Synthetic-only independent numeric reference for the frozen H_shape Gate 3.

Expected Gaussian, log-sum-exp, E-step and forced-zero M-step values below are
implemented here with NumPy formulas, never by calling the shape producer. The
producer module is used only as the actual side of explicit comparisons.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from experiments.toyoshima_residual_cards.mean.model import WeightedStandardizer
from experiments.toyoshima_residual_cards.shape import model as actual_shape

CHECKS: dict[str, dict[str, Any]] = {}


def _check(name: str, ok: bool, evidence: Any) -> None:
    CHECKS[name] = {"passed": bool(ok), "evidence": evidence}
    if not ok:
        raise AssertionError(f"{name} failed: {evidence!r}")


def _logsumexp(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    peak = np.max(values, axis=axis, keepdims=True)
    answer = peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))
    return np.squeeze(answer, axis=axis)


def _log_normal(values: np.ndarray, mean: np.ndarray,
                covariance: np.ndarray) -> np.ndarray:
    """Independent multivariate Gaussian log density via Cholesky."""
    z = np.asarray(values, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    lower = np.linalg.cholesky(cov)
    difference = z - mu[None, :]
    whitened = np.linalg.solve(lower, difference.T).T
    logdet = 2.0 * np.log(np.diag(lower)).sum()
    d = mu.size
    return -0.5 * (d * math.log(2.0 * math.pi) + logdet
                   + np.sum(whitened * whitened, axis=1))


def _log_gate(pi: np.ndarray, mu_x: np.ndarray, cov_xx: np.ndarray,
              x: np.ndarray, feature_mean: np.ndarray,
              feature_scale: np.ndarray) -> np.ndarray:
    x_z = (np.asarray(x, dtype=np.float64) - feature_mean[None, :]) / feature_scale[None, :]
    joint_x = np.column_stack([
        math.log(float(pi[k])) + _log_normal(x_z, mu_x[k], cov_xx[k])
        for k in range(len(pi))
    ])
    return joint_x - _logsumexp(joint_x, axis=1)[:, None]


def reference_log_density(
    pi: np.ndarray, mu_x: np.ndarray, cov_xx: np.ndarray,
    cov_ee: np.ndarray, feature_mean: np.ndarray, feature_scale: np.ndarray,
    output_scale: np.ndarray, x: np.ndarray, errors_raw: np.ndarray,
) -> np.ndarray:
    """Raw conditional log q(e|x), with forced-zero error means and Jacobian."""
    log_gate = _log_gate(pi, mu_x, cov_xx, x, feature_mean, feature_scale)
    e_z = np.asarray(errors_raw, dtype=np.float64) / output_scale[None, :]
    log_components = np.column_stack([
        _log_normal(e_z, np.zeros(e_z.shape[1], dtype=np.float64), cov_ee[k])
        for k in range(len(pi))
    ])
    return _logsumexp(log_gate + log_components, axis=1) - float(np.log(output_scale).sum())


def reference_conditional_covariance(
    pi: np.ndarray, mu_x: np.ndarray, cov_xx: np.ndarray,
    cov_ee: np.ndarray, feature_mean: np.ndarray, feature_scale: np.ndarray,
    output_scale: np.ndarray, x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return independently calculated gate weights and raw covariance."""
    log_gate = _log_gate(pi, mu_x, cov_xx, x, feature_mean, feature_scale)
    gates = np.exp(log_gate)
    standardized = np.einsum("nk,kij->nij", gates, cov_ee)
    raw = standardized * output_scale[None, :, None] * output_scale[None, None, :]
    return gates, raw


def reference_zero_centered_rms(errors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    e = np.asarray(errors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.sqrt(np.sum(w[:, None] * e * e, axis=0))


def reference_standardize(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted population standardization for a nonconstant synthetic vector."""
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mean = w @ x
    scale = np.sqrt(w @ ((x - mean) ** 2))
    return (x - mean) / scale, np.atleast_1d(mean), np.atleast_1d(scale)


def reference_estep(pi: np.ndarray, mu_x: np.ndarray, cov_xx: np.ndarray,
                    cov_ee: np.ndarray, x_z: np.ndarray,
                    e_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent product-joint E-step; every component error mean is zero."""
    zero = np.zeros(e_z.shape[1], dtype=np.float64)
    joint = np.column_stack([
        math.log(float(pi[k]))
        + _log_normal(x_z, mu_x[k], cov_xx[k])
        + _log_normal(e_z, zero, cov_ee[k])
        for k in range(len(pi))
    ])
    normalizer = _logsumexp(joint, axis=1)
    return np.exp(joint - normalizer[:, None]), normalizer


def reference_mstep(
    responsibilities: np.ndarray, x_z: np.ndarray, e_z: np.ndarray,
    weights: np.ndarray, eta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent weighted M-step with forced-zero E second moments."""
    gamma = np.asarray(responsibilities, dtype=np.float64)
    x = np.asarray(x_z, dtype=np.float64)
    e = np.asarray(e_z, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mass = np.sum(w[:, None] * gamma, axis=0)
    pi = mass / mass.sum()
    pi[0] = min(max(float(pi[0]), 0.05), 0.95)
    pi[1] = 1.0 - pi[0]
    mu = np.empty((gamma.shape[1], x.shape[1]), dtype=np.float64)
    cov_xx = np.empty((gamma.shape[1], x.shape[1], x.shape[1]), dtype=np.float64)
    cov_ee = np.empty((gamma.shape[1], e.shape[1], e.shape[1]), dtype=np.float64)
    for k in range(gamma.shape[1]):
        local = w * gamma[:, k]
        mu[k] = np.sum(local[:, None] * x, axis=0) / mass[k]
        dx = x - mu[k][None, :]
        raw_xx = np.einsum("i,ij,ik->jk", local, dx, dx) / mass[k]
        raw_ee = np.einsum("i,ij,ik->jk", local, e, e) / mass[k]
        cov_xx[k] = (1.0 - eta) * raw_xx + eta * np.eye(x.shape[1])
        cov_ee[k] = (1.0 - eta) * raw_ee + eta * np.eye(e.shape[1])
    return pi, mu, cov_xx, cov_ee


def make_actual_mixture(pi: np.ndarray, mu_x: np.ndarray,
                        cov_xx: np.ndarray, cov_ee: np.ndarray,
                        output_scale: np.ndarray, *, eta: float = 0.25,
                        feature_mean: np.ndarray | None = None,
                        feature_scale: np.ndarray | None = None):
    dim = np.asarray(mu_x).shape[1]
    mean = np.zeros(dim) if feature_mean is None else np.asarray(feature_mean, dtype=np.float64)
    scale = np.ones(dim) if feature_scale is None else np.asarray(feature_scale, dtype=np.float64)
    return actual_shape.ShapeMixture(
        pi=np.asarray(pi, dtype=np.float64),
        mu_x=np.asarray(mu_x, dtype=np.float64),
        cov_xx=np.asarray(cov_xx, dtype=np.float64),
        cov_ee=np.asarray(cov_ee, dtype=np.float64),
        feature=WeightedStandardizer(mean=mean, scale=scale),
        output_scale=np.asarray(output_scale, dtype=np.float64),
        eta=float(eta), seed=0, diagnostics={"synthetic_reference": True},
    )


def quadrature_moments(model, pi, mu_x, cov_xx, cov_ee,
                       feature_mean, feature_scale, x_row, shared_mean,
                       order: int = 256) -> dict[str, Any]:
    """Tensor Gauss-Legendre integral of raw q, mean and second moments."""
    s = model.output_scale
    raw_components = cov_ee * s[None, :, None] * s[None, None, :]
    marginal_sd = np.sqrt(np.max(np.diagonal(raw_components, axis1=1, axis2=2), axis=0))
    bounds = 10.0 * marginal_sd
    nodes, weights = np.polynomial.legendre.leggauss(order)
    e1 = nodes * bounds[0]
    e2 = nodes * bounds[1]
    w1 = weights * bounds[0]
    w2 = weights * bounds[1]
    grid1, grid2 = np.meshgrid(e1, e2, indexing="ij")
    points = np.column_stack((grid1.ravel(), grid2.ravel()))
    quadrature_weights = (w1[:, None] * w2[None, :]).ravel()
    x_grid = np.repeat(np.asarray(x_row, dtype=np.float64)[None, :], len(points), axis=0)
    lp_actual = model.log_density(x_grid, points)
    lp_reference = reference_log_density(
        pi, mu_x, cov_xx, cov_ee, feature_mean, feature_scale, s, x_grid, points)
    q_actual = np.exp(lp_actual)
    q_reference = np.exp(lp_reference)
    mass_actual = float(np.sum(quadrature_weights * q_actual))
    mass_reference = float(np.sum(quadrature_weights * q_reference))
    mean_actual = np.sum((quadrature_weights * q_actual)[:, None] * points, axis=0)
    second_actual = np.einsum(
        "i,ij,ik->jk", quadrature_weights * q_actual, points, points)
    covariance_actual = second_actual - np.outer(mean_actual, mean_actual)
    mean_reference = np.sum((quadrature_weights * q_reference)[:, None] * points, axis=0)
    second_reference = np.einsum(
        "i,ij,ik->jk", quadrature_weights * q_reference, points, points)
    covariance_reference = second_reference - np.outer(mean_reference, mean_reference)
    y_grid = points + shared_mean[None, :]
    translation_lp = model.log_density(x_grid, y_grid - shared_mean[None, :])
    return {
        "order_per_axis": int(order),
        "bounds": bounds.tolist(),
        "actual_raw_integral": mass_actual,
        "reference_raw_integral": mass_reference,
        "actual_mean_integral": mean_actual.tolist(),
        "reference_mean_integral": mean_reference.tolist(),
        "actual_raw_covariance_integral": covariance_actual.tolist(),
        "reference_raw_covariance_integral": covariance_reference.tolist(),
        "max_actual_reference_log_density_difference": float(np.max(np.abs(lp_actual - lp_reference))),
        "max_common_mean_translation_log_density_difference": float(np.max(np.abs(translation_lp - lp_actual))),
        "shared_Y_mean": shared_mean.tolist(),
        "integral_abs_error": abs(mass_actual - 1.0),
    }


def run_probe() -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # Manual two-component oracle: d is the sole X coordinate; both EE blocks
    # are full, non-diagonal SPD matrices of different scales; RMS is non-unit.
    pi = np.array([0.5, 0.5])
    mu_x = np.array([[-1.0], [1.0]])
    cov_xx = np.array([[[0.7]], [[0.7]]])
    cov_ee = np.array([
        [[0.8, 0.45], [0.45, 1.3]],
        [[2.2, -0.9], [-0.9, 1.5]],
    ])
    output_scale = np.array([1.8, 0.6])
    feature_mean = np.array([0.0])
    feature_scale = np.array([1.0])
    oracle = make_actual_mixture(pi, mu_x, cov_xx, cov_ee, output_scale, eta=0.25)
    _check("full_non_diagonal_component_covariances", bool(
        abs(cov_ee[0, 0, 1]) > 0.0 and abs(cov_ee[1, 0, 1]) > 0.0
        and np.max(np.abs(cov_ee[0] - cov_ee[1])) > 0.1
        and np.min(np.linalg.eigvalsh(cov_ee)) > 0.0),
        {"cov_ee": cov_ee.tolist(), "output_rms": output_scale.tolist()})

    d_values = np.array([[-2.0], [2.0]])
    gates_ref, covariance_ref = reference_conditional_covariance(
        pi, mu_x, cov_xx, cov_ee, feature_mean, feature_scale,
        output_scale, d_values)
    gates_actual = oracle.gate_weights(d_values)
    covariance_actual = oracle.conditional_covariance(d_values)
    gate_error = float(np.max(np.abs(gates_actual - gates_ref)))
    covariance_error = float(np.max(np.abs(covariance_actual - covariance_ref)))
    covariance_change = float(np.max(np.abs(covariance_actual[0] - covariance_actual[1])))
    _check("d_changes_gate_and_raw_covariance", gate_error < 1e-12
           and covariance_error < 1e-12 and covariance_change > 0.1,
           {"gates": gates_actual.tolist(), "gate_max_error": gate_error,
            "raw_covariance_by_d": covariance_actual.tolist(),
            "raw_covariance_reference_max_error": covariance_error,
            "raw_covariance_max_change": covariance_change})

    test_x = np.array([[-2.0], [-0.5], [0.7], [2.0]])
    test_e = np.array([[0.6, -0.4], [1.1, 0.7], [-0.3, 0.9], [0.2, -1.0]])
    actual_log = oracle.log_density(test_x, test_e)
    ref_log = reference_log_density(
        pi, mu_x, cov_xx, cov_ee, feature_mean, feature_scale,
        output_scale, test_x, test_e)
    log_error = float(np.max(np.abs(actual_log - ref_log)))
    _check("actual_raw_log_density_matches_independent_reference", log_error < 1e-12,
           {"max_abs_log_density_difference": log_error,
            "actual_log_density": actual_log.tolist(),
            "reference_log_density": ref_log.tolist()})

    # Raw Jacobian is applied to output-scale coordinates only. The change of
    # variables Y=mP+e has determinant one; there is no scale adjustment under
    # a bare shift of e.
    std_model = make_actual_mixture(pi, mu_x, cov_xx, cov_ee, np.ones(2), eta=0.25)
    e_raw = np.array([[1.3, -0.8]])
    e_standardized = e_raw / output_scale[None, :]
    std_log = std_model.log_density(np.array([[0.4]]), e_standardized)
    raw_log = oracle.log_density(np.array([[0.4]]), e_raw)
    jacobian_expected = std_log - float(np.log(output_scale).sum())
    jacobian_error = float(abs(raw_log[0] - jacobian_expected[0]))
    shared_mean = np.array([3.75, -2.25])
    y = shared_mean[None, :] + e_raw
    translated_log = oracle.log_density(np.array([[0.4]]), y - shared_mean[None, :])
    translation_error = float(abs(translated_log[0] - raw_log[0]))
    _check("raw_jacobian_and_unit_Y_translation", jacobian_error < 1e-12
           and translation_error <= 1e-12,
           {"raw_log_density": float(raw_log[0]),
            "standardized_log_density": float(std_log[0]),
            "log_output_jacobian": float(np.log(output_scale).sum()),
            "jacobian_formula_abs_error": jacobian_error,
            "nonzero_common_mean": shared_mean.tolist(),
            "Y_to_error_translation_abs_error": translation_error})

    quadrature = [quadrature_moments(
        oracle, pi, mu_x, cov_xx, cov_ee, feature_mean, feature_scale,
        d, shared_mean, order=256) for d in d_values]
    q_mass_errors = [item["integral_abs_error"] for item in quadrature]
    q_mean_max = max(max(abs(value) for value in item["actual_mean_integral"])
                     for item in quadrature)
    q_cov_errors = [float(np.max(np.abs(
        np.asarray(item["actual_raw_covariance_integral"])
        - np.asarray(covariance_actual[k])))) for k, item in enumerate(quadrature)]
    q_log_errors = [item["max_actual_reference_log_density_difference"]
                    for item in quadrature]
    q_translation_errors = [item["max_common_mean_translation_log_density_difference"]
                            for item in quadrature]
    _check("raw_two_dimensional_deterministic_quadrature", max(q_mass_errors) <= 1e-8
           and q_mean_max <= 1e-8 and max(q_cov_errors) <= 1e-6
           and max(q_log_errors) <= 1e-12 and max(q_translation_errors) <= 1e-12,
           {"by_d": quadrature, "max_abs_mean_integral": q_mean_max,
            "raw_covariance_vs_analytic_max_errors": q_cov_errors})

    # eta=1 forces both standardized EE blocks to I, hence q(e|x) is the same
    # Gaussian for every x even if the X gate itself varies strongly.
    eta1_cov_ee = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], 2, axis=0)
    eta1_mu = np.array([[-1.0, 0.5], [1.0, -0.5]])
    eta1_cov_xx = np.array([[[0.8, 0.1], [0.1, 0.9]],
                            [[1.1, -0.2], [-0.2, 0.7]]])
    eta1_x = np.array([[-3.0, 0.2], [-1.0, 1.0], [0.0, -1.0], [2.0, 0.3], [4.0, -2.0]])
    eta1_e = np.repeat(np.array([[0.7, -1.1]]), len(eta1_x), axis=0)
    eta1_scale = np.array([1.8, 0.6])
    eta1_model = make_actual_mixture(
        np.array([0.45, 0.55]), eta1_mu, eta1_cov_xx, eta1_cov_ee,
        eta1_scale, eta=1.0)
    eta1_logs = eta1_model.log_density(eta1_x, eta1_e)
    eta1_gates = eta1_model.gate_weights(eta1_x)
    eta1_log_spread = float(np.max(eta1_logs) - np.min(eta1_logs))
    eta1_gate_spread = float(np.max(np.abs(eta1_gates[0] - eta1_gates[-1])))
    _check("eta_one_conditional_density_independent_of_X", eta1_log_spread < 1e-12
           and eta1_gate_spread > 0.1
           and np.allclose(eta1_model.cov_ee, np.eye(2)[None, :, :], atol=0.0, rtol=0.0),
           {"conditional_log_density_spread": eta1_log_spread,
            "gate_spread_across_X": eta1_gate_spread,
            "cov_ee": eta1_model.cov_ee.tolist()})

    # Rare component: its gate probability underflows to zero in probability
    # space at x=0, but its broad EE density rescues a finite log-mixture tail.
    tail_pi = np.array([0.5, 0.5])
    tail_mu = np.array([[0.0], [60.0]])
    tail_cov_xx = np.array([[[1.0]], [[1.0]]])
    tail_cov_ee = np.array([np.eye(2) * 1e-4, np.eye(2)])
    tail_model = make_actual_mixture(tail_pi, tail_mu, tail_cov_xx,
                                    tail_cov_ee, np.ones(2), eta=0.25)
    tail_x = np.array([[0.0]])
    tail_e = np.array([[1.0, 0.0]])
    tail_gate_actual = tail_model.gate_weights(tail_x)[0]
    tail_log_gate = _log_gate(tail_pi, tail_mu, tail_cov_xx,
                              tail_x, np.zeros(1), np.ones(1))[0]
    tail_component_logs = np.array([
        _log_normal(tail_e, np.zeros(2), tail_cov_ee[k])[0]
        for k in range(2)
    ])
    tail_ref_log = reference_log_density(
        tail_pi, tail_mu, tail_cov_xx, tail_cov_ee,
        np.zeros(1), np.ones(1), np.ones(2), tail_x, tail_e)
    tail_actual_log = tail_model.log_density(tail_x, tail_e)
    with np.errstate(under="ignore", divide="ignore", invalid="ignore"):
        naive_probability_sum = float(np.sum(tail_gate_actual * np.exp(tail_component_logs)))
        naive_log = math.log(naive_probability_sum) if naive_probability_sum > 0.0 else -math.inf
    rare_log_contribution = float(tail_log_gate[1] + tail_component_logs[1])
    tail_error = float(abs(tail_actual_log[0] - tail_ref_log[0]))
    _check("rare_gate_underflow_keeps_finite_log_tail", tail_gate_actual[1] == 0.0
           and math.isfinite(float(tail_actual_log[0]))
           and math.isfinite(float(tail_ref_log[0]))
           and not math.isfinite(naive_log)
           and tail_error < 1e-10
           and rare_log_contribution > float(tail_log_gate[0] + tail_component_logs[0]),
           {"actual_gate_weights": tail_gate_actual.tolist(),
            "rare_component_log_gate": float(tail_log_gate[1]),
            "rare_component_log_contribution": rare_log_contribution,
            "dominant_gate_component_log_contribution": float(tail_log_gate[0] + tail_component_logs[0]),
            "naive_probability_domain_logpdf": "-Infinity" if not math.isfinite(naive_log) else naive_log,
            "actual_log_density": float(tail_actual_log[0]),
            "reference_log_density": float(tail_ref_log[0]),
            "max_abs_log_density_difference": tail_error})

    # Main's manual one-step M-step bench. The reference calculates every
    # expectation from the supplied data/responsibilities; literals are an
    # external cross-check, not values copied from producer output.
    x = np.array([[0.0], [2.0], [4.0]])
    e = np.array([[1.0, 2.0], [3.0, 0.0], [5.0, 4.0]])
    w = np.array([1.0 / 6.0, 1.0 / 3.0, 0.5])
    gamma = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    eta = 0.25
    hand_ref = reference_mstep(gamma, x, e, w, eta)
    start_pi = np.array([0.5, 0.5])
    start_mu = np.zeros((2, 1))
    start_xx = np.repeat(np.eye(1)[None, :, :], 2, axis=0)
    start_ee = np.repeat(np.eye(2)[None, :, :], 2, axis=0)
    hand_actual = actual_shape._m_step(start_pi, start_mu, start_xx, start_ee,
                                       gamma, x, e, w, eta)
    hand_expected = (
        np.array([1.0 / 3.0, 2.0 / 3.0]),
        np.array([[1.0], [3.5]]),
        np.array([[[1.0]], [[0.8125]]]),
        np.array([[[4.0, 0.75], [0.75, 1.75]],
                  [[16.0, 11.25], [11.25, 9.25]]]),
    )
    hand_diff = [float(np.max(np.abs(a - b)))
                 for a, b in zip(hand_ref, hand_actual)]
    hand_expected_diff = [float(np.max(np.abs(a - b)))
                          for a, b in zip(hand_ref, hand_expected)]
    _check("hand_mstep_forced_zero_second_moment", max(hand_diff) < 1e-12
           and max(hand_expected_diff) < 1e-12,
           {"reference_pi": hand_ref[0].tolist(), "expected_pi": hand_expected[0].tolist(),
            "reference_mu_x": hand_ref[1].tolist(), "expected_mu_x": hand_expected[1].tolist(),
            "reference_cov_xx": hand_ref[2].tolist(), "expected_cov_xx": hand_expected[2].tolist(),
            "reference_cov_ee": hand_ref[3].tolist(), "expected_cov_ee": hand_expected[3].tolist(),
            "reference_vs_producer_max_abs": hand_diff,
            "reference_vs_hand_literal_max_abs": hand_expected_diff})
    # A deliberately imbalanced responsibility mass exercises pi clipping;
    # component means still divide by their unclipped raw masses.
    clip_x = np.array([[0.0], [4.0]])
    clip_e = np.array([[1.0, 2.0], [3.0, 4.0]])
    clip_w = np.array([0.01, 0.99])
    clip_gamma = np.array([[1.0, 0.0], [0.0, 1.0]])
    clip_ref = reference_mstep(clip_gamma, clip_x, clip_e, clip_w, eta)
    clip_actual = actual_shape._m_step(
        start_pi, start_mu, start_xx, start_ee, clip_gamma,
        clip_x, clip_e, clip_w, eta)
    clip_diff = [float(np.max(np.abs(a - b)))
                 for a, b in zip(clip_ref, clip_actual)]
    _check("mixture_weight_clip_keeps_unclipped_component_mass",
           np.allclose(clip_ref[0], np.array([0.05, 0.95]), atol=1e-14)
           and np.allclose(clip_ref[1], np.array([[0.0], [4.0]]), atol=1e-14)
           and max(clip_diff) < 1e-12,
           {"reference_pi": clip_ref[0].tolist(),
            "reference_mu_x": clip_ref[1].tolist(),
            "producer_max_abs_differences": clip_diff})
    rms_reference = reference_zero_centered_rms(e, w)
    rms_actual = actual_shape.zero_centered_rms(e, w)
    weighted_mean_e = (w / w.sum()) @ e
    centered_sd = np.sqrt(np.sum((w / w.sum())[:, None]
                                 * (e - weighted_mean_e[None, :]) ** 2, axis=0))
    rms_expected = np.array([math.sqrt(47.0 / 3.0), math.sqrt(26.0 / 3.0)])
    centered_expected = np.array([math.sqrt(20.0) / 3.0, math.sqrt(29.0) / 3.0])
    _check("zero_centered_rms_not_centered_sd", np.allclose(rms_reference, rms_expected, atol=1e-14)
           and np.allclose(rms_actual, rms_reference, atol=1e-14)
           and np.allclose(centered_sd, centered_expected, atol=1e-14)
           and not np.allclose(rms_reference, centered_sd),
           {"weighted_error_mean": weighted_mean_e.tolist(),
            "zero_centered_rms_reference": rms_reference.tolist(),
            "zero_centered_rms_actual": rms_actual.tolist(),
            "centered_population_sd": centered_sd.tolist()})

    # Independent E-step followed by one independent M-step vs actual exposed
    # E-step+M-step API; standardized errors retain their nonzero weighted mean.
    x_z, _, _ = reference_standardize(x, w)
    e_rms = reference_zero_centered_rms(e, w)
    e_z = e / e_rms[None, :]
    initial_pi = np.array([0.4, 0.6])
    initial_mu = np.array([[-0.5], [0.75]])
    initial_xx = np.array([[[1.2]], [[0.8]]])
    initial_ee = np.array([[[0.8, 0.1], [0.1, 1.1]],
                           [[1.4, -0.25], [-0.25, 0.9]]])
    gamma_ref, log_rows_ref = reference_estep(
        initial_pi, initial_mu, initial_xx, initial_ee, x_z, e_z)
    gamma_actual, log_rows_actual = actual_shape.responsibilities(
        initial_pi, initial_mu, initial_xx, initial_ee, x_z, e_z)
    step_ref = reference_mstep(gamma_ref, x_z, e_z, w, eta)
    step_actual = actual_shape.em_step(
        initial_pi, initial_mu, initial_xx, initial_ee, x_z, e_z, w, eta)
    estep_error = float(np.max(np.abs(gamma_ref - gamma_actual)))
    logrow_error = float(np.max(np.abs(log_rows_ref - log_rows_actual)))
    step_error = [float(np.max(np.abs(a - b))) for a, b in zip(step_ref, step_actual)]
    e_z_mean = (w / w.sum()) @ e_z
    _check("independent_one_step_estep_mstep_matches_producer", estep_error < 1e-12
           and logrow_error < 1e-12 and max(step_error) < 1e-12
           and np.max(np.abs(e_z_mean)) > 0.1,
           {"responsibilities_max_abs_error": estep_error,
            "log_row_likelihood_max_abs_error": logrow_error,
            "mstep_pi": step_ref[0].tolist(),
            "mstep_mu_x": step_ref[1].tolist(),
            "mstep_cov_xx": step_ref[2].tolist(),
            "mstep_cov_ee": step_ref[3].tolist(),
            "mstep_max_abs_errors": step_error,
            "nonzero_standardized_error_weighted_mean": e_z_mean.tolist()})

    # Rank-deficient standardized X: eta must make both component blocks SPD.
    t = np.linspace(-2.0, 2.0, 32)
    x_rank_deficient = np.column_stack((t, 2.0 * t))
    e_synthetic = np.column_stack((np.sin(t) + 0.4, np.cos(1.7 * t) - 0.3))
    w_synthetic = np.arange(1.0, 33.0, dtype=np.float64)
    w_synthetic /= w_synthetic.sum()
    scale_synthetic = actual_shape.zero_centered_rms(e_synthetic, w_synthetic)
    rank_fit = actual_shape.fit_shape(
        x_rank_deficient, e_synthetic, w_synthetic, 0.25, scale_synthetic)
    x_scaled = rank_fit.feature.transform(x_rank_deficient)
    rank = int(np.linalg.matrix_rank(x_scaled))
    min_x_eigenvalue = float(min(np.min(np.linalg.eigvalsh(c)) for c in rank_fit.cov_xx))
    min_e_eigenvalue = float(min(np.min(np.linalg.eigvalsh(c)) for c in rank_fit.cov_ee))
    valid_starts = sum(item.get("status") == "ok" for item in rank_fit.diagnostics["attempts"])
    _check("rank_deficient_X_eta_shrink_produces_SPD", rank < x_scaled.shape[1]
           and min_x_eigenvalue > 0.0 and min_e_eigenvalue > 0.0 and valid_starts > 0,
           {"standardized_X_rank": rank, "X_dimension": int(x_scaled.shape[1]),
            "minimum_cov_xx_eigenvalue": min_x_eigenvalue,
            "minimum_cov_ee_eigenvalue": min_e_eigenvalue,
            "valid_seed_starts": valid_starts,
            "attempt_statuses": [item.get("status") for item in rank_fit.diagnostics["attempts"]]})

    # All seeds invalid on an all-identical X start; no K=1 or alternate fallback.
    x_identical = np.full((8, 2), 4.0, dtype=np.float64)
    e_identical = np.column_stack((np.linspace(0.1, 1.0, 8), np.linspace(-0.2, 0.3, 8)))
    w_identical = np.arange(1.0, 9.0, dtype=np.float64)
    w_identical /= w_identical.sum()
    scale_identical = actual_shape.zero_centered_rms(e_identical, w_identical)
    caught = None
    try:
        actual_shape.fit_shape(x_identical, e_identical, w_identical,
                               0.25, scale_identical)
    except actual_shape.ShapeError as error:
        caught = error
    invalid_statuses = [] if caught is None else [
        item.get("status") for item in caught.context.get("attempts", [])]
    _check("all_invalid_seed_starts_have_no_fallback", caught is not None
           and caught.status == "gmm_no_valid_start"
           and len(invalid_statuses) == 8
           and all(status == "invalid_start" for status in invalid_statuses),
           {"status": None if caught is None else caught.status,
            "seed_attempt_statuses": invalid_statuses})

    return {
        "schema": "toyoshima_residual_cards_gate3_shape_reference_v1",
        "synthetic_only": True,
        "real_cohort_data_loaded": False,
        "real_cohort_fit_or_score_performed": False,
        "synthetic_fit_performed": True,
        "reference_expected_uses_producer": False,
        "actual_api_compared": ["ShapeMixture.log_density", "ShapeMixture.gate_weights",
                                "ShapeMixture.conditional_covariance", "zero_centered_rms",
                                "responsibilities", "em_step", "_m_step", "fit_shape"],
        "checks": CHECKS,
        "summary": {
            "raw_density_integrals": [item["actual_raw_integral"] for item in quadrature],
            "raw_density_integral_max_abs_error": max(q_mass_errors),
            "max_abs_mean_integral": q_mean_max,
            "raw_covariance_changes_with_d": covariance_change,
            "max_raw_log_density_reference_error": log_error,
            "tail_log_density_finite": math.isfinite(float(tail_actual_log[0])),
            "hand_mstep_producer_max_abs_error": max(hand_diff),
            "one_step_em_producer_max_abs_error": max(step_error),
            "rank_deficient_eta_spd_min_eigenvalue": min(min_x_eigenvalue, min_e_eigenvalue),
            "invalid_only_seed_status": caught.status if caught is not None else None,
        },
    }


def main() -> int:
    try:
        result = run_probe()
        result["status"] = "PASS_NUMERICAL_PROBE"
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
        return 0
    except Exception as error:
        result = {
            "schema": "toyoshima_residual_cards_gate3_shape_reference_v1",
            "synthetic_only": True,
            "real_cohort_data_loaded": False,
            "real_cohort_fit_or_score_performed": False,
            "synthetic_fit_performed": True,
            "status": "FAIL_NUMERICAL_PROBE",
            "error_type": type(error).__name__,
            "error": str(error),
            "checks_completed": CHECKS,
        }
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

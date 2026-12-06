"""Numerical invariants for the C0v2.1c PCA representation control."""
from __future__ import annotations

import numpy as np

from tools.audit_c0v2_1c_representation_control import (
    _fit_pca,
    _score_pair,
)


def _direct_project(embedded: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x = embedded.reshape(embedded.shape[0], -1)
    basis = coefficients.reshape(coefficients.shape[0], -1)
    return np.linalg.lstsq(basis.T, x.T, rcond=None)[0].T


def test_centered_pca_returns_rank14_orthonormal_feature_rows() -> None:
    rng = np.random.default_rng(17)
    latent = rng.normal(size=(80, 14))
    loading = rng.normal(size=(14, 18))
    embedded = (latent @ loading + 0.3 * rng.normal(size=(80, 18))).reshape(80, 3, 6)

    coefficients, mean, diagnostics = _fit_pca(embedded)

    flat = coefficients.reshape(14, -1)
    assert coefficients.shape == (14, 3, 6)
    assert mean.shape == (18,)
    assert diagnostics["component_rank"] == 14
    assert diagnostics["numeric_gates_pass"] is True
    np.testing.assert_allclose(flat @ flat.T, np.eye(14), rtol=1e-10, atol=1e-10)


def test_latent_gl14_transform_preserves_feature_projector() -> None:
    rng = np.random.default_rng(23)
    basis = rng.normal(size=(14, 31))
    left, _ = np.linalg.qr(rng.normal(size=(14, 14)))
    right, _ = np.linalg.qr(rng.normal(size=(14, 14)))
    transform = left @ np.diag(np.linspace(0.5, 2.0, 14)) @ right.T
    assert abs(np.linalg.det(transform)) > 1e-8

    def projector(rows: np.ndarray) -> np.ndarray:
        return rows.T @ np.linalg.solve(rows @ rows.T, rows)

    np.testing.assert_allclose(
        projector(transform @ basis), projector(basis), rtol=1e-10, atol=1e-10
    )


def test_centered_and_raw_scores_use_the_same_projection_subspace() -> None:
    rng = np.random.default_rng(31)
    training = rng.normal(size=(40, 4, 5))
    coefficients, _, _ = _fit_pca(training)
    heldout = rng.normal(loc=2.0, scale=0.7, size=(18, 4, 5))
    target_mean = training.reshape(40, -1).mean(axis=0)

    scores = _score_pair(heldout, coefficients, target_mean, _direct_project)
    flat_basis = coefficients.reshape(14, -1)
    expected_projector = flat_basis.T @ flat_basis
    raw = heldout.reshape(18, -1)
    centered = raw - target_mean
    expected_raw = np.sum((raw @ expected_projector) ** 2) / np.sum(raw**2)
    expected_centered = np.sum((centered @ expected_projector) ** 2) / np.sum(centered**2)

    assert scores["raw"]["tderica_project_matches_direct_lstsq"] is True
    assert scores["target_mean_centered"]["tderica_project_matches_direct_lstsq"] is True
    np.testing.assert_allclose(
        scores["raw"]["projection_energy_retention_fraction"], expected_raw,
        rtol=1e-10, atol=1e-12,
    )
    np.testing.assert_allclose(
        scores["target_mean_centered"]["projection_energy_retention_fraction"],
        expected_centered, rtol=1e-10, atol=1e-12,
    )

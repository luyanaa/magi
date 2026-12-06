#!/usr/bin/env python3
"""Contract tests for the cross-history-scale subspace geometry.

Two properties must hold for the A3b history-scale comparison, and both are
checked here on synthetic systems where the ground truth is exact:

1. **Reparameterization invariance.**  The history-space canonical angles
   ``G_AB = V_A^T Cov(H_A, H_B | Z_t) V_B`` and the future-space rotation
   (principal angles of ``C_A V_A`` vs ``C_B V_B`` in the common metric
   ``Cov(Y+|Z_t)``) must be invariant under any invertible reparameterization
   of the state (``X -> T X``, i.e. ``F -> T F T^-1``, ``Q -> T Q T^T``,
   projector -> projector (I_m (x) T)^-1, which leaves ``Z`` unchanged).
   The old per-scheme whitening comparison is *not* invariant, which is why
   the corrected angles may differ from it.

2. **No-history-signal boundary.**  With ``F = 0`` (finite moving average)
   and history offsets beyond the window (``h >= m``) the history carries no
   predictive signal: ``I = 0``, ``r* = 0`` and ``no_history_signal`` is
   set, instead of the search-from-1 artefact ``r* = 1``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import AnalyticProjection  # noqa: E402


def _stable_operator(dimension: int, seed: int, radius: float = 0.8):
    rng = np.random.default_rng(seed)
    operator = rng.standard_normal((dimension, dimension)) / np.sqrt(dimension)
    eigenvalues = np.linalg.eigvals(operator)
    scale = radius / max(abs(eigenvalues))
    return operator * scale


def _geometry(analytic: AnalyticProjection, future, scheme_a, scheme_b,
              components: int | None = None) -> dict:
    # the history covariance lives in the history x dim(Z) space
    components = int(analytic.components) if components is None else components
    analysis_a = analytic.joint_history_analysis(
        future, scheme_a, subspace_rank=-1, perturbation_scale=0.0)
    analysis_b = analytic.joint_history_analysis(
        future, scheme_b, subspace_rank=-1, perturbation_scale=0.0)
    union = sorted(set(scheme_a) | set(scheme_b))
    union_analysis = analytic.joint_history_analysis(
        future, union, perturbation_scale=0.0, expose_history_covariance=True)
    covariance = np.asarray(
        union_analysis["history_covariance_regularized"], dtype=np.float64)
    rows_a = [i for lag in scheme_a
              for i in range(union.index(lag) * components,
                             (union.index(lag) + 1) * components)]
    rows_b = [i for lag in scheme_b
              for i in range(union.index(lag) * components,
                             (union.index(lag) + 1) * components)]
    basis_a = np.asarray(
        analysis_a["joint_subspace_at_rank"]["basis_coefficient_space"])
    basis_b = np.asarray(
        analysis_b["joint_subspace_at_rank"]["basis_coefficient_space"])
    g_matrix = basis_a.T @ covariance[np.ix_(rows_a, rows_b)] @ basis_b
    canonical = np.clip(np.linalg.svd(g_matrix, compute_uv=False), 0.0, 1.0)
    angles = np.degrees(np.arccos(canonical))
    metric = np.asarray(
        analysis_a["joint_subspace_at_rank"]["future_conditional_covariance"])
    w_a = np.asarray(
        analysis_a["joint_subspace_at_rank"]["future_cross_covariance"]) \
        @ basis_a
    w_b = np.asarray(
        analysis_b["joint_subspace_at_rank"]["future_cross_covariance"]) \
        @ basis_b

    def orthonormalize(w):
        gram = w.T @ metric @ w
        gram = (gram + gram.T) * 0.5
        values, vectors = np.linalg.eigh(gram)
        return w @ ((vectors / np.sqrt(np.maximum(values, 1e-300)))
                    @ vectors.T)

    future_singular = np.linalg.svd(
        orthonormalize(w_a).T @ metric @ orthonormalize(w_b), compute_uv=False)
    future_angles = np.degrees(np.arccos(np.clip(future_singular, -1, 1)))
    return {
        "information": analysis_a["joint_information_nats"],
        "r_star": analysis_a["min_rank_for_residual"]["mse_epsilon_0.05"],
        "canonical_angles": angles,
        "future_angles": future_angles,
        "analysis_a": analysis_a,
    }


def main() -> None:
    components, width = 4, 12
    future = [2, 5, 8]
    scheme_fine, scheme_coarse = [2, 4, 6], [12, 24, 36]
    operator = _stable_operator(components, seed=3)
    covariance = np.eye(components)
    rng = np.random.default_rng(11)
    projector = rng.standard_normal((width * components, 3))
    analytic = AnalyticProjection(operator, covariance, projector, width)
    reference = _geometry(analytic, future, scheme_fine, scheme_coarse)

    # invertible reparameterization X -> T X that leaves Z unchanged
    transform = np.eye(components) + 0.35 * rng.standard_normal(
        (components, components))
    inverse = np.linalg.inv(transform)
    # Z = window @ projector, window' = window (I (x) T^T)
    # => projector' = (I (x) T^-T) projector keeps Z identical
    transformed = AnalyticProjection(
        transform @ operator @ inverse,
        transform @ covariance @ transform.T,
        np.kron(np.eye(width), inverse.T) @ projector,
        width)
    reparameterized = _geometry(transformed, future, scheme_fine,
                                scheme_coarse)

    checks = {
        "information invariant": np.isclose(
            reference["information"], reparameterized["information"],
            rtol=1e-8, atol=1e-10),
        "r_star invariant": reference["r_star"] == reparameterized["r_star"],
        "canonical angles invariant": np.allclose(
            reference["canonical_angles"], reparameterized["canonical_angles"],
            atol=1e-6),
        "future angles invariant": np.allclose(
            reference["future_angles"], reparameterized["future_angles"],
            atol=1e-6),
    }

    # no-history-signal boundary: F = 0, offsets beyond the window
    white = AnalyticProjection(
        np.zeros((components, components)), np.eye(components), projector,
        width)
    silent = white.joint_history_analysis(
        future, scheme_coarse, subspace_rank=-1, perturbation_scale=0.0)
    responsive = white.joint_history_analysis(
        future, scheme_fine, subspace_rank=-1, perturbation_scale=0.0)
    checks["white coarse has no signal"] = bool(
        silent["no_history_signal"]["mse"]
        and silent["no_history_signal"]["information"]
        and silent["min_rank_for_residual"]["mse_epsilon_0.05"] == 0
        and silent["all_horizons_min_rank"]["all_horizons_epsilon_0.05"] == 0
        and abs(silent["joint_information_nats"]) < 1e-10
        and silent["joint_subspace_at_rank"]["rank"] == 0)
    checks["white fine keeps moving-average signal"] = bool(
        not responsive["no_history_signal"]["mse"]
        and responsive["min_rank_for_residual"]["mse_epsilon_0.05"] > 0
        and responsive["joint_information_nats"] > 0)

    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"\ncanonical angles (deg): "
          f"{np.round(reference['canonical_angles'], 2).tolist()}")
    print(f"future-space angles (deg): "
          f"{np.round(reference['future_angles'], 2).tolist()}")
    print(f"white coarse: I = {silent['joint_information_nats']:.3e}, "
          f"r* = {silent['min_rank_for_residual']['mse_epsilon_0.05']}, "
          f"rank(exposed basis) = {silent['joint_subspace_at_rank']['rank']}")
    if not all(checks.values()):
        raise SystemExit("contract test failed")
    print("\nall geometry contracts hold")


if __name__ == "__main__":
    main()

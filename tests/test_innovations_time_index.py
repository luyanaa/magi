#!/usr/bin/env python3
"""Time-index and horizon-risk contracts for the innovations realization.

Four pinpoint tests that do not depend on Gaussian parameter estimation,
Monte Carlo noise or the 413-order conditioning of the surrogate:

1. **State timestamp** -- store the pre-observation state ``a_t`` and the
   post-observation state ``a_{t+1} = A a_t + K nu_t`` separately; the
   one-step prediction must be ``C a_{t+1}``.
2. **Deterministic impulse** -- with ``A = 0.6, C = 1, K = 0.4``,
   ``a_t = 0``, ``nu_t = 1`` and all later innovations zero, the observations
   are ``Z_t = 1, Z_{t+1} = 0.4, Z_{t+2} = 0.24, Z_{t+3} = 0.144`` and the
   predictions must be ``0.4, 0.24, 0.144``.  Using ``C A^h K nu_t`` would
   give ``0.24`` for the first forecast.
3. **Analytic horizon-risk identity** --
   ``Sigma_h = Omega + sum_{j=0}^{h-2} C A^j K Omega K^T (A^j)^T C^T`` must
   match the empirical risk of the post-observation predictor on the model's
   own trajectories, and equal ``0`` / ``tr Omega`` /
   ``tr(Omega + C K Omega K^T C^T)`` at ``h = 0 / 1 / 2``.
4. **Future-data invariance** -- replacing ``Z_{>t}`` must not change
   ``Zhat_{t+h|t}`` elementwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from audit_innovations_realization import (  # noqa: E402
    environment_identity, filter_reference, innovation_risk_identity,
    projected_autocovariance, predictor_state_realization, simulate_model)


def _post_observation_predictions(realization, states, innovations,
                                  horizons):
    """Zhat_{t+h|t} = C A^{h-1} a_{t+1} = C A^h a_t + C A^{h-1} K nu_t."""
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain = realization["K"]
    out = {}
    for horizon in horizons:
        out[horizon] = (
            states @ np.linalg.matrix_power(a_matrix, horizon).T
            @ c_matrix.T
            + innovations @ gain.T @ np.linalg.matrix_power(
                a_matrix, horizon - 1).T @ c_matrix.T)
    return out


def test_state_timestamp_and_impulse() -> None:
    a_matrix = np.array([[0.6]])
    c_matrix = np.array([[1.0]])
    gain = np.array([[0.4]])
    omega = np.array([[1.0]])
    realization = {"A": a_matrix, "C": c_matrix, "K": gain, "Omega": omega}
    # impulse: a_t = 0, nu_t = 1, later innovations zero
    a_t = np.zeros((1, 1))
    nu_t = np.ones((1, 1))
    a_next = a_t @ a_matrix.T + nu_t @ gain.T          # = 0.4
    z_t = a_t @ c_matrix.T + nu_t                       # = 1.0
    assert np.allclose(z_t, 1.0), z_t
    assert np.allclose(a_next, 0.4), a_next
    predicted = _post_observation_predictions(
        realization, a_t, nu_t, [1, 2, 3])
    # C A^{h-1} a_{t+1}: 0.4, 0.24, 0.144
    for horizon, expected in ((1, 0.4), (2, 0.24), (3, 0.144)):
        assert np.allclose(predicted[horizon], expected), (
            horizon, predicted[horizon], expected)
    # the wrong convention (A^h on the innovation term) gives 0.24 at h=1
    wrong = (a_t @ np.linalg.matrix_power(a_matrix, 1).T @ c_matrix.T
             + nu_t @ gain.T @ np.linalg.matrix_power(
                 a_matrix, 1).T @ c_matrix.T)
    assert np.allclose(wrong, 0.24)
    print("PASS  state timestamp + deterministic impulse "
          "(0.4 / 0.24 / 0.144; wrong convention gives 0.24 at h=1)")


def test_analytic_horizon_risk_identity() -> None:
    operator, stationary, projector, width = environment_identity(3)
    autocovariance = projected_autocovariance(
        operator, stationary, projector, width, 60)
    realization = predictor_state_realization(autocovariance, 24, 8, 3)
    omega = realization["Omega"]
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain = realization["K"]
    # h = 0, 1, 2 closed forms
    assert innovation_risk_identity(realization, 0) == 0.0
    assert np.isclose(innovation_risk_identity(realization, 1),
                      float(np.trace(omega)))
    expected_two = float(np.trace(
        omega + c_matrix @ gain @ omega @ gain.T @ c_matrix.T))
    assert np.isclose(innovation_risk_identity(realization, 2), expected_two)
    # empirical check on the model's own trajectories
    simulated = simulate_model(realization, 8, 3000, 500, 11)
    filtered = filter_reference(realization, simulated["observations"], 500)
    states, innovations = filtered["states"], filtered["innovations"]
    reference = simulated["observations"][:, 500:]
    for horizon in (1, 2, 5, 8):
        predicted = _post_observation_predictions(
            realization, states, innovations, [horizon])[horizon]
        error = predicted[:, :reference.shape[1] - horizon] \
            - reference[:, horizon:]
        empirical = float(np.mean(np.sum(error ** 2, axis=2)))
        analytic = innovation_risk_identity(realization, horizon)
        assert abs(empirical - analytic) / max(analytic, 1e-12) < 0.05, (
            horizon, empirical, analytic)
    print("PASS  analytic horizon-risk identity (h=0,1,2 closed forms and "
          "empirical risk within 5% for h=1,2,5,8)")


def test_future_data_invariance() -> None:
    operator, stationary, projector, width = environment_identity(3)
    autocovariance = projected_autocovariance(
        operator, stationary, projector, width, 60)
    realization = predictor_state_realization(autocovariance, 24, 8, 3)
    simulated = simulate_model(realization, 2, 600, 100, 13)
    observations = simulated["observations"].copy()
    filtered = filter_reference(realization, observations, 100)
    states, innovations = filtered["states"], filtered["innovations"]
    baseline = _post_observation_predictions(
        realization, states, innovations, [1, 4])[4]
    mutated = observations.copy()
    mutated[:, 400:] += 5.0                      # replace Z_{>t} for t < 400
    filtered_mutated = filter_reference(realization, mutated, 100)
    states_m, innovations_m = (filtered_mutated["states"],
                               filtered_mutated["innovations"])
    changed = _post_observation_predictions(
        realization, states_m, innovations_m, [1, 4])[4]
    assert np.allclose(baseline[:, :295], changed[:, :295], atol=1e-10)
    assert not np.allclose(baseline[:, 320:], changed[:, 320:])
    print("PASS  future-data invariance (predictions up to t=395 unchanged, "
          "later ones change)")


def main() -> None:
    test_state_timestamp_and_impulse()
    test_analytic_horizon_risk_identity()
    test_future_data_invariance()
    print("\nall time-index contracts hold")


if __name__ == "__main__":
    main()

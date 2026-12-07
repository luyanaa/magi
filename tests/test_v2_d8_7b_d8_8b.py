"""Unit tests for MAGI v2 D8.7b (Weighted Riccati Trace Sensor Selection)."""
from __future__ import annotations

import numpy as np

from decoder.riccati_sensor_selection import (
    finite_horizon_posterior_cov,
    select_channels_riccati_greedy,
    select_task_riccati_greedy,
    steady_state_riccati_cov,
)


def test_sherman_morrison_trace_reduction_exactness() -> None:
    rng = np.random.default_rng(11)
    m = 8
    A = rng.standard_normal((m, m))
    P = A @ A.T + np.eye(m) * 0.5
    B = rng.standard_normal((m, m))
    W = B @ B.T + np.eye(m) * 0.1
    h = rng.standard_normal(m)
    r = 0.35

    P_inv = np.linalg.inv(P)
    P_new_exact = np.linalg.inv(P_inv + np.outer(h, h) / r)
    diff_exact = float(np.trace(W @ P) - np.trace(W @ P_new_exact))

    ph = P @ h
    diff_sm = float((ph @ W @ ph) / (r + float(h @ ph)))
    assert abs(diff_exact - diff_sm) < 1e-11


def test_unit_root_dare_nonconvergence_and_finite_horizon_monotonicity() -> None:
    d = 4
    # Include a near-unit-root slow mode (1.0) in open loop while still well-defined in finite horizon
    F = np.diag([1.0, 0.92, 0.75, 0.5])
    Q = np.eye(d) * 0.05
    H_empty = np.empty((0, d), dtype=np.float64)
    r_empty = np.empty(0, dtype=np.float64)

    _, conv_open, _ = steady_state_riccati_cov(F, Q, H_empty, r_empty, max_iter=60, tol=1e-8)
    assert conv_open is False

    # Adding an uninformative sensor (0 coupling to mode 0) still fails DARE on mode 0,
    # whereas finite_horizon_posterior_cov remains bounded and strictly improves when sensors observe mode 0.
    H_all = np.array([
        [1.0, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 1.0, 0.5],
        [0.5, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    r_diag = np.full(4, 0.1, dtype=np.float64)
    P_sub1 = finite_horizon_posterior_cov(F, Q, H_all[:1], r_diag[:1], horizon=12)
    P_sub2 = finite_horizon_posterior_cov(F, Q, H_all[:2], r_diag[:2], horizon=12)
    assert np.isfinite(P_sub1).all() and np.isfinite(P_sub2).all()
    assert float(np.trace(P_sub2)) < float(np.trace(P_sub1))


def test_cost_penalty_and_high_dim_scaling() -> None:
    rng = np.random.default_rng(2026)
    C, m, k = 10000, 16, 20
    F = np.eye(m) * 0.85
    Q = np.eye(m) * 0.05
    H_all = rng.standard_normal((C, m)) * 0.3
    r_diag = np.full(C, 0.2, dtype=np.float64)
    costs = 1.0 + 4.0 * np.linspace(0.0, 1.0, C)

    mask_zero, diag_zero = select_channels_riccati_greedy(
        F, Q, H_all, r_diag, n_select=k, cost_vec=costs, lam_cost=0.0, use_fast_sherman_morrison=True,
    )
    mask_cost, diag_cost = select_channels_riccati_greedy(
        F, Q, H_all, r_diag, n_select=k, cost_vec=costs, lam_cost=0.05, use_fast_sherman_morrison=True,
    )
    assert int(np.sum(mask_zero)) == k
    assert int(np.sum(mask_cost)) >= 1
    assert diag_cost["total_cost"] < diag_zero["total_cost"]
    assert diag_zero["elapsed_s"] < 1.0


def test_task_schedule_optimizes_the_requested_time_and_allows_empty_subset() -> None:
    F = np.stack([np.eye(2), np.diag([0.2, 1.0])])
    Q = np.broadcast_to(np.eye(2) * 0.1, F.shape)
    H = np.eye(2)
    P0 = np.eye(2)
    r = np.array([0.2, 0.2])
    available = np.eye(2, dtype=bool)

    def oracle(sensor: int, weights: np.ndarray) -> float:
        P = P0
        score = 0.0
        for t in range(2):
            P = F[t] @ P @ F[t].T + Q[t]
            h = H[sensor:sensor + 1] if available[t, sensor] else H[:0]
            ph = P @ h.T
            P = P - ph @ np.linalg.solve(h @ ph + np.eye(h.shape[0]) * r[sensor], ph.T)
            score += weights[t] * np.trace(P)
        return score

    for sensor in range(2):
        weights = np.eye(2)[sensor]
        mask, score = select_task_riccati_greedy(
            F, Q, H, r, 1, step_weights=weights, P0=P0, available=available,
        )
        np.testing.assert_array_equal(mask, available[sensor])
        np.testing.assert_allclose(score["task_risk"], oracle(sensor, weights))
    mask, _ = select_task_riccati_greedy(
        F, Q, H, r, 2, step_weights=np.ones(2), P0=P0, available=available, lam=10.0,
    )
    assert not mask.any()

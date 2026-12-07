"""Unit tests for Z1-S synchronization contraction operator & gain-mismatch theory."""
from __future__ import annotations

import numpy as np

from decoder import sync_operator_selection as sos


def _synthetic_system(seed: int = 123, d: int = 6, c: int = 24):
    rng = np.random.default_rng(seed)
    decay = np.linspace(0.65, 0.98, d)
    p0 = rng.uniform(0.5, 2.0, size=d)
    Q = np.diag(p0 * (1.0 - decay ** 2))
    white = rng.normal(0.0, 0.7, size=(c, d))
    R_ro = rng.normal(0.0, 0.3, size=(12, d))
    W = R_ro.T @ R_ro / len(R_ro)

    # Nested priors: P0_gap strictly >= P0_ref in PSD order
    P0_ref = np.diag(p0 * 0.25)
    C0_raw = rng.normal(size=(d, d))
    P0_gap = P0_ref + (C0_raw @ C0_raw.T) * 0.15 + np.eye(d) * 0.1
    return rng, decay, Q, white, R_ro, W, P0_gap, P0_ref


def test_nested_covariance_identity_and_recursion() -> None:
    rng, decay, Q, white, _, W, P0_gap, P0_ref = _synthetic_system()
    plan = np.stack([np.sort(rng.choice(len(white), size=8, replace=False)) for _ in range(6)])
    res = sos.rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, plan, verify_identities=True)
    # J_sync_exact = J_sync_op + J_gain identically
    np.testing.assert_allclose(res["J_sync_exact"], res["J_sync_op"] + res["J_gain"], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(res["sync_exact_curve"], res["sync_op_curve"] + res["gain_curve"], atol=1e-11, rtol=1e-10)
    assert res["J_sync_op"] >= 0.0
    assert res["J_gain"] >= -1e-12
    assert res["J_worst"] >= 0.0


def test_rank1_sync_op_gain_matches_bruteforce_cholesky() -> None:
    rng, decay, Q, white, _, W, P0_gap, P0_ref = _synthetic_system(seed=42, d=5, c=18)
    W_half = sos._matrix_half(W)
    scale = decay[:, None] * decay
    P_prior = 0.5 * (scale * P0_gap + Q + (scale * P0_gap + Q).T)
    C0 = 0.5 * ((P0_gap - P0_ref) + (P0_gap - P0_ref).T)
    B_prior = decay[:, None] * sos._matrix_half(C0)

    # Initial rank-1 check from empty frame
    cur_val = float(np.sum((W_half @ B_prior) ** 2))
    UP = white @ P_prior
    denom = 1.0 + np.einsum("ij,ij->i", white, UP)
    Z = UP @ W_half
    S_B = white @ B_prior
    G_B = W_half @ B_prior
    rank1_gains = (2.0 / denom) * np.einsum("ij,ij->i", Z @ G_B, S_B) - (
        np.einsum("ij,ij->i", Z, Z) / (denom * denom)
    ) * np.einsum("ij,ij->i", S_B, S_B)

    brute_gains = np.empty(len(white))
    for j in range(len(white)):
        res = sos.rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, np.array([[j]]))
        brute_gains[j] = cur_val - res["J_sync_op"]
    np.testing.assert_allclose(rank1_gains, brute_gains, atol=1e-11, rtol=1e-10)

    # Also verify full frame greedy step updates B and P matching rollout_filter_operators
    sel, P_out, B_out = sos.greedy_frame_select(P_prior, B_prior, white, W, W_half, budget=5, mode="sync_op")
    res_full = sos.rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, sel[None])
    np.testing.assert_allclose(P_out, res_full["final_P_gap"], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(float(np.sum((W_half @ B_out) ** 2)), res_full["J_sync_op"], atol=1e-10, rtol=1e-10)


def test_empirical_path_decomposition_exact_for_all_arrivals() -> None:
    rng, decay, Q, white, R_ro, W, P0_gap, P0_ref = _synthetic_system(seed=77)
    inv_r = rng.uniform(0.5, 2.0, size=len(white))
    H = white / np.sqrt(inv_r[:, None])
    plan = np.stack([np.sort(rng.choice(len(white), size=6, replace=False)) for _ in range(8)])
    obs = rng.normal(size=(5, 8, len(white)))
    init_m = rng.normal(size=(2, 5, len(decay)))
    init_c = np.stack((P0_gap, P0_ref))
    arrived = np.array([True, False, True, True, False, True, True, True])

    out = sos.decompose_empirical_sync_step(
        decay, Q, H, inv_r, obs, init_m, init_c, plan, R_ro, arrivals=arrived, verify_recursion=True
    )
    assert np.all(np.isfinite(out["empirical_d_sync_sq"]))
    assert np.all(np.isfinite(out["nominal_sync_op_sq"]))
    assert np.isnan(out["nominal_exact_sq"][1])
    assert np.isfinite(out["nominal_exact_sq"][0])


def test_operator_non_gamability_and_pareto_switch_penalty() -> None:
    rng, decay, Q, white, _, W, P0_gap, P0_ref = _synthetic_system(seed=9, d=8, c=32)
    base_cells = np.arange(4)
    more_cells = np.arange(8)
    plan_small = np.broadcast_to(base_cells, (5, 4))
    plan_big = np.broadcast_to(more_cells, (5, 8))

    r_small = sos.rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, plan_small)
    r_big = sos.rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, plan_big)
    assert r_big["J_sync_op"] < r_small["J_sync_op"]
    assert r_big["J_worst"] < r_small["J_worst"]

    # Pareto optimizer switch penalty strictly reduces or preserves switch rate vs zero penalty
    sched_est = sos.rollout_policy_schedule(decay, Q, white, W, P0_gap, P0_ref, frames=6, budget=6, mode="est")
    sched_sync = sos.rollout_policy_schedule(decay, Q, white, W, P0_gap, P0_ref, frames=6, budget=6, mode="sync_op")
    fixed_sync = np.broadcast_to(sos.select_static_mask(decay, Q, white, W, P0_gap, P0_ref, 6, 6, mode="sync_op"), (6, 6))
    menu = np.concatenate((fixed_sync[None], sched_est[None], sched_sync[None]))
    w = np.full(6, 1.0 / 6.0)
    opt_free = sos.optimize_pareto_schedule(decay, Q, white, W, P0_gap, P0_ref, sched_sync, menu, w, alpha=0.5, switch_weight=0.0)
    opt_pen = sos.optimize_pareto_schedule(decay, Q, white, W, P0_gap, P0_ref, sched_sync, menu, w, alpha=0.5, switch_weight=5.0)

    sw_free = sum(sos._switched(opt_free[t - 1], opt_free[t]) for t in range(1, 6))
    sw_pen = sum(sos._switched(opt_pen[t - 1], opt_pen[t]) for t in range(1, 6))
    assert sw_pen <= sw_free


def test_estimation_contraction_and_total_sync_can_select_different_channels() -> None:
    decay = np.ones(3)
    Q = np.zeros((3, 3))
    white = W = np.eye(3)
    P_gap = np.diag([5 / 4, 3, 4])
    P_ref = np.diag([1 / 4, 9 / 4, 15 / 4])
    keys = ("J_est", "J_sync_op", "J_gain", "J_sync_exact")
    rows = []
    for j in range(len(white)):
        res = sos.rollout_filter_operators(
            decay, Q, white, W, P_gap, P_ref, np.array([[j]]), verify_identities=True,
        )
        rows.append([res[key] for key in keys])

    np.testing.assert_allclose(rows, [
        [68 / 9, 97 / 81, 64 / 405, 61 / 45],
        [6, 83 / 64, 9 / 832, 17 / 13],
        [101 / 20, 44 / 25, 1 / 1900, 669 / 380],
    ], atol=1e-12, rtol=1e-12)


def test_nominal_sync_ranking_can_reverse_under_single_frame_drop() -> None:
    loading = np.array([[2.0], [1.0]])
    # Symmetric cubature has exactly mean zero and covariance I: state, initial
    # reference noise, then one noise per recovery frame and candidate channel.
    unit = np.eye(6)
    samples = np.sqrt(6) * np.concatenate((unit, -unit))
    state = np.sqrt(2) * samples[:, 0]
    ref_initial = 0.5 * (state + np.sqrt(2) * samples[:, 1])
    init_means = np.stack((np.zeros_like(state), ref_initial))[:, :, None]
    init_covs = np.array([[[2.0]], [[1.0]]])
    obs = state[:, None, None] * loading.T + samples[:, 2:].reshape(-1, 2, 2)
    profiles = (None, np.array([False, True]), np.array([True, False]))
    losses = []
    for plan in (np.array([[0], [1]]), np.array([[1], [0]])):
        row = []
        for arrivals in profiles:
            res = sos.decompose_empirical_sync_step(
                np.ones(1), np.zeros((1, 1)), loading, np.ones(2), obs,
                init_means, init_covs, plan, np.ones((1, 1)), arrivals=arrivals,
            )
            row.append(res["empirical_d_sync_sq"].sum())
        losses.append(row)

    np.testing.assert_allclose(losses, [
        [37 / 990, 23 / 10, 7 / 90],
        [2 / 11, 14 / 9, 2 / 3],
    ], atol=1e-12, rtol=1e-12)

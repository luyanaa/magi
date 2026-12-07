"""Unit tests for Z1-P2 (2x2 ablation + Fisher spectrum) and Z1-X (cross-rate sync & ACK)."""
from __future__ import annotations

import numpy as np

from experiments.zebrafish_v2_round import z1_p_preprocessing_causality as z1p
from experiments.zebrafish_v2_round import z1_p2_ablation_and_info_spectrum as p2
from experiments.zebrafish_v2_round import z1_x_budget_and_sync as zx


def test_ablation_symmetry_and_fisher_spectrum() -> None:
    rng = np.random.default_rng(123)
    t_len, n_cells, dt_s = 3600, 32, 0.5
    rho_slow = float(np.exp(-dt_s / 300.0))
    sigma_slow = float(np.sqrt(1.0 - rho_slow ** 2))
    z_slow = np.zeros(t_len)
    for t in range(1, t_len):
        z_slow[t] = rho_slow * z_slow[t - 1] + sigma_slow * rng.standard_normal()
    Q_b, _ = np.linalg.qr(rng.standard_normal((n_cells, 5)), mode="reduced")
    raw = 200.0 + 40.0 * np.outer(z_slow, Q_b[:, 0]) + rng.normal(0.0, 2.0, size=(t_len, n_cells))

    fit_pca_1024 = p2.fit_ablation_cell(raw, t_len, "pca", "grid_1024s", rank=16, dt_s=dt_s, seed=1)
    fit_ortho_1024 = p2.fit_ablation_cell(raw, t_len, "slow_ortho", "grid_1024s", rank=16, slow_rank=4, dt_s=dt_s, seed=1)
    np.testing.assert_allclose(fit_ortho_1024["V"].T @ fit_ortho_1024["V"], np.eye(16), atol=1e-12)
    assert max(fit_pca_1024["model"].fitted_decay_s[0]) > 100.0
    assert max(fit_ortho_1024["model"].fitted_decay_s[0]) > 100.0

    W = np.eye(16) / 16.0
    white = fit_ortho_1024["V"] / np.sqrt(fit_ortho_1024["noise"][:, None])
    cells = np.arange(8)
    spec = p2.fisher_spectrum_metrics(white, W, cells)
    assert min(spec["eigvals"]) >= 0.0
    J = white[cells].T @ white[cells]
    np.testing.assert_allclose(spec["trace_WJ"], np.trace(W @ J), rtol=1e-12, atol=1e-12)


def test_equal_set_replacement_and_continuous_sync() -> None:
    a = set(range(128))
    b = set(range(64, 192))
    rep = p2.equal_set_replacement(a, b)
    np.testing.assert_allclose(rep["jaccard"], 64 / 192)
    np.testing.assert_allclose(rep["replacement_rate_formula"], 0.5)
    np.testing.assert_allclose(rep["exact_replaced_fraction"], 0.5)

    rms_zero = np.zeros((4, 10))
    assert p2.continuous_sync_metrics(rms_zero, dt_s=0.5, early_frames=4)["j_sync"] == 0.0
    rms_const = np.full((3, 10), 0.2)
    res = p2.continuous_sync_metrics(rms_const, dt_s=0.5, early_frames=4)
    np.testing.assert_allclose(res["j_sync"], 10 * 0.5 * 0.04)
    np.testing.assert_allclose(res["j_sync_early"], 4 * 0.5 * 0.04)


def test_walk_with_arrivals_ack_and_nan_isolation() -> None:
    rng = np.random.default_rng(77)
    d, c, n_win, restore, budget = 4, 24, 3, 10, 6
    decay = np.full(d, 0.9)
    Q = np.eye(d) * (1.0 - 0.81)
    W = np.eye(d) / d
    white = rng.normal(size=(c, d))
    H = white.copy()
    inv_r = np.ones(c)
    design = z1p.RecoveryDesign(decay, Q, white, W)
    plan = np.stack([np.sort(rng.choice(c, size=budget, replace=False)) for _ in range(restore)])
    init_m = rng.normal(size=(2, n_win, d))
    init_c = np.broadcast_to(np.eye(d), (2, d, d)).copy()
    obs = rng.normal(size=(n_win, restore, c))

    p_nom, u_nom, _ = zx.walk_with_arrivals(design, decay, H, inv_r, obs, init_m, init_c, plan, arrivals=None, advance_on_ack=False)
    p_ack, u_ack, _ = zx.walk_with_arrivals(design, decay, H, inv_r, obs, init_m, init_c, plan, arrivals=None, advance_on_ack=True)
    np.testing.assert_array_equal(p_nom, p_ack)
    np.testing.assert_array_equal(u_nom, u_ack)

    arrived = zx.build_arrivals(restore, burst_len=2, slots=(0, 2))
    obs_nan = obs.copy()
    obs_nan[:, ~arrived, :] = np.nan
    p_drop, u_drop, _ = zx.walk_with_arrivals(design, decay, H, inv_r, obs, init_m, init_c, plan, arrivals=arrived, advance_on_ack=True)
    p_nan, u_nan, _ = zx.walk_with_arrivals(design, decay, H, inv_r, obs_nan, init_m, init_c, plan, arrivals=arrived, advance_on_ack=True)
    assert np.all(np.isfinite(p_nan[0]))
    np.testing.assert_array_equal(p_drop[0], p_nan[0])
    np.testing.assert_array_equal(u_drop, u_nan)


def test_decimate_causal_invariance() -> None:
    rng = np.random.default_rng(11)
    arr = rng.normal(size=(200, 8))
    pert = arr.copy()
    pert[101:] += 1e4
    d1 = zx.decimate_causal(arr, 2)
    d2 = zx.decimate_causal(pert, 2)
    # Even index 100 maps to decimated index 50, completely invariant to raw[101:].
    np.testing.assert_array_equal(d1[:51], d2[:51])

"""Hermetic contract tests for D6-pre full-state long-history closure probe."""
from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1] / "experiments" / "decoder_realization_round"
sys.path.insert(0, str(ROUND_DIR))

import batch3_history as b3
from decoder import CausalHuberDecomposer, CausalPCAChart, IntegratedMAGIDGenerator


def _synthetic_data(T: int = 760, C: int = 12, seed: int = 44):
    rng = np.random.default_rng(seed)
    k = 3
    f = np.zeros((T, k), dtype=np.float64)
    for t in range(1, T):
        f[t] = 0.90 * f[t - 1] + rng.normal(0.0, 0.35, size=k)
    W = rng.normal(0.0, 0.6, size=(k, C))
    e = np.zeros((T, C), dtype=np.float64)
    phi_e = rng.uniform(0.55, 0.82, size=C)
    for t in range(1, T):
        e[t] = phi_e * e[t - 1] + rng.normal(0.0, 0.22, size=C)
    nu = rng.normal(0.0, 0.10, size=(T, C))
    return f @ W + e + nu


def _fixture(seed: int = 44):
    T, C, H = 760, 12, 8
    y = _synthetic_data(T=T, C=C, seed=seed)
    fit_end, cal_end = 400, 600
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)
    p = {
        "y": y,
        "y_std": y_std,
        "x": x,
        "s": s,
        "o": o,
        "dt": 0.5,
        "fit_start": 0,
        "fit_end": fit_end,
        "cal_start": fit_end,
        "cal_end": cal_end,
        "test_start": cal_end,
        "test_end": T,
        "chart": chart,
        "pca3_ev_fit": float(chart.explained_variance_ratio_ or 0.0),
    }
    gen = IntegratedMAGIDGenerator().fit(
        chart,
        y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=0.5, step_frames=H, seed=seed,
    )
    rec = {
        "record_id": f"synthetic_{seed}",
        "cohort": "synthetic",
        "first_frame": 0.0,
        "half_period": float(2 * H),
    }
    protocol = {
        "history_grid": {
            "max_lag_macro_cap": 4,
            "stride_frames": H,
            "min_fit_rows": 4,
            "alpha_grid": [0.3, 3.0, 30.0],
            "tdepca_ranks": [2, 4],
            "target_rank": 4,
        }
    }
    return gen, p, rec, protocol, H, C, cal_end


def test_ridge_solver_primal_dual_matches_direct_solve() -> None:
    rng = np.random.default_rng(101)
    for n, d in ((24, 5), (5, 24)):
        X = rng.normal(size=(n, d))
        Y = rng.normal(size=(n, 3))
        solver = b3._RidgeSolver(X, Y)
        for alpha in (0.3, 3.0, 30.0):
            direct = np.linalg.solve(
                X.T @ X + float(alpha) * np.eye(d, dtype=np.float64),
                X.T @ Y,
            )
            assert np.allclose(solver.solve(alpha), direct, rtol=1e-10, atol=1e-12)


def test_filter_ar1_white_is_causal_and_denoises_known_process() -> None:
    rng = np.random.default_rng(9)
    T, C = 480, 3
    phi = np.full(C, 0.85)
    q = np.full(C, 0.18)
    obs = 0.25
    e = np.zeros((T, C), dtype=np.float64)
    e[0] = rng.normal(0.0, np.sqrt(q[0] / (1.0 - phi[0] ** 2)), size=C)
    for t in range(1, T):
        e[t] = phi * e[t - 1] + rng.normal(0.0, np.sqrt(q), size=C)
    w = e + rng.normal(0.0, np.sqrt(obs), size=(T, C))

    e_hat, e_var = b3.filter_ar1_white(w, phi, q, np.full(C, obs))
    raw_mse = float(np.mean((w - e) ** 2))
    filtered_mse = float(np.mean((e_hat - e) ** 2))
    assert filtered_mse < raw_mse
    assert np.isfinite(e_hat).all() and np.isfinite(e_var).all()
    assert np.min(e_var) >= 0.0

    prefix, _ = b3.filter_ar1_white(w[:200], phi, q, np.full(C, obs))
    assert np.allclose(prefix, e_hat[:200], rtol=0.0, atol=1e-12)


def test_probe_metadata_shapes_and_causal_state_equivalence() -> None:
    gen, p, rec, protocol, H, C, cal_end = _fixture()
    probe = b3.fit_history_heads(gen, p, rec, protocol)
    meta = probe.metadata

    assert meta["fit"]["start_frame"] == 0
    assert meta["fit"]["end_frame_exclusive"] == p["fit_end"]
    assert meta["cal"]["start_frame"] == p["fit_end"]
    assert meta["cal"]["end_frame_exclusive"] == p["cal_end"]
    assert meta["H"] == H and meta["channels"] == C
    assert meta["feature_layout"]["markov_base_dim"] == 15 + 3 * C + 16
    json.dumps(meta, allow_nan=False)
    assert set(meta["selected"]) == set(b3.ARM_ORDER)
    assert meta["phase"]["periodic"] is True
    for name in b3.HISTORY_ARMS:
        assert meta["candidate_cal_scores"][name] is not None

    origins = np.asarray([cal_end + 2 * H, cal_end + 5 * H], dtype=np.int64)
    paths = b3.roll_history_paths(probe, origins, steps=2, draws=3, seed=17)
    assert set(paths) == set(b3.ARM_ORDER)
    for name in b3.ARM_ORDER:
        assert paths[name].shape == (3, origins.size, 2 * H, C)
        assert paths[name].dtype == np.float64
        assert np.isfinite(paths[name]).all()

    # Precomputed causal sequences must match the generator's own state builder
    # for every explicit state component except the filtered e (intentional).
    seq = b3._causal_state_sequences(gen, p, int(origins.max()))
    ours = b3._state_at(seq, int(origins[0]), H, C, gen.B)
    theirs = gen.initial_state_at(
        int(origins[0]),
        p["y_std"][: origins[0] + 1],
        p["x"][: origins[0] + 1],
        p["s"][: origins[0] + 1],
        p["o"][: origins[0] + 1],
    )
    for name in ("x", "x_prev", "s", "s_prev", "o", "o_perp", "r", "psi"):
        assert np.allclose(getattr(ours, name), getattr(theirs, name), rtol=0.0, atol=1e-12)
    assert not np.allclose(ours.e, theirs.e)


def test_same_rng_stream_and_recursive_generated_history_feedback() -> None:
    gen, p, rec, protocol, H, C, cal_end = _fixture(seed=55)
    probe = b3.fit_history_heads(gen, p, rec, protocol)
    origins = np.asarray([cal_end + 2 * H], dtype=np.int64)

    # With zero correction coefficients all corrected arms must be bitwise
    # identical to the unmodified Filtered reference: one fresh RNG per arm with
    # the same seed gives identical stochastic innovations.
    zeroed = b3.fit_history_heads(gen, p, rec, protocol)
    for name in b3.CORRECTED_ARMS:
        zeroed.arms[name].coef_[:] = 0.0
    paths_zero = b3.roll_history_paths(zeroed, origins, steps=2, draws=2, seed=23)
    for name in b3.CORRECTED_ARMS:
        assert np.array_equal(paths_zero[name], paths_zero["Filtered"])

    # A constant correction injected at the first macro endpoint must change the
    # second macro through IntegratedState.e; a direct one-shot forecast head
    # would leave later autonomous frames untouched.
    const = np.full((1, C), 0.05, dtype=np.float64)
    probe.arms["Markov"].predict = lambda features, _c=const: np.repeat(_c, features.shape[0], axis=0)
    paths = b3.roll_history_paths(probe, origins, steps=2, draws=1, seed=23)
    second_macro_diff = np.max(np.abs(paths["Markov"][:, :, H:, :] - paths["Filtered"][:, :, H:, :]))
    assert second_macro_diff > 1e-10


def test_no_future_observation_leakage_in_fit_or_roll() -> None:
    gen, p, rec, protocol, H, C, cal_end = _fixture(seed=66)
    probe = b3.fit_history_heads(gen, p, rec, protocol)

    # Fit must be identical when all test arrays are removed from p.
    p_cut = dict(p)
    for key in ("y", "y_std", "x", "s", "o"):
        p_cut[key] = np.asarray(p[key])[:cal_end].copy()
    probe_cut = b3.fit_history_heads(gen, p_cut, rec, protocol)
    assert probe.metadata["selected"].keys() == probe_cut.metadata["selected"].keys()
    for name in b3.CORRECTED_ARMS:
        assert np.allclose(probe.arms[name].coef_, probe_cut.arms[name].coef_, rtol=0.0, atol=1e-12)
    assert probe.metadata["cal_scores"] == probe_cut.metadata["cal_scores"]

    # Future observations after a test origin must not affect a rollout from it.
    origins = np.asarray([cal_end + 3 * H], dtype=np.int64)
    p_future = dict(p)
    for key in ("y", "y_std", "x", "s", "o"):
        arr = np.asarray(p[key]).copy()
        arr[origins[0] + 1 :] = 1.0e6
        p_future[key] = arr
    probe_future = b3.fit_history_heads(gen, p_future, rec, protocol)
    base_paths = b3.roll_history_paths(probe, origins, steps=2, draws=2, seed=31)
    future_paths = b3.roll_history_paths(probe_future, origins, steps=2, draws=2, seed=31)
    for name in b3.ARM_ORDER:
        assert np.array_equal(base_paths[name], future_paths[name])

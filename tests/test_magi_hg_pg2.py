"""PG2 controls for residual memory, scoring, chronology, and paired acceptance."""
from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.zebrafish_v2_round import pg2_slow_fast_generation as pg2
from experiments.zebrafish_v2_round import z1_dimension_scan as z1


def test_white_and_colored_use_same_steady_state_but_different_memory():
    phi = np.array([[0.4, -0.6], [0.5, 0.3]])
    color = pg2.Generator(np.array([0.8]), phi, np.linalg.cholesky(np.eye(2) - phi @ phi.T), np.eye(3), np.zeros(3))
    white = pg2._white_control(color)
    np.testing.assert_allclose(phi @ phi.T + color.residual_chol @ color.residual_chol.T,
                               white.residual_chol @ white.residual_chol.T, atol=1e-14)
    a, b = np.array([0.5, 2., -1.]), np.array([0.5, 1., 3.])

    def sample(model, start):
        return pg2._rollout(model, start, 3, 4, np.random.default_rng(22))

    np.testing.assert_array_equal(sample(white, a), sample(white, b))
    difference = sample(color, a) - sample(color, b)
    np.testing.assert_array_equal(difference[:, :, 0], 0.)
    expected = np.stack([np.linalg.matrix_power(phi, h) @ (a - b)[1:] for h in (1, 2, 3)])
    np.testing.assert_allclose(difference[:, :, 1:], np.broadcast_to(expected, (4, 3, 2)), atol=1e-14)
    np.testing.assert_array_equal(sample(color, a)[:, :, 0], sample(white, a)[:, :, 0])


def test_residual_fit_recovers_cross_lag_and_matches_fit_marginal():
    proto = pg2._load_protocol()
    rng = np.random.default_rng(4)
    states = rng.normal(size=(1500, 3))
    true_F = np.array([[0.45, 0.37], [-0.28, 0.63]])
    for i in range(1, len(states)):
        states[i, 1:] += true_F @ states[i - 1, 1:]
    design = proto["design"]
    probe_fit = states - states.mean(axis=0)
    color, projected = pg2._fit_generator(states, states, probe_fit, 1, 0.5, [1/1024, 4.0], design)
    assert np.linalg.norm(color.residual_F, ord=2) <= design["residual_contraction_cap"] + 1e-12
    assert abs(color.residual_F[0, 1]) > 0.2 and abs(color.residual_F[1, 0]) > 0.2
    np.testing.assert_allclose(projected[:, 1:].T @ projected[:, 1:] / len(projected), np.eye(2), atol=2e-6)
    same = color.residual_F @ color.residual_F.T + color.residual_chol @ color.residual_chol.T
    np.testing.assert_allclose(same, np.eye(2), atol=1e-13)
    white = pg2._white_control(color)
    np.testing.assert_array_equal(white.readout, color.readout)
    np.testing.assert_array_equal(white.probe_sd, color.probe_sd)
    np.testing.assert_allclose(projected @ color.readout, probe_fit, atol=1e-13)


def test_autonomous_stationary_sampler_preserves_analytical_marginals():
    phi = np.array([[0.6, 0.3], [0.0, 0.8]])
    B = np.array([[0.5, -1.0], [0.8, 0.4], [-0.25, 0.5]])
    noise = np.array([0.2, 0.4])
    model = pg2.Generator(np.array([0.997]), phi, np.linalg.cholesky(np.eye(2) - phi @ phi.T), B, noise)
    paths = pg2._rollout(model, None, 10, 14000, np.random.default_rng(44))
    expected = B.T @ B + np.diag(noise**2)
    for frame in (0, 9):
        np.testing.assert_allclose(np.cov(paths[:, frame, :], rowvar=False), expected, atol=0.04)


def test_covariance_statistics_match_v2_definition_and_energy_score():
    rng = np.random.default_rng(15)
    y = rng.normal(size=(4, z1.PATH_STEPS, z1.N_SPATIAL + 2))
    scoring = {**pg2._load_protocol()["scoring"], "lags_frames": z1.LAGS, "spatial_probe_prefix": z1.N_SPATIAL}
    amplitude2, spatial, lag = z1._path_statistics(y)
    derived = pg2._path_statistics(y, scoring)
    np.testing.assert_allclose(derived["amplitude"] ** 2, amplitude2, atol=1e-14)
    np.testing.assert_allclose(derived["spatial_cov"], spatial, atol=1e-14)
    np.testing.assert_allclose(derived["temporal_cov"], lag, atol=1e-14)
    np.testing.assert_allclose(derived["psd"].sum(axis=0), 1.0, atol=1e-14)
    obs = y[0]
    truth = pg2._path_statistics(obs[None, :, :], scoring)
    ideal = pg2._ensemble(np.broadcast_to(obs, y.shape), scoring)
    errs = pg2._score(ideal, obs, truth)
    assert max(abs(errs[n]) for n in ("path_es", "amplitude", "spatial_cov", "temporal_cov", "acf", "psd_tv")) < 1e-14
    distant = pg2._ensemble(np.broadcast_to(obs + 2.0, y.shape), scoring)
    assert pg2._score(distant, obs, truth)["path_es"] == pytest.approx(2.)


def test_anchor_reads_current_and_past_only_and_windows_do_not_overlap():
    x = np.arange(48.0).reshape(16, 3)
    chart = {"center": np.zeros(3), "scale": np.ones(3), "V": np.eye(3)}
    altered = x.copy()
    altered[7:] += 1e6
    original = pg2._prefix_anchor(x, chart, 12, 2, 0.5, 180.)
    perturbed = pg2._prefix_anchor(altered, chart, 12, 2, 0.5, 180.)
    truncated = pg2._prefix_anchor(x, chart, 7, 2, 0.5, 180.)
    np.testing.assert_array_equal(original[:7], perturbed[:7])
    np.testing.assert_array_equal(original[:7], truncated)
    assert np.max(perturbed[7] - original[7]) > 1000.
    starts = pg2._origins([5040, 7560], 55, 16)
    assert starts[0] == 5040 and starts[-1] == 7460 and np.min(np.diff(starts)) >= 55
    with pytest.raises(ValueError, match="Insufficient"):
        pg2._origins([0, 60], 55, 2)


def test_fail_closed_protocol_and_inherited_loader(tmp_path):
    proto = pg2._load_protocol()
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(proto), encoding="utf-8")
    with pytest.raises(ValueError, match="pre-run lock"):
        pg2._load_protocol(edited)
    with pytest.raises(ValueError, match="loader does not match"):
        pg2._inherited_protocol({**proto["input_lock"], "loader_sha256": "0" * 64})


def test_coloring_signal_does_not_override_absolute_and_both_fish_gates():
    proto = pg2._load_protocol()

    def row(es, temporal, amplitude=0.13):
        return {"conditional": {"mean": {"path_es": es, "amplitude": amplitude,
                                         "spatial_cov": 0.05, "temporal_cov": temporal}},
                "numeric": {"pass": True}}

    budget = {pg2.DIAGONAL: row(1.0, 0.13), pg2.SLOW_FAST: row(0.94, 0.09),
              pg2.WHITE: row(0.97, 0.13), pg2.COLORED: row(0.93, 0.07)}
    fish = {fid: {"budgets": {"64": dict(budget), "32": dict(budget)}} for fid in pg2.pg1.DEVELOPMENT_FISH}
    actual = pg2._accept(fish, proto)
    assert actual["promotion"][pg2.COLORED]["pass"] and actual["coloring_signal"]["pass"]
    fish[pg2.pg1.DEVELOPMENT_FISH[1]]["budgets"]["64"][pg2.COLORED] = row(0.93, 0.07, amplitude=0.16)
    actual = pg2._accept(fish, proto)
    assert not actual["promotion"][pg2.COLORED]["pass"] and actual["coloring_signal"]["pass"]
    fish[pg2.pg1.DEVELOPMENT_FISH[1]]["budgets"]["64"][pg2.COLORED] = row(0.981, 0.07)
    assert not pg2._accept(fish, proto)["coloring_signal"]["pass"]

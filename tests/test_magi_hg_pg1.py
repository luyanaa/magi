"""PG1 checks on exact synthetic dynamics and the locked scoring boundary."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_lyapunov

from decoder.continuous_time_prior import van_loan_discretize
from experiments.zebrafish_v2_round import pg1_structured_ou as pg1


@pytest.mark.parametrize("symmetric", [False, True])
def test_exact_latent_loss_gradient_including_repeated_poles(symmetric):
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(2, 30, 4))
    past, cross = x.T @ x / len(x), y.T @ x / len(x)
    F = -0.5 * np.eye(4)
    direction = rng.normal(size=F.shape)
    if symmetric:
        direction = 0.5 * (direction + direction.T)
    else:
        F[0, 1], F[1, 0] = -1.1, 1.1
    loss, gradient = pg1._loss_gradient(F, past, cross, 0.5, symmetric=symmetric)

    def reference(f):
        residual = x @ expm(0.5 * f).T - y
        return 0.5 * ((residual**2).sum() - (y**2).sum()) / len(y)

    assert loss == pytest.approx(reference(F), abs=1e-13)
    fd = (reference(F + 1e-6 * direction) - reference(F - 1e-6 * direction)) / 2e-6
    assert np.sum(gradient * direction) == pytest.approx(fd, abs=1e-8)


@pytest.mark.parametrize("oscillatory", [False, True])
def test_structured_fit_recovers_predictable_mixing(oscillatory):
    cfg = pg1._load_protocol()["fit"]
    dt = 0.5
    if oscillatory:
        F = np.array([[-0.35, -0.8, 0., 0.], [0.8, -0.55, 0., 0.],
                      [0., 0., -0.7, 0.4], [0., 0., -0.4, -0.6]])
        fit_fn = pg1._fit_oscillatory
    else:
        U = np.array([[0.45, 0.0], [0.6, 0.1], [-0.3, 0.5], [0.0, 0.4]])
        F = -0.25 * np.eye(4) - U @ U.T
        fit_fn = pg1._fit_coupled
    expected = expm(F * dt)
    gram = np.eye(4) + 0.2
    rates = pg1._diagonal(gram, expected @ gram, dt, cfg["damping_rates_per_s"])
    fitted = fit_fn(gram, expected @ gram, rates, dt, cfg)
    err = np.linalg.norm(expm(fitted.F * dt) - expected)
    baseline_err = np.linalg.norm(np.diag(np.exp(-dt * rates)) - expected)
    assert not fitted.optimizer_failures
    assert err < 0.12 * baseline_err
    assert np.linalg.eigvalsh(-0.5 * (fitted.F + fitted.F.T)).min() >= cfg["damping_rates_per_s"][0] - 1e-12
    if oscillatory:
        assert np.count_nonzero(np.linalg.eigvals(fitted.F).imag > 0.1) == 2


def test_stationary_discretization_matches_van_loan_and_handles_long_intervals():
    F = np.array([[-1.0, -0.9], [0.9, -0.2]])
    diffusion = np.diag([0.4, 0.1])
    P = solve_continuous_lyapunov(F, -diffusion)
    a, q = pg1._step(F, P, 0.37)
    a_ref, _, q_ref = van_loan_discretize(F, diffusion, 0.37)
    np.testing.assert_allclose(a, a_ref, atol=1e-12)
    np.testing.assert_allclose(q, q_ref, atol=1e-12)
    a_long, q_long = pg1._step(F, P, 2000.0)
    np.testing.assert_allclose(a_long, 0.0, atol=1e-12)
    np.testing.assert_allclose(q_long, P, atol=1e-12)
    # A dissipative latent F need not be contractive in the task readout metric.
    assert pg1._task_gain(a, np.diag([1.0, 20.0]), 4, 1e-12) > 1.0
    assert pg1._task_gain(a, np.array([[1.0, 0.0]]), 4, 1e-12) is None


def test_valid_oscillator_passes_full_numeric_gate_at_mixed_timesteps():
    proto = pg1._load_protocol()
    F = np.array([[-0.2, -0.8], [0.8, -0.2]])
    z = np.column_stack((np.cos(np.arange(70.0)), np.sin(np.arange(70.0))))
    origins = {"eval": np.array([9])}
    row = pg1._score_arm(pg1.DriftFit(F), z, z, np.eye(2), np.ones(2), np.eye(2),
                         origins, {"eval": z[origins["eval"]]}, proto)
    assert row["numeric"]["pass"]
    assert row["numeric"]["resolved_pairs"] == 1
    assert row["numeric"]["transition_semigroup_err"] < 1e-12
    assert row["numeric"]["cov_semigroup_err"] < 1e-12
    json.dumps(row, allow_nan=False)


def test_hidden_probe_scoring_uses_only_origin_state_and_full_in_split_targets():
    z = np.arange(1.0, 9.0).reshape(-1, 1)
    probes = np.zeros_like(z)
    H, noise = np.array([[2.0]]), np.array([1.0])
    A, Q = np.array([[0.3]]), np.array([[0.4]])
    idx = pg1._origins([2, 8], 2, 2)
    np.testing.assert_array_equal(idx, [2, 4])
    with pytest.raises(ValueError, match="No complete"):
        pg1._origins([2, 4], 2, 2)
    chart = {"center": np.zeros(1), "scale": np.ones(1), "V": np.ones((1, 1))}

    def score_at_start(context):
        origin_state = pg1._project_origins(context, idx, chart, np.ones(1))
        return pg1._score_split(origin_state, probes, idx, H, noise, {2: (A, Q)})["2"]

    score = score_at_start(z)
    np.testing.assert_allclose(score["rmse"], np.sqrt(np.mean(np.square([1.8, 3.0]))))
    z_mutated = z.copy()
    z_mutated[[3, 5, 6, 7]] = 1e5
    assert score_at_start(z_mutated) == score
    z_mutated[4] = 50
    assert score_at_start(z_mutated)["rmse"] > score["rmse"]


def test_panels_keep_only_fit_valid_rois_and_never_use_probe_as_input():
    t = np.arange(8.0)
    raw = np.c_[t, np.ones(8), t, t**2, np.r_[t[:7], np.nan], -t, 2 * t, 3 * t, 4 * t]
    spec = {"historical_design_count": 3, "context_rois": 2, "probe_rois": 2, "roi_seed_first_fish": 4}
    x, y = pg1._panels(raw, spec, 0)
    chosen = np.random.default_rng(4).permutation([0, 3, 5, 6, 7, 8])
    np.testing.assert_array_equal(x, np.sort(chosen[:2]))
    np.testing.assert_array_equal(y, np.sort(chosen[3:5]))
    assert not np.intersect1d(x, y).size


def test_byte_lock_and_roster_fail_before_opening_traces(tmp_path):
    proto = pg1._load_protocol()
    proto["data"]["fish"][0]["id"] = "not_a_development_fish"
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(proto), encoding="utf-8")
    with pytest.raises(ValueError, match="pre-run lock"):
        pg1._load_protocol(path)
    with pytest.raises(ValueError, match="ordered development fish"):
        pg1._read_development_fish(tmp_path, proto["data"], 0)
    target = tmp_path / pg1.DEVELOPMENT_FISH[0]
    target.symlink_to(tmp_path / "other_data", target_is_directory=True)
    with pytest.raises(ValueError, match="does not follow links"):
        pg1._read_development_fish(tmp_path, pg1._load_protocol()["data"], 0)


def test_promotion_uses_both_fish_both_diagonal_references_and_primary_dim():
    def arm(long, short=1.0, nll=0.0, pairs=1):
        return {"eval": {"9": {"rmse": short}, "55": {"rmse": long, "marginal_nll": nll}},
                "numeric": {"pass": True, "task_gain": 1.1, "resolved_pairs": pairs}}

    rows = {pg1.DIAGONAL: arm(1.0), pg1.LEGACY: arm(0.99), pg1.COUPLED: arm(0.90), pg1.OSCILLATORY: arm(0.90)}
    fish = {fish_id: {"ranks": {"64": dict(rows), "32": dict(rows)}} for fish_id in pg1.DEVELOPMENT_FISH}
    proto = pg1._load_protocol()
    assert pg1._accept(fish, proto)[pg1.COUPLED]["pass"]
    fish[pg1.DEVELOPMENT_FISH[1]]["ranks"]["64"][pg1.COUPLED] = arm(0.985)
    fish[pg1.DEVELOPMENT_FISH[1]]["ranks"]["64"][pg1.OSCILLATORY] = arm(0.9, pairs=0)
    accepted = pg1._accept(fish, proto)
    assert not accepted[pg1.COUPLED]["pass"]  # better than matched OU, but not by 1% vs legacy
    assert not accepted[pg1.OSCILLATORY]["pass"]

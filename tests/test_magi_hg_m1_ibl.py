"""M1 invariants using generated time series, never the M0 evidence as test input."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.magi_hg_round import m1_ibl_regional_baseline as m1


def _protocol():
    return m1._pinned_json(m1.PROTOCOL, m1.PROTOCOL_SHA256)


def _training():
    rng = np.random.default_rng(87)
    values = np.empty((300, 2))
    values[0] = 0.0
    noise = rng.multivariate_normal([0.0, 0.0], [[0.15, 0.07], [0.07, 0.2]], size=299)
    a = np.array([[0.05, 0.65], [0.15, 0.5]])
    for i, e in enumerate(noise, 1):
        values[i] = a @ values[i - 1] + e
    return 10.0 + values * np.array([1.0, 2.0])


def test_exact_multistep_moments_include_earlier_innovations():
    a = np.array([[0.0, 0.8], [0.0, 0.25]])
    q = np.array([[0.5, 0.2], [0.2, 0.6]])
    moments = m1._moments(m1.GaussianAR(a, q), {1, 3})
    power, cov = moments[3]
    np.testing.assert_allclose(power @ [0.0, 1.0], [0.05, 0.015625])
    np.testing.assert_allclose(cov, q + a @ q @ a.T + (a @ a) @ q @ (a @ a).T)
    stationary = m1._stationary(m1.GaussianAR(a, q))
    np.testing.assert_allclose(stationary, a @ stationary @ a.T + q)


def test_noise_control_keeps_point_forecasts_and_changes_joint_density():
    p = _protocol()
    result = m1._evaluate(_training().tolist(), p)
    fit = result["fit_models_in_z"]
    d, f = fit["diag_ar1_diag_q"], fit["diag_ar1_full_q"]
    np.testing.assert_array_equal(d["a"], f["a"])
    np.testing.assert_array_equal(np.diag(d["q"]), np.diag(f["q"]))
    assert d["q"][0][1] == 0.0 and f["q"][0][1] > 0.05
    for lead in ("1", "5", "15", "30"):
        diag, full = (result["forecast"]["by_arm"][arm][lead] for arm in ("diag_ar1_diag_q", "diag_ar1_full_q"))
        assert diag["rmse_hz_per_unit"] == full["rmse_hz_per_unit"]
        assert abs(diag["joint_nll_nats"] - full["joint_nll_nats"]) > 0.01
    assert fit["shared_contrast_full_q"]["a"][0][0] == pytest.approx(fit["shared_contrast_full_q"]["a"][1][1])
    var = fit["ridge_var1_full_q"]
    assert var["a"][0][1] > var["a"][1][0] and var["a_norm_2"] <= p["model"]["transition_norm_cap"]


def test_nonnormal_ridge_is_capped_by_gain_not_eigenvalues():
    phase = 2.0 * np.pi * np.arange(180) / 12
    fit = 10.0 + np.column_stack((np.sin(phase), np.sin(phase + 0.32)))
    cfg = _protocol()["model"]
    mean, scale, models = m1._fit_models(fit, cfg)
    z = (fit - mean) / scale
    design, target = z[:-1], z[1:]
    raw = np.linalg.lstsq(
        np.vstack((design, np.sqrt(len(design) * cfg["ridge_per_fit_pair"]) * np.eye(2))),
        np.vstack((target, np.zeros((2, 2)))), rcond=None,
    )[0].T
    assert np.abs(np.linalg.eigvals(raw)).max() < 1.0
    assert np.linalg.norm(raw, ord=2) > 1.0
    final = models["ridge_var1_full_q"].a
    assert np.linalg.norm(final, ord=2) == pytest.approx(cfg["transition_norm_cap"])
    np.testing.assert_allclose(final, raw * cfg["transition_norm_cap"] / np.linalg.norm(raw, ord=2))


def test_matched_groups_exclude_earlier_gap_and_future_as_forecast_inputs():
    p = _protocol()
    z = np.arange(120.0).reshape(60, 2)
    model = m1.GaussianAR(np.array([[0.0, 0.2], [0.4, 0.0]]), np.eye(2))
    forecast = m1._forecast(z, np.array([1.0, 2.0]), {"known": model}, 240, p["forecast"],
                            point_only_arm=p["model"]["point_only_arm"])
    groups = forecast["origin_groups"]
    assert (groups["primary"]["last_origin_bin"], groups["primary"]["count"]) == (294, 55)
    assert (groups["secondary"]["last_origin_bin"], groups["secondary"]["count"]) == (269, 30)
    for lead, n in [(1, 55), (5, 55), (15, 30), (30, 30)]:
        error = (z[lead:lead+n] - z[:n] @ np.linalg.matrix_power(model.a, lead).T) * [1.0, 2.0]
        np.testing.assert_allclose(forecast["by_arm"]["known"][str(lead)]["rmse_hz_per_unit"],
                                   np.sqrt(np.mean(error**2, axis=0)))


def test_embargo_is_unread_and_evaluation_perturbation_cannot_change_fit_or_rollouts():
    p = _protocol()
    rows = _training().tolist()
    before = m1._evaluate(rows, p)
    rows[180:240] = [None] * 60  # Fails if interpreted as any observations.
    assert m1._evaluate(rows, p) == before
    rows[240:] = [[v + 10.0, w + 20.0] for v, w in rows[240:]]
    after = m1._evaluate(rows, p)
    assert after["fit_models_in_z"] == before["fit_models_in_z"]
    assert after["fit_mean_hz_per_unit"] == before["fit_mean_hz_per_unit"]
    for arm, result in before["generation"]["by_arm"].items():
        counterpart = after["generation"]["by_arm"][arm]
        assert result["envelope"] == counterpart["envelope"]
        assert result["path_energy_fit_z"] < counterpart["path_energy_fit_z"]
    assert after["forecast"] != before["forecast"]  # The targets are still evaluated.


def test_rollout_initialization_and_no_hidden_rate_clipping():
    a, q = 0.5 * np.eye(2), 3.0 * np.eye(2)
    model = m1.GaussianAR(a, q)
    start = np.array([[-1.0, 1.0]])
    innovations = np.array([[[0.0, 0.0], [1.0, -1.0]]])
    p = m1._stationary(model)
    np.testing.assert_array_equal(p, 4.0 * np.eye(2))
    trajectory = m1._unconditional_paths(model, p, start, innovations)[0]
    np.testing.assert_allclose(trajectory, [[-2.0, 2.0], [-1.0, 1.0], [-0.5 + np.sqrt(3.0), 0.5 - np.sqrt(3.0)]])


def test_psd_and_spatial_statistics_use_the_same_window():
    cfg = _protocol()["generation"]
    t = np.arange(60)
    low_then_fast = np.column_stack((1.0 + np.sin(2*np.pi*t/30), 10.0 + np.cos(2*np.pi*t/4)))
    features = m1._features(low_then_fast, cfg, 1.0)
    np.testing.assert_allclose(features["mean_hz_per_unit"], [1.0, 10.0], atol=1e-12)
    np.testing.assert_allclose(features["population_cov_hz2"], np.eye(2) * 0.5, atol=1e-12)
    np.testing.assert_allclose(features["psd_low_fraction_by_region"], [1.0, 0.0], atol=1e-12)
    assert abs(features["cross_region_corr"]) < 1e-12


def test_modified_protocol_bytes_are_rejected(tmp_path):
    f = tmp_path / "protocol.json"
    f.write_bytes(m1.PROTOCOL.read_bytes().rstrip())
    with pytest.raises(ValueError, match="Locked SHA-256 mismatch"):
        m1._pinned_json(f, m1.PROTOCOL_SHA256)

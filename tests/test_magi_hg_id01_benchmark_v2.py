from dataclasses import replace

import numpy as np
import pytest

from experiments.magi_hg_round import id01_benchmark_v2 as runner, id01_information as info, id01_launch as legacy


def test_output_covariance_includes_measurement_noise_only_at_matching_times():
    system = info.System(np.diag([.5, .6]), np.eye(2), np.array([[1., 0.]]), np.array([2., 3.]),
                         np.diag([2., 7.]), np.diag([.5, .8]), np.array([[.25]]))
    u = np.array([[.2, -.9], [1., -1.]])
    np.testing.assert_allclose(info.mean_path(system, u), [2., 1.2, 1.6], atol=1e-14, rtol=0.)
    np.testing.assert_allclose(info.output_covariance(system, 2), [[2.25, 1., .5], [1., 1.25, .5], [.5, .5, 1.0]],
                               atol=1e-14, rtol=0.)


def test_similarity_requires_transforming_stochastic_coordinates_as_well_as_means():
    system = info.System(np.array([[.8, .2], [-.15, .66]]), np.eye(2), np.array([[1., 0.]]), np.array([.4, -.2]),
                         np.diag([.4, .3]), np.diag([.1, .2]), np.array([[.12]]))
    t = np.array([[1.4, .3], [-.2, 1.]])
    similarity = system.similar(t)
    u = np.array([[1., 0.], [0., 1.]])
    exact = info.output_covariance(system, 2)
    wrong = replace(similarity, q=system.q)
    np.testing.assert_allclose(info.mean_path(system, u), info.mean_path(wrong, u), atol=1e-14, rtol=0.)
    np.testing.assert_allclose(exact, info.output_covariance(similarity, 2), atol=1e-14, rtol=0.)
    assert np.max(np.abs(exact - info.output_covariance(wrong, 2))) > .01


def test_a_missing_direction_cannot_be_repaired_by_a_positive_noise_information_score():
    cfg = runner.contract.pinned_json(runner.PROTOCOL)["id0_fisher"]
    result = info.fisher_benchmark({**cfg, "steps": 16})
    r = {s["name"]: s for s in result["scenarios"]}
    assert r["mixed_rank1"]["state_observability_rank"] == r["mixed_rank2"]["state_observability_rank"] == 2
    assert r["mixed_rank1"]["B_fisher_rank"] == 2 and r["mixed_rank2"]["B_fisher_rank"] == 4
    np.testing.assert_array_equal(np.asarray(r["hidden_rank2"]["B_fisher"])[2:], 0.)
    np.testing.assert_array_equal(r["mixed_zero"]["B_fisher"], np.zeros((4, 4)))
    assert r["mixed_zero"]["log_process_variance_fisher"] == pytest.approx(r["mixed_rank2"]["log_process_variance_fisher"])
    assert r["mixed_zero"]["log_process_variance_fisher"] > 0


def test_unit_noise_oracle_uses_the_past_mean_reliability_and_only_that_gain():
    k0, k1 = legacy._normalized_kernels(28)
    b, f, snr = .5, .5, .64
    r2 = b*b / (b*b + 1/18)
    cond = 1 + (1 - r2) * (b*b + snr*f*f)
    inc = snr * f*f * r2
    geom = info.prestate(0., b, 18, 4, len(k0), False)
    result = info.population_mse(geom, snr, b, f, k1)
    assert geom.z_explained == pytest.approx(r2)
    assert result == pytest.approx({"conditional_kernel": cond, "fixed_kernel": cond + inc,
                                    "no_response": cond + inc + snr*(1 - f*f)}, abs=1e-14)


def test_unknown_prestate_blocks_trial_modulation_but_not_the_fixed_kernel():
    _, k1 = legacy._normalized_kernels(28)
    available = info.prestate(.75, 0., 18, 4, len(k1), False)
    hypothetical = info.prestate(.75, 0., 18, 4, len(k1), True)
    observed = info.population_mse(available, .64, 0., .5, k1)
    oracle = info.population_mse(hypothetical, .64, 0., .5, k1)
    assert observed["fixed_kernel"] == observed["conditional_kernel"]
    assert observed["no_response"] > observed["conditional_kernel"]
    assert oracle["fixed_kernel"] - oracle["conditional_kernel"] == pytest.approx(.16)
    null = info.population_mse(hypothetical, 0., 0., .5, k1)
    assert len(set(null.values())) == 1


def test_independent_correlated_trial_draws_match_the_population_oracle():
    protocol = runner.contract.pinned_json(runner.PROTOCOL)
    _, _, cfg = runner.locked_inputs(protocol)
    s = protocol["id1_oracle_diagnostic"]
    result = info._mc_witness(s["witness_cells"][2], 2, {**s, "validation_trials_per_cell": 512}, cfg,
                              legacy._normalized_kernels(28))
    for mode in result["information_sets"].values():
        assert mode["conditional_kernel"]["trial_mean_mse"] < mode["fixed_kernel"]["trial_mean_mse"]
        assert mode["conditional_kernel"]["mc_se"] > 0

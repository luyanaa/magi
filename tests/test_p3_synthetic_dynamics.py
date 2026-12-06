import json
from pathlib import Path

import numpy as np

from tools import p3_synthetic_dynamics as dynamics
from tools import p3_conditional_distribution_audit as audit


P3A_PROTOCOL = Path("results/blocker_b/p3_a_protocol.json")


def test_saved_ridge_decode_matches_frozen_standardized_prediction():
    protocol = json.loads(P3A_PROTOCOL.read_text(encoding="utf-8"))
    true_model, learned_model, _ = dynamics.load_models(protocol)
    result_path = dynamics.ROOT / protocol["source_artifacts"]["saved_model_result"]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    saved = result["learned_ridge_models"]["full_new_observation"]
    rng = np.random.default_rng(20261023)
    history = rng.normal(size=true_model.transition.shape[0])
    control = rng.normal(size=true_model.control.shape[1])
    feature = np.concatenate((history, control))
    predicted_observation = (
        (feature - np.asarray(saved["x_mean"])) / np.asarray(saved["x_scale"])
        @ np.asarray(saved["beta"])
        + np.asarray(saved["y_mean"])
    )
    expected_history = np.concatenate((predicted_observation, history[:-3]))
    learned_history = (
        learned_model.transition @ history
        + learned_model.control @ control
        + learned_model.offset
    )

    assert np.allclose(learned_history, expected_history, rtol=0.0, atol=1e-12)


def test_projected_oracle_integrates_hidden_history_uncertainty():
    transition = np.array([[0.5, 0.3], [0.0, 0.25]])
    stationary = np.eye(2)
    innovation = stationary - transition @ transition.T
    model = dynamics.HistoryModel(
        transition=transition,
        control=np.zeros((2, 1)),
        offset=np.zeros(2),
        innovation_covariance=innovation,
        projection=np.array([[1.0, 0.0]]),
    )
    gain, conditional = dynamics.projected_prior(model, stationary)
    projected_mean, projected_covariance = dynamics.projected_state_moments(
        model,
        np.array([2.0]),
        np.zeros(2),
        gain,
        conditional,
        [np.zeros(1)],
    )
    full_mean, full_covariance = dynamics.full_history_moments(
        model, np.array([2.0, 0.0]), [np.zeros(1)]
    )

    assert np.allclose(projected_mean[0], np.array([1.0]), atol=1e-12)
    assert np.isclose(projected_covariance[0, 0, 0], 0.75, atol=1e-12)
    assert np.isclose(full_covariance[0, 0, 0], 0.66, atol=1e-12)
    assert projected_covariance[0, 0, 0] > full_covariance[0, 0, 0]
    assert np.allclose(full_mean[0], projected_mean[0], atol=1e-12)


def test_singular_gaussian_sampling_preserves_null_directions():
    covariance = np.array([[2.0, 0.0], [0.0, 0.0]])
    mean = np.array([1.0, -3.0])

    factor, rank = dynamics.covariance_factor(covariance)
    samples, sample_rank = dynamics.gaussian_samples(
        mean, covariance, 128, np.random.default_rng(20261024)
    )

    assert rank == sample_rank == 1
    assert np.allclose(factor @ factor.T, covariance, rtol=0.0, atol=1e-12)
    assert np.allclose(samples[:, 1], mean[1], rtol=0.0, atol=0.0)

def test_p3a_uses_hidden_history_groups_for_full_h_and_pooled_z_scores():
    observed = np.zeros((1, 2, 2, 1, 1), dtype=np.float64)
    observed[0, 0, :, 0, 0] = [0.0, 2.0]
    observed[0, 1, :, 0, 0] = [2.0, 4.0]
    full_mean = np.array([[[[1.0]], [[3.0]]]])
    z_mean = np.array([[[2.0]]])
    full_covariance = np.zeros((1, 2, 1, 1, 1))
    z_covariance = np.zeros((1, 1, 1, 1))
    means = {
        "true_full_history": full_mean,
        "saved_learned_full_history": full_mean,
        "optimal_true_z_only": z_mean,
    }
    covariances = {
        "true_full_history": full_covariance,
        "saved_learned_full_history": full_covariance,
        "optimal_true_z_only": z_covariance,
    }

    full_group = audit._evaluation_groups(
        "true_full_history", means, covariances, observed
    )
    z_group = audit._evaluation_groups(
        "optimal_true_z_only", means, covariances, observed
    )

    assert full_group[2].shape == (2, 2, 1, 1)
    assert np.array_equal(full_group[2][:, :, 0, 0], np.array([[0.0, 2.0], [2.0, 4.0]]))
    assert z_group[2].shape == (1, 4, 1, 1)
    assert np.isclose(z_group[2][0, :, 0, 0].mean(), z_mean[0, 0, 0])
    assert full_group[3:] == (1, 2, 1, 2)
    assert z_group[3:] == (1, 1, 2, 2)

def test_z_covariance_estimator_corrects_for_shared_hidden_histories():
    values = np.array([[0.0], [2.0], [4.0], [6.0]])

    covariance = audit._validation_covariance(
        values, hidden_history_groups=2, replicates_per_history=2
    )

    assert np.allclose(covariance, np.array([[9.0]]), rtol=0.0, atol=1e-12)


def test_stationary_covariance_satisfies_discrete_lyapunov_equation():
    model = dynamics.HistoryModel(
        transition=np.array([[0.5]]),
        control=np.zeros((1, 1)),
        offset=np.zeros(1),
        innovation_covariance=np.array([[0.75]]),
        projection=np.array([[1.0]]),
    )

    covariance, residual, _ = dynamics.stationary_covariance(model)

    assert np.allclose(covariance, np.array([[1.0]]), atol=1e-12)
    assert residual <= 1e-12

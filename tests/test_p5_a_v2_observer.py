import numpy as np
import pytest

from tools import p5_a_v2_observer as observer


def _scalar_model() -> dict[str, np.ndarray]:
    return {
        "A": np.array([[0.5]]),
        "B": np.array([[0.1]]),
        "C": np.array([[1.0]]),
        "D": np.array([[0.2]]),
        "Q": np.array([[0.3]]),
        "N": np.array([[0.04]]),
        "R": np.array([[0.2]]),
    }


def test_correlated_filter_and_current_only_forecast_have_aligned_indexing():
    model = _scalar_model()
    report = observer.validate_observer(model, output_dimension=1)
    assert report["innovation_support_rank"] == 1
    assert report["covariance_jitter_added"] is False

    prehistory = np.array([[2.0]])
    controls = np.array([[1.0], [2.0], [3.0]])
    state_path, deterministic_output = observer.deterministic_output_path(
        model, prehistory, controls,
    )
    assert np.allclose(state_path[:, 0], [0.2, 0.2, 0.3, 0.45])
    assert np.allclose(deterministic_output[:, 0], [0.4, 0.6, 0.9])

    observations = np.array([[[0.9], [0.0], [0.0]]])
    means, covariances, origin_covariances, deterministic_states = observer.filter_paths(
        model,
        observations,
        controls,
        prehistory,
        origins=(1,),
    )
    assert means.shape == (1, 4, 1)
    assert covariances.shape == (4, 1, 1)
    assert np.allclose(means[0, 0, 0], 0.2)
    assert np.allclose(means[0, 1, 0], 0.4)
    assert np.allclose(deterministic_states[:, 0], state_path[:, 0])
    assert np.allclose(origin_covariances[1], [[0.304]])

    current_covariances, cross_covariances, gamma0, gamma0_inverse, rank = (
        observer.stationary_output_conditionals(model, (1,))
    )
    assert rank == 1
    current = observer.forecast_means_current(
        gamma0_inverse,
        cross_covariances,
        deterministic_output,
        observations[0, 0],
        origin=1,
        horizons=(1,),
    )
    history = observer.forecast_means_history(
        model,
        means[0, 1],
        origin=1,
        controls=controls,
        horizons=(1,),
    )
    assert np.allclose(current[1], history[1])
    assert np.allclose(current[1], [0.8])
    assert np.allclose(cross_covariances[0], [[0.24]])
    forecast_covariance = observer.forecast_covariances(
        model, origin_covariances, origins=(1,), horizons=(1,),
    )
    assert np.allclose(forecast_covariance[0, 0], current_covariances[0])
    assert np.allclose(gamma0, [[0.6]])


def test_unstable_observer_is_rejected_without_repair():
    model = _scalar_model()
    model["A"] = np.array([[1.0]])
    with pytest.raises(ValueError, match="strictly stable"):
        observer.validate_observer(model, output_dimension=1)


def test_short_n4sid_fit_returns_structured_failure():
    observations = np.zeros((1, 5, 1), dtype=np.float64)
    controls = np.zeros((5, 1), dtype=np.float64)
    model, record = observer.fit_n4sid_observer(
        observations,
        controls,
        state_order=1,
        block_rows=4,
    )
    assert model is None
    assert record["estimator"] == "N4SID_only"
    assert record["fit_succeeded"] is False
    assert "too short" in record["failure"]

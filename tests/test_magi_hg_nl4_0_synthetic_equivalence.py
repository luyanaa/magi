"""Check NL4-0 observation selection and distinct dependence targets."""
import numpy as np
import pytest

from experiments.magi_hg_round import nl4_0_synthetic_equivalence as audit
from experiments.magi_hg_round.launch_contract import pinned_json


def test_forecast_conditions_only_on_context_through_origin():
    # Interleaved context/probe at times 0 and 1. Both excluded variables are informative.
    mean = np.array([0.0, 5.0, 2.0, 7.0])
    covariance = np.diag([2.0, 7.0, 4.0, 3.0])
    covariance[-1, :-1] = covariance[:-1, -1] = [0.5, 1.1, 0.7]
    history, future = audit._indices([0], 2, 0, 1), audit._indices([1], 2, 1, 2)
    prediction = audit._condition(audit._Law(mean, covariance), history, future)
    assert (prediction.intercept + prediction.gain @ np.array([1.0]))[0] == pytest.approx(7.25)
    assert prediction.cov[0, 0] == pytest.approx(2.875)


def test_variogram_uses_covariance_of_pairwise_difference():
    covariance = np.array([[2.0, 1.0], [1.0, 5.0]])
    value = audit._variogram_moment(np.zeros(2), covariance, [(0, 1)])[0]
    assert value == pytest.approx(np.sqrt(10.0 / np.pi))


def test_cross_lag_control_is_not_a_marginal_variance_test():
    cfg = pinned_json(audit.PROTOCOL)
    result = audit._positive_control(cfg)
    spec = cfg['positive_control']
    expected = 2.0 * np.sqrt(2.0) * spec['radius'] * np.sin(spec['rotation_radians'])
    assert result['geometry']['lag1_change_frobenius'] == pytest.approx(expected)
    assert result['expected_one_frame_nll_gain_per_dim'] == pytest.approx(0.0, abs=1e-12)
    assert result['expected_variogram_advantage']['within_channel'] == pytest.approx(0.0, abs=1e-12)
    assert result['expected_variogram_advantage']['cross_channel'] > 0.0


def test_autonomous_arma_keeps_output_dependence_with_zero_kernel():
    cfg = pinned_json(audit.PROTOCOL)
    cfg.update(origins=[0, 7, 18], horizons=[1, 4])
    result = audit._case(cfg, cfg['cases'][2], 2)
    assert result['representations']['exact_arma21']['max_abs'] < 1e-12
    assert max(result['kernel_norms']) == 0.0
    assert result['controls']['full_history_trace_gain'] > cfg['min_controls']['autonomous_full_history_trace_gain']

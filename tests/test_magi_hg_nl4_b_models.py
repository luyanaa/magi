"""Synthetic NL4-B model checks; empirical traces are not opened."""
from copy import deepcopy

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl4_b_models as models


@pytest.fixture(scope='module')
def spec():
    synthetic = contract.pinned_json({
        'path': 'results/magi_hg/nl4_a_synthetic_comparison_v1_protocol.json',
        'sha256': '7df8d86cf073c967be3ca8f585f84da9c0cc2f6e7545e2b5e181a3b58480b598'})
    training = deepcopy(synthetic['training'])
    training['em']['max_iterations'] = 3
    return {'training': training, 'warmup_frames': 32}


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng(11)
    frames, dim = 420, 8
    x = np.zeros((frames, dim))
    noise = rng.standard_normal((frames, dim))
    for t in range(1, frames):
        x[t] = 0.8 * x[t - 1] + noise[t]
    return x


def _fit(spec, data):
    return models.fit_arms(data, spec)


def test_free_parameter_slots_are_the_declared_ladder():
    assert models.free_parameter_slots('core8') == 144
    assert models.free_parameter_slots('mem8x4') == 184
    assert models.free_parameter_slots('free12') == 270
    assert models.free_parameter_slots('ar4') == 300
    assert models.free_parameter_slots('sp') == 24
    with pytest.raises(KeyError):
        models.free_parameter_slots('unknown')


def test_constrained_memory_keeps_its_declared_structure(spec, data):
    fit = models._constrained_augmented(data, models._gle(data, spec['warmup_frames'], spec['training']),
                                        spec['training'])
    model = fit.model
    dim, memory = models.CORE_DIM, models.MEMORY_DIM
    process = model.L @ model.L.T
    np.testing.assert_array_equal(model.F[dim:, :memory], np.eye(memory))
    np.testing.assert_array_equal(model.F[dim:, memory:dim], 0.0)
    np.testing.assert_array_equal(model.F[dim:, dim:] - np.diag(np.diag(model.F[dim:, dim:])), 0.0)
    np.testing.assert_array_equal(model.c[dim:], 0.0)
    np.testing.assert_array_equal(process[dim:, :dim], 0.0)
    np.testing.assert_array_equal(process[dim:, dim:] - np.diag(np.diag(process[dim:, dim:])), 0.0)
    assert fit.detail['constraint'].startswith('fixed_gle_coupling')
    assert len(fit.detail['memory_decay']) == memory


def test_constrained_initial_transition_is_the_gle_realization(spec, data):
    """Regression: the seal that zeroed the coupling could not support a stationary prior."""
    frozen = deepcopy(spec)
    frozen['training']['em']['max_iterations'] = 0
    base = models._gle(data, frozen['warmup_frames'], frozen['training'])
    fit = models._constrained_augmented(data, base, frozen['training'])
    for field in ('F', 'c', 'H'):
        np.testing.assert_array_equal(getattr(fit.model, field), getattr(base.model, field))


def test_arm_order_state_dimensions_and_guards(spec, data):
    fits = _fit(spec, data)
    assert tuple(fits) == models.ARMS
    expected = {'core8': 8, 'mem8x4': 12, 'free12': 12, 'ar4': 32, 'sp': 8}
    for key, fit in fits.items():
        assert fit.detail['state_dimension'] == expected[key]
        assert fit.detail['free_parameter_slots'] == models.free_parameter_slots(key)
        assert fit.detail['radius'] <= spec['training']['radius_limit'] + 1e-12
        assert np.isfinite(fit.model.F).all()


def test_em_traces_are_monotone(spec, data):
    fits = _fit(spec, data)
    for key in ('mem8x4', 'free12'):
        trace = np.asarray(fits[key].detail['fit_loglik_trace'])
        floor = 1e-9 * max(1.0, abs(trace[0]))
        assert np.all(np.diff(trace) >= -floor), key


def test_fit_is_bitwise_deterministic(spec, data):
    first, second = _fit(spec, data), _fit(spec, data)
    for key in models.ARMS:
        for field in ('F', 'c', 'H', 'L', 'D'):
            np.testing.assert_array_equal(getattr(first[key].model, field), getattr(second[key].model, field))
        assert first[key].detail == second[key].detail


def test_common_radius_guard_rejects_an_inadmissible_ladder(spec, data):
    strict = deepcopy(spec)
    strict['training']['radius_limit'] = 0.5
    with pytest.raises(ValueError, match='exceeds common guard'):
        models.fit_arms(data, strict)

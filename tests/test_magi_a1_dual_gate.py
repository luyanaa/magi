"""Consumer-visible A1 routing, nonnormal protection and slow-anchor compatibility."""
from __future__ import annotations

import numpy as np

from decoder import IntegratedMAGIDGenerator, PopulationCovariancePrior
from decoder.autonomous_realization import StochasticSlowFastMacro
from decoder.hierarchical_twin import fit_w46_covariance_gate, guard_integrated_fast_macro
from decoder.support_selector import decide_dynamics_gate, guard_fast_var2, ridge_var2_dof


def _macro_gen(a1, a2):
    gen = IntegratedMAGIDGenerator()
    mac = gen.macro = StochasticSlowFastMacro(step_frames=2)
    d = len(a1)
    mac.raw_params_ = mac.fast_params_ = (a1, a2, np.zeros(d))
    mac.mu_o_, mac.phi_o_ = np.zeros(d), np.ones(d)
    mac.L_o_, mac.L_blend_ = np.eye(d) * 0.1, np.eye(d) * 0.05
    mac.bridge_std_ = np.zeros(d)
    return gen


def test_stable_poles_do_not_prevent_transient_growth_and_slow_walk_is_untouched():
    a1 = np.array([[0.8, 50.0], [0.0, 0.8]])
    gen = _macro_gen(a1, np.zeros_like(a1))
    guarded, flag = guard_integrated_fast_macro(gen)
    assert flag.radius_before < 0.985 and flag.gain_before > 100.0
    assert flag.accepted and flag.radius_after < 0.985 and flag.gain_after <= 4.0
    np.testing.assert_array_equal(gen.macro.raw_params_[0], a1)
    o, x = np.array([0.4, -0.3]), np.array([0.4, 0.7])

    def roll(g):
        return g.macro.rollout_macro_substepped(
            x, x, x - o, x - o, o, n_steps=12, rng=np.random.default_rng(42),
            stochastic=True, substep_bridge=False,
        )

    raw_x, _, raw_o_sub, _ = roll(gen)
    safe_x, _, safe_o_sub, _ = roll(guarded)
    np.testing.assert_array_equal(safe_o_sub, raw_o_sub)
    assert np.ptp(safe_o_sub[0, :, 0]) > 0.1  # the unit-root branch remains stochastic
    assert np.max(np.abs(raw_x)) > 40.0 and np.max(np.abs(safe_x)) < 4.0


def test_guard_measures_blended_recurrence_and_preserves_admissible_coefficients():
    a1 = np.array([[0.65, 4.0], [0.0, 0.65]])
    zero = np.zeros_like(a1)
    gen = _macro_gen(a1, zero)
    gen.macro.fast_params_ = (a1.T, zero, np.zeros(2))
    _, flag = guard_integrated_fast_macro(gen)
    assert flag.radius_before > 1.0 and flag.radius_after <= 0.985 + 1e-14
    stable = _macro_gen(np.eye(2) * 0.6, zero)
    assert guard_integrated_fast_macro(stable)[0] is stable
    near_unit = guard_fast_var2(np.eye(2) * 0.999, zero)
    assert near_unit.gain_before < 4.0 and near_unit.damping < 1.0


def test_covariance_can_transfer_after_mean_fallback_without_moving_mean():
    errors = np.tile(np.r_[np.ones(4), np.full(5, 2.0)], (12, 1))
    errors[1::2] *= -1.0
    local = np.broadcast_to(np.eye(9), (len(errors), 9, 9))
    population = PopulationCovariancePrior().fit_from_aligned_errors([
        {"animal_id": "a", "errors_canon": errors[::2]},
        {"animal_id": "b", "errors_canon": errors[1::2]},
    ])
    mean_gate = decide_dynamics_gate(n_eff=9, d_eff=2, n_cal=len(errors), stable=True,
                                     cal_mse=2.0, persist_cal_mse=1.0)
    yhat = mean_gate.select(np.ones(9), np.zeros(9))
    np.testing.assert_array_equal(yhat, np.zeros(9))
    decision = fit_w46_covariance_gate(errors, local, population=population, rotation=np.eye(3), n_fit_steps=5)
    assert decision.reason == "population_compatible" and decision.gamma > 0.0
    transformed = decision.transform(local)
    assert np.max(np.abs(transformed[:, :3, 3:6])) > 0.5
    assert np.linalg.eigvalsh(transformed).min() > 0.0
    np.testing.assert_array_equal(yhat, np.zeros(9))
    under_supported = fit_w46_covariance_gate(errors[:1], local[:1], population=population,
                                               rotation=np.eye(3), n_fit_steps=5)
    np.testing.assert_array_equal(under_supported.transform(local), local)


def test_short_prefix_does_not_equate_frozen_and_unregularized_dynamics():
    gram = np.eye(7) * 25.0
    rho_args = dict(n_eff=3, n_cal=4, stable=True, cal_mse=0.8, persist_cal_mse=1.0)
    local = decide_dynamics_gate(d_eff=ridge_var2_dof(gram, 3, 0.0), **rho_args)
    shared = decide_dynamics_gate(d_eff=ridge_var2_dof(gram, 3, float("inf")), **rho_args)
    assert local.reason == "low_fit_support"
    assert shared.enabled

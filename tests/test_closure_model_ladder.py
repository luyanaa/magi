"""Hermetic tests for the conditional-transition model ladder (Blocker A)."""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_tt = _load("toyoshima_transfer", ROOT / "diagnostics" / "toyoshima_transfer.py")
_ladder = _load(
    "closure_model_ladder", ROOT / "diagnostics" / "closure_model_ladder.py")

DT = 0.25


def _switching_system(steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Driven two-mode system: mode-dependent damping (stationary, bounded)."""
    rng = np.random.default_rng(seed)
    operators = [np.diag([-1.6, -0.3]), np.diag([-0.3, -1.6])]
    transition = np.array([[0.93, 0.07], [0.07, 0.93]])
    drive = np.sin(2.0 * np.pi * np.arange(steps, dtype=np.float64) / 40.0)
    trajectory = np.zeros((steps, 2))
    mode = 0
    for index in range(1, steps):
        mode = rng.choice(2, p=transition[mode])
        trajectory[index] = (
            trajectory[index - 1]
            + DT * (operators[mode] @ trajectory[index - 1] + drive[index])
            + rng.multivariate_normal(np.zeros(2), DT * 0.002 * np.eye(2)))
    return trajectory, drive


def _gated_regime_system(steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Regime observable through the control sign (bimodal increments | x)."""
    rng = np.random.default_rng(seed)
    control = np.sin(2.0 * np.pi * np.arange(steps, dtype=np.float64) / 60.0)
    operators = [np.diag([-1.5, -0.3]), np.diag([-0.3, -1.5])]
    trajectory = np.zeros((steps, 2))
    for index in range(1, steps):
        operator = operators[0] if control[index] > 0 else operators[1]
        trajectory[index] = (
            trajectory[index - 1]
            + DT * (operator @ trajectory[index - 1])
            + rng.multivariate_normal(np.zeros(2), DT * 0.01 * np.eye(2)))
    return trajectory, control


def _ar2_system(steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """VAR(2) whose increment depends on the previous occurrence."""
    rng = np.random.default_rng(seed)
    second = -1.2 * np.eye(2)
    control = np.sin(2.0 * np.pi * np.arange(steps, dtype=np.float64) / 50.0)
    trajectory = np.zeros((steps, 2))
    for index in range(2, steps):
        increment = second @ trajectory[index - 2]
        trajectory[index] = (
            trajectory[index - 1]
            + DT * increment
            + rng.multivariate_normal(np.zeros(2), DT * 0.02 * np.eye(2)))
    return trajectory, control


def _segment_batch(segment, stimulus, *, lag, history_count=3):
    return _tt.make_transition_batch(
        segment,
        np.asarray(stimulus)[: len(segment)],
        ((0, len(segment)),),
        dt_s=DT,
        lag_frames=lag,
        embed_width=1,
        history_count=history_count,
        control_knots=5,
    )


def _split_batches(
    trajectory: np.ndarray,
    stimulus: np.ndarray,
    *,
    lag: int,
    splits: tuple[int, int, int] = (1400, 300, 700),
):
    n1, n2, n3 = splits
    total = n1 + n2 + n3
    assert len(trajectory) >= total
    train = _segment_batch(trajectory[:n1], stimulus[:n1], lag=lag)
    calibration = _segment_batch(
        trajectory[n1:n1 + n2], stimulus[n1:n1 + n2], lag=lag)
    test = _segment_batch(
        trajectory[n1 + n2:total], stimulus[n1 + n2:total], lag=lag)
    filters = (
        _segment_batch(trajectory[:n1], stimulus[:n1], lag=1),
        _segment_batch(trajectory[n1:n1 + n2], stimulus[n1:n1 + n2], lag=1),
        _segment_batch(
            trajectory[n1 + n2:total], stimulus[n1 + n2:total], lag=1),
    )
    return train, calibration, test, filters


# --------------------------------------------------------------------------
# causal filtering
# --------------------------------------------------------------------------
def test_causal_filter_ignores_future_observations():
    trajectory, stimulus = _switching_system(1400, seed=1)
    batch = _segment_batch(trajectory, stimulus, lag=1)
    model = _ladder.CausalSwitchingAR(n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(batch)

    filtered = model.filter(batch)
    corrupted_delta = batch.delta.copy()
    corrupted_delta[-20:] += 100.0
    corrupted = replace(batch, delta=corrupted_delta)
    filtered_corrupted = model.filter(corrupted)

    cutoff = int(batch.start_occurrence_indices[-20])
    early = filtered.positions <= cutoff
    np.testing.assert_allclose(
        filtered.beta[early], filtered_corrupted.beta[early], rtol=0, atol=0)
    late = filtered.positions > cutoff
    assert late.any()
    assert not np.allclose(
        filtered.beta[late], filtered_corrupted.beta[late], atol=1e-8)


def test_filtered_modes_cover_transition_starts_and_normalize():
    trajectory, stimulus = _switching_system(1000, seed=2)
    batch = _segment_batch(trajectory, stimulus, lag=1)
    model = _ladder.CausalSwitchingAR(n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(batch)
    filtered = model.filter(batch)
    gathered = filtered.at(batch.start_occurrence_indices)
    np.testing.assert_allclose(gathered.sum(axis=1), 1.0, rtol=1e-9)
    assert ((gathered >= 0.0) & (gathered <= 1.0)).all()
    with pytest.raises(ValueError, match="do not cover"):
        filtered.at(np.array([10 ** 6]))


def test_em_refines_mode_recovery_on_switching_fixture():
    trajectory, stimulus = _switching_system(2400, seed=5)
    batch = _segment_batch(trajectory[:1400], stimulus[:1400], lag=1)
    model = _ladder.CausalSwitchingAR(n_modes=2, seed=0).fit(batch)
    trace = model.em_trace
    assert len(trace) == model.em_iterations
    # the causal-filter EM must improve the mean log evidence over iterations
    assert trace[-1]["mean_log_likelihood"] > trace[0]["mean_log_likelihood"]
    masses = model.mode_responsibilities.sum(axis=0)
    assert (masses > 100).all()


# --------------------------------------------------------------------------
# leakage contracts: pi_t and occurrence timestamps
# --------------------------------------------------------------------------
def test_tau_features_and_predictions_ignore_observations_after_start():
    """pi_t for a tau-transition must come from observations <= t only."""
    trajectory, stimulus = _switching_system(2400, seed=21)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)
    switching = _ladder.CausalSwitchingAR(
        n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(ftr)

    segment = trajectory[1700:2400].copy()
    segment_stimulus = stimulus[1700:2400]
    corrupt_from = 400
    segment[corrupt_from + 1:] += 25.0
    test_corrupted = _segment_batch(segment, segment_stimulus, lag=6)
    filter_corrupted = _segment_batch(segment, segment_stimulus, lag=1)

    modes = switching.filter(fte).at(test.start_occurrence_indices)
    modes_corrupted = switching.filter(filter_corrupted).at(
        test_corrupted.start_occurrence_indices)
    early = test.start_occurrence_indices <= corrupt_from
    assert early.sum() > 10
    # exactly equal for transitions whose start (and full history) predate the
    # corruption; the filter consumed only observations up to each position
    np.testing.assert_allclose(
        modes[early], modes_corrupted[early], rtol=0, atol=0)
    late = ~early
    assert late.any()
    assert not np.allclose(
        modes[late], modes_corrupted[late], atol=1e-8)

    model = _ladder.NestedConditionalGaussian(
        n_features=16, seed=0, include_history=True, include_modes=True)
    augmented_train = _ladder.AugmentedBatch(
        train, switching.filter(ftr).at(train.start_occurrence_indices))
    augmented_calibration = _ladder.AugmentedBatch(
        calibration, switching.filter(fca).at(
            calibration.start_occurrence_indices))
    augmented_test = _ladder.AugmentedBatch(test, modes)
    augmented_test_corrupted = _ladder.AugmentedBatch(
        replace(test_corrupted, delta=test.delta), modes_corrupted)
    model.fit(augmented_train)
    model.calibrate(augmented_calibration)

    prediction = model.predict_mean(augmented_test)
    prediction_corrupted = model.predict_mean(augmented_test_corrupted)
    np.testing.assert_allclose(
        prediction[early], prediction_corrupted[early], rtol=0, atol=0)
    assert not np.allclose(
        prediction[late], prediction_corrupted[late], atol=1e-10)

    terms = model.score_nll_terms(augmented_test)["nll_per_transition"]
    terms_corrupted = model.score_nll_terms(
        augmented_test_corrupted)["nll_per_transition"]
    np.testing.assert_allclose(
        terms[early], terms_corrupted[early], rtol=0, atol=0)


def test_occurrence_timestamps_are_delay_window_ends():
    rng = np.random.default_rng(0)
    occurrences = rng.normal(size=(496, 2))
    stimulus = np.sin(np.arange(500, dtype=np.float64) / 10.0)
    batch = _tt.make_transition_batch(
        occurrences, stimulus, ((0, 500),), dt_s=0.25, lag_frames=3,
        embed_width=5, history_count=2, control_knots=5,
        raw_frame_offset=1000)
    expected = batch.start_occurrence_indices + 5 - 1 + 1000
    np.testing.assert_array_equal(batch.start_frame_indices, expected)
    assert int(batch.start_occurrence_indices[0]) == 2 * 3
    # occurrence i conditions on raw frames [i, i + embed_width - 1]; the
    # timestamp is the window end, so z_t never contains future frames and
    # every conditioning window lies inside the raw recording
    window_ends = batch.start_occurrence_indices + 5 - 1
    assert int(window_ends[-1]) <= 500 - 1
    np.testing.assert_array_equal(
        batch.start_frame_indices, window_ends + 1000)


def test_extra_conditioner_adds_phase_quadrants_and_requires_alignment():
    trajectory, stimulus = _switching_system(2400, seed=22)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)

    def conditioner(batch):
        frame = batch.start_frame_indices.astype(np.float64)
        return np.stack(
            [np.sin(frame / 40.0), np.cos(frame / 40.0), frame / 2400.0],
            axis=1)

    config = _ladder.LadderConfig(
        rff_features=16, n_modes=2, gmm_clusters=2, bootstrap_draws=0,
        seed=3, ridge_grid=(10.0,), switching_em_iterations=6,
        switching_restarts=2)
    result = _ladder.run_model_ladder(
        train, calibration, test, ftr, fca, fte, config,
        extra_conditioner=conditioner)
    assert "QP_state_phase" in result["models"]
    assert "QPH_state_phase_history" in result["models"]
    for key in ("delta_phase", "delta_history_given_phase",
                "delta_phase_given_history"):
        assert key in result["contrasts"]
    assert result["phase_conditioner_columns"] == {"phase": 3}
    base_error = np.asarray(
        result["models"]["Q0_state"]["mean_error_per_transition"])
    phase_error = np.asarray(
        result["models"]["QP_state_phase"]["mean_error_per_transition"])
    assert base_error.shape == phase_error.shape == (test.size,)
    assert not np.allclose(base_error, phase_error, atol=1e-12)

    # named mapping form runs one quadrant pair per conditioner key
    named = _ladder.run_model_ladder(
        train, calibration, test, ftr, fca, fte, config,
        extra_conditioner={
            "phase": lambda batch: np.stack(
                [np.sin(batch.start_frame_indices / 10.0),
                 np.cos(batch.start_frame_indices / 10.0)], axis=1),
            "phase_time": conditioner,
        })
    for name in ("QP_state_phase", "QPH_state_phase_history",
                 "QP_state_phase_time", "QPH_state_phase_time_history"):
        assert name in named["models"]
    for key in ("delta_phase", "delta_history_given_phase",
                "delta_phase_time", "delta_history_given_phase_time"):
        assert key in named["contrasts"]
    assert named["phase_conditioner_columns"] == {
        "phase": 2, "phase_time": 3}

    with pytest.raises(ValueError, match="finite"):
        _ladder.run_model_ladder(
            train, calibration, test, ftr, fca, fte, config,
            extra_conditioner=lambda batch: np.zeros((batch.size - 1, 2)))


def test_salt_phase_features_read_prefixed_or_plain_manifest_columns():
    frames = np.array([0.0, 30.0, 60.0, 90.0])
    plain = {"stimulus_first_frame": "0", "stimulus_period_frames": "120"}
    prefixed = {"source_stimulus_first_frame": "0",
                "source_stimulus_period_frames": "120"}
    phase_plain, both_plain = _ladder.salt_phase_features(plain, frames, 120.0)
    phase_prefixed, both_prefixed = _ladder.salt_phase_features(
        prefixed, frames, 120.0)
    np.testing.assert_allclose(phase_plain, phase_prefixed)
    np.testing.assert_allclose(both_plain, both_prefixed)
    assert phase_plain.shape == (4, 2)
    assert both_plain.shape == (4, 3)
    # real phase features are not constant columns (the earlier field-name
    # bug produced sin=0, cos=1 constants and a spurious exact-zero control)
    assert phase_plain.std(axis=0).min() > 0.1
    assert not np.allclose(phase_plain[:, 0], phase_plain[:, 1])
    np.testing.assert_allclose(both_plain[:, 2], frames / 120.0)
    with pytest.raises(ValueError, match="period"):
        _ladder.salt_phase_features({}, frames, 120.0)


def test_per_trial_block_gains_are_reported():
    trajectory, stimulus = _switching_system(2400, seed=23)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)
    switching = _ladder.CausalSwitchingAR(
        n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(ftr)
    filtered = switching.filter(fte)
    augmented = _ladder.AugmentedBatch(
        test, filtered.at(test.start_occurrence_indices))
    base = _ladder.NestedConditionalGaussian(n_features=16, seed=0)
    history = _ladder.NestedConditionalGaussian(
        n_features=16, seed=0, include_history=True)
    base.fit(train)
    base.calibrate(calibration)
    history.fit(train)
    history.calibrate(calibration)
    gain = _ladder.summarize_nll_gain(
        base.score_nll_terms(test)["nll_per_transition"],
        history.score_nll_terms(test)["nll_per_transition"],
        test, definition="test", bootstrap_draws=0)
    blocks = gain["per_trial_block_mean_gain"]
    assert len(blocks) >= 1
    weights = np.asarray([count for _, _, count in blocks], dtype=float)
    means = np.asarray([mean for _, mean, _ in blocks], dtype=float)
    assert np.isclose(
        float(np.average(means, weights=weights)),
        gain["mean_nats_per_transition"], rtol=1e-6)


# --------------------------------------------------------------------------
# model gains on synthetic controls
# --------------------------------------------------------------------------
def test_switching_model_beats_affine_ar_on_switching_data():
    trajectory, stimulus = _switching_system(2400, seed=6)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)

    switching = _ladder.CausalSwitchingAR(n_modes=2, seed=0).fit(ftr)
    switching.calibrate(calibration, switching.filter(fca))
    switching_nll = switching.score_nll_terms(
        test, switching.filter(fte))["nll_per_transition"].mean()

    affine = _tt.LinearConditionalGaussian(ridge=1.0, shrinkage=0.1).fit(train)
    affine.calibrate(calibration)
    affine_nll = affine.score_nll_terms(test)["nll_per_transition"].mean()

    assert switching_nll < affine_nll - 1.0


def test_mixture_beats_single_gaussian_on_bimodal_increments():
    trajectory, stimulus = _gated_regime_system(2400, seed=4)
    train, calibration, test, _ = _split_batches(trajectory, stimulus, lag=4)

    mixture = _ladder.MixtureOfExpertsGaussian(
        n_clusters=2, include_history=False, seed=0).fit(train)
    mixture.calibrate(calibration)
    mixture_nll = mixture.score_nll_terms(
        test)["nll_per_transition"].mean()

    affine = _tt.LinearConditionalGaussian(ridge=1.0, shrinkage=0.1).fit(train)
    affine.calibrate(calibration)
    affine_nll = affine.score_nll_terms(test)["nll_per_transition"].mean()

    assert mixture_nll < affine_nll - 0.05


def test_mode_features_lower_heldout_nll_on_switching_system():
    trajectory, stimulus = _switching_system(2400, seed=6)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)
    switching = _ladder.CausalSwitchingAR(n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(ftr)

    def augment(batch, filter_batch):
        filtered = switching.filter(filter_batch)
        return _ladder.AugmentedBatch(
            batch, filtered.at(batch.start_occurrence_indices))

    base = _ladder.NestedConditionalGaussian(
        n_features=24, seed=0, include_history=False, include_modes=False)
    base.fit(train)
    base.calibrate(calibration)
    base_nll = base.score_nll_terms(test)["nll_per_transition"].mean()

    with_modes = _ladder.NestedConditionalGaussian(
        n_features=24, seed=0, include_history=False, include_modes=True)
    with_modes.fit(augment(train, ftr))
    with_modes.calibrate(augment(calibration, fca))
    modes_nll = with_modes.score_nll_terms(
        augment(test, fte))["nll_per_transition"].mean()

    assert modes_nll < base_nll - 0.05


def test_nested_factorial_keeps_the_state_basis_fixed():
    trajectory, stimulus = _switching_system(2400, seed=7)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)
    switching = _ladder.CausalSwitchingAR(n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(ftr)
    filtered_test = switching.filter(fte)
    augmented_test = _ladder.AugmentedBatch(
        test, filtered_test.at(test.start_occurrence_indices))

    state_only = _ladder.NestedConditionalGaussian(
        n_features=24, seed=0, include_history=False, include_modes=False)
    state_only.fit(train)
    with_extras = _ladder.NestedConditionalGaussian(
        n_features=24, seed=0, include_history=True, include_modes=True)
    with_extras.fit(_ladder.AugmentedBatch(
        train, switching.filter(ftr).at(train.start_occurrence_indices)))

    np.testing.assert_array_equal(
        state_only.state_weights, with_extras.state_weights)
    np.testing.assert_array_equal(
        state_only.state_phase, with_extras.state_phase)
    np.testing.assert_array_equal(
        state_only.state_center, with_extras.state_center)
    # scored on the same underlying transitions
    assert _ladder.batch_digest(augmented_test) == _ladder.batch_digest(test)


def test_history_features_lower_heldout_nll_for_var2_increments():
    trajectory, stimulus = _ar2_system(2400, seed=8)
    train, calibration, test, _ = _split_batches(trajectory, stimulus, lag=1)

    base = _ladder.NestedConditionalGaussian(
        n_features=24, seed=0, include_history=False, include_modes=False)
    base.fit(train)
    base.calibrate(calibration)
    base_scores = base.score_nll_terms(test)["nll_per_transition"]

    history = _ladder.NestedConditionalGaussian(
        n_features=24, seed=0, include_history=True, include_modes=False)
    history.fit(train)
    history.calibrate(calibration)
    history_scores = history.score_nll_terms(test)["nll_per_transition"]

    gain = _ladder.summarize_nll_gain(
        base_scores, history_scores, test,
        definition="test", bootstrap_draws=0)
    assert gain["mean_nats_per_transition"] > 0.02


# --------------------------------------------------------------------------
# contracts: augmented batches, calibration, ladder bookkeeping
# --------------------------------------------------------------------------
def test_augmented_batch_delegates_and_validates_shapes():
    trajectory, stimulus = _switching_system(400, seed=9)
    batch = _segment_batch(trajectory, stimulus, lag=2)
    modes = np.full((batch.size, 2), 0.5)
    augmented = _ladder.AugmentedBatch(batch, modes)
    assert augmented.size == batch.size
    np.testing.assert_array_equal(augmented.delta, batch.delta)
    np.testing.assert_array_equal(augmented.mode_probabilities, modes)
    with pytest.raises(ValueError, match="align"):
        _ladder.AugmentedBatch(batch, modes[:-1])
    with pytest.raises(ValueError, match="nonnegative"):
        _ladder.AugmentedBatch(batch, -modes)


def test_mode_aware_models_require_mode_probabilities():
    trajectory, stimulus = _switching_system(400, seed=10)
    batch = _segment_batch(trajectory, stimulus, lag=2)
    joint = _ladder.ModeAwareConditionalGaussian(
        n_features=16, include_modes=True, seed=0)
    with pytest.raises(ValueError, match="mode_probabilities"):
        joint.fit(batch)
    nested = _ladder.NestedConditionalGaussian(
        n_features=16, include_modes=True, seed=0)
    with pytest.raises(ValueError, match="mode_probabilities"):
        nested.fit(batch)


def test_calibration_never_worsens_calibration_nll():
    trajectory, stimulus = _switching_system(2400, seed=11)
    train, calibration, test, (ftr, fca, _) = _split_batches(
        trajectory, stimulus, lag=6)

    mixture = _ladder.MixtureOfExpertsGaussian(
        n_clusters=2, include_history=True, seed=0).fit(train)
    before = mixture.score_nll_terms(
        calibration)["nll_per_transition"].mean()
    diagnostics = mixture.calibrate(calibration)
    after = mixture.score_nll_terms(
        calibration)["nll_per_transition"].mean()
    assert after <= before + 1e-9
    assert diagnostics["calibration_transition_count"] == calibration.size

    switching = _ladder.CausalSwitchingAR(n_modes=2, seed=0, em_iterations=6, n_restarts=2).fit(ftr)
    filtered_calibration = switching.filter(fca)
    before = switching.score_nll_terms(
        calibration, filtered_calibration)["nll_per_transition"].mean()
    switching.calibrate(calibration, filtered_calibration)
    after = switching.score_nll_terms(
        calibration, filtered_calibration)["nll_per_transition"].mean()
    assert after <= before + 1e-9

    nested = _ladder.NestedConditionalGaussian(
        n_features=16, seed=0, include_history=False, include_modes=False)
    nested.fit(train)
    before = nested.score_nll_terms(calibration)["nll_per_transition"].mean()
    nested.calibrate(calibration)
    after = nested.score_nll_terms(calibration)["nll_per_transition"].mean()
    assert after <= before + 1e-9


def test_ladder_scores_identical_test_transitions_and_reports_gains():
    trajectory, stimulus = _switching_system(2400, seed=12)
    train, calibration, test, (ftr, fca, fte) = _split_batches(
        trajectory, stimulus, lag=6)

    result = _ladder.run_model_ladder(
        train, calibration, test, ftr, fca, fte,
        _ladder.LadderConfig(
            rff_features=16, n_modes=2, gmm_clusters=2,
            bootstrap_draws=0, seed=1, ridge_grid=(10.0,),
            switching_em_iterations=6, switching_restarts=2))
    expected_models = {
        "M0_affine_ar", "M0H_affine_history",
        "M1_state_dependent_diffusion",
        "M2_history_conditional_gmm", "M3_causal_rslds",
        "M4_switching_state_dependent_diffusion",
        "Q0_state", "QH_state_history", "QS_state_modes",
        "QHS_state_modes_history",
    }
    assert set(result["models"]) == expected_models
    for entry in result["models"].values():
        assert entry["summary"]["transition_count"] == test.size
        assert len(entry["nll_per_transition"]) == test.size
    assert result["test_transition_count"] == test.size
    assert set(result["contrasts"]) == {
        "delta_history", "delta_history_affine", "delta_modes",
        "delta_history_given_modes", "delta_modes_given_history",
        "delta_switching_vs_affine", "delta_diffusion",
        "delta_switching_diffusion",
    }
    assert set(result["joint_rff_sensitivity"]["models"]) == {
        "Q0_state", "QH_state_history", "QS_state_modes",
        "QHS_state_modes_history"}

    affine = result["models"]["M0_affine_ar"]["summary"][
        "mean_nats_per_transition"]
    switching = result["models"]["M3_causal_rslds"]["summary"][
        "mean_nats_per_transition"]
    assert switching < affine - 1.0
    modes_gain = result["contrasts"]["delta_modes"]["nll"][
        "mean_nats_per_transition"]
    assert modes_gain > 0.05
    contrast = result["contrasts"]["delta_history_given_modes"]
    assert contrast["left_model"] == "QS_state_modes"
    assert contrast["right_model"] == "QHS_state_modes_history"
    assert np.isfinite(contrast["nll"]["mean_nats_per_transition"])
    assert np.isfinite(
        contrast["mean_error"]["mean_nats_per_transition"])
    for name, entry in result["models"].items():
        if entry["mean_error_per_transition"] is not None:
            assert len(entry["mean_error_per_transition"]) == test.size
            assert entry["summary"]["mean_squared_error"][
                "mean_nats_per_transition"] > 0.0
        if name.startswith("M3") or name.startswith("M4"):
            continue  # switching models are not ridge-selected
        assert "selected_ridge" in entry["summary"]["fit_diagnostics"]


def test_ladder_rejects_mismatched_lags():
    trajectory, stimulus = _switching_system(400, seed=13)
    train = _segment_batch(trajectory, stimulus, lag=2)
    wrong = _segment_batch(trajectory, stimulus, lag=3)
    filter = _segment_batch(trajectory, stimulus, lag=1)
    with pytest.raises(ValueError, match="lag"):
        _ladder.run_model_ladder(
            train, wrong, train, filter, filter, filter,
            _ladder.LadderConfig(rff_features=16, n_modes=2))

    with pytest.raises(ValueError, match="one-step"):
        _ladder.run_model_ladder(
            train, train, train, filter, wrong, filter,
            _ladder.LadderConfig(rff_features=16, n_modes=2))


def test_batch_digest_tracks_transition_identity():
    trajectory, stimulus = _switching_system(400, seed=14)
    batch = _segment_batch(trajectory, stimulus, lag=2)
    assert _ladder.batch_digest(batch) == _ladder.batch_digest(batch)
    drifted = replace(batch, delta=batch.delta + 0.5)
    assert _ladder.batch_digest(drifted) != _ladder.batch_digest(batch)

"""Hermetic tests for raw-time Toyoshima transition audit primitives."""
from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "diagnostics" / "toyoshima_transfer.py"
spec = importlib.util.spec_from_file_location("toyoshima_transfer", MODULE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def _batch(current, delta, history, *, blocks=20, embed_width=1, lag_frames=1):
    current = np.asarray(current, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    history = np.asarray(history, dtype=np.float64)
    n = len(current)
    return module.TransitionBatch(
        current=current,
        delta=delta,
        history=history,
        control_path=np.zeros((n, 5), dtype=np.float64),
        tau_s=np.full(n, float(lag_frames)),
        start_occurrence_indices=np.arange(n),
        trial_ids=np.arange(n, dtype=np.int64) % max(blocks, 1),
        start_frame_indices=np.arange(n),
        lag_frames=lag_frames,
        embed_width=embed_width,
    )


def test_raw_split_snaps_to_trial_edge_without_shared_frames():
    calcium = np.arange(2 * 1000, dtype=np.float64).reshape(2, 1000)
    stimulus = np.arange(1000, dtype=np.float64)
    trials = ((0, 200), (200, 400), (400, 600), (600, 800), (800, 1000))
    split = module.split_raw_time(calcium, stimulus, trials, train_fraction=0.63)

    assert split.boundary_frame == 600
    assert split.realized_fraction == pytest.approx(0.60)
    assert np.array_equal(split.train_calcium, calcium[:, :600])
    assert np.array_equal(split.test_calcium, calcium[:, 600:])
    assert np.array_equal(split.train_stimulus, stimulus[:600])
    assert np.array_equal(split.test_stimulus, stimulus[600:])
    assert not np.shares_memory(split.train_calcium, split.test_calcium)
    train_raw_frames = set(range(split.train_calcium.shape[1]))
    test_raw_frames = set(range(split.boundary_frame, split.total_frames))
    assert train_raw_frames.isdisjoint(test_raw_frames)
    assert max(train_raw_frames) < min(test_raw_frames)

@pytest.mark.parametrize("trials", (None, ()))
def test_raw_split_rejects_missing_trial_intervals(trials):
    calcium = np.zeros((2, 1000))
    stimulus = np.zeros(1000)

    with pytest.raises(ValueError, match="trial intervals are required"):
        module.split_raw_time(
            calcium,
            stimulus,
            trials,
            train_fraction=0.6,
            calibration_fraction=0.2,
        )


def test_raw_split_uses_nearest_trial_edge_and_respects_minimum_lengths():
    calcium = np.zeros((1, 1000))
    stimulus = np.zeros(1000)
    trials = ((0, 500), (500, 700), (700, 1000))
    split = module.split_raw_time(
        calcium, stimulus, trials, train_fraction=0.52,
        min_train_frames=400, min_test_frames=250)
    assert split.boundary_frame == 500
    with pytest.raises(module.InsufficientSplitError, match="no stimulus boundary"):
        module.split_raw_time(
            calcium, stimulus, trials, train_fraction=0.52,
            min_train_frames=800, min_test_frames=400)


def test_train_only_basis_excludes_only_minimum_split_failures(monkeypatch):
    loader_stub = types.ModuleType("tderica_free_run")
    loader_stub._load_fixed_basis = lambda *_args, **_kwargs: (None, ())
    monkeypatch.setitem(sys.modules, "tderica_free_run", loader_stub)
    tool_path = (
        Path(__file__).resolve().parents[1] / "tools" / "audit_toyoshima_transfer.py"
    )
    tool_spec = importlib.util.spec_from_file_location(
        "_test_audit_toyoshima_transfer_basis_split", tool_path)
    tool = importlib.util.module_from_spec(tool_spec)
    sys.modules[tool_spec.name] = tool
    tool_spec.loader.exec_module(tool)

    trials = ((0, 250), (250, 500), (500, 750), (750, 1000))

    def recording(sample_id, frame_count, intervals):
        return types.SimpleNamespace(
            sample_id=sample_id,
            calcium=np.zeros((2, frame_count)),
            stimulus=np.zeros(frame_count),
            trial_intervals=intervals,
        )

    candidates = [
        recording("eligible-a", 1000, trials),
        recording("too-short", 100, ((0, 100),)),
        recording("eligible-b", 1000, trials),
    ]
    eligible, splits, excluded = tool._split_train_only_basis_recordings(
        candidates,
        train_fraction=0.6,
        calibration_fraction=0.2,
        minimum_frames=200,
    )

    assert [item.sample_id for item in eligible] == ["eligible-a", "eligible-b"]
    assert set(splits) == {"eligible-a", "eligible-b"}
    assert excluded == {
        "too-short": "no stimulus boundary satisfies the minimum split lengths"
    }

    with pytest.raises(ValueError, match="at least two non-target recordings"):
        tool._split_train_only_basis_recordings(
            [candidates[0], candidates[1]],
            train_fraction=0.6,
            calibration_fraction=0.2,
            minimum_frames=200,
        )
    with pytest.raises(ValueError, match="trial intervals are required"):
        tool._split_train_only_basis_recordings(
            [candidates[0], recording("missing-trials", 1000, ())],
            train_fraction=0.6,
            calibration_fraction=0.2,
            minimum_frames=200,
        )


def test_raw_split_reserves_trial_aligned_calibration_before_heldout_test():
    calcium = np.arange(1000, dtype=np.float64)[None, :]
    stimulus = np.arange(1000, dtype=np.float64)
    trials = ((0, 200), (200, 400), (400, 600), (600, 800), (800, 1000))
    split = module.split_raw_time(
        calcium,
        stimulus,
        trials,
        train_fraction=0.63,
        calibration_fraction=0.25,
        min_train_frames=250,
        min_calibration_frames=150,
        min_test_frames=300,
    )
    outer_only = module.split_raw_time(
        calcium,
        stimulus,
        trials,
        train_fraction=0.63,
        min_train_frames=250,
        min_test_frames=300,
    )
    assert split.boundary_frame == outer_only.boundary_frame

    assert split.calibration_boundary_frame == 400
    assert split.boundary_frame == 600
    assert np.array_equal(split.train_calcium, calcium[:, :400])
    assert np.array_equal(split.calibration_calcium, calcium[:, 400:600])
    assert np.array_equal(split.test_calcium, calcium[:, 600:])
    assert split.train_trials == ((0, 200), (200, 400))
    assert split.calibration_trials == ((0, 200),)
    assert split.test_trials == ((0, 200), (200, 400))
    assert split.realized_calibration_fraction == pytest.approx(1 / 3)


def test_frozen_train_normalization_is_reused_on_calibration_and_test():
    train = np.asarray([[1.0, 3.0, 5.0], [4.0, 4.0, 4.0]])
    calibration = np.asarray([[5.0, 7.0], [8.0, 10.0]])
    test = np.asarray([[9.0, 11.0], [14.0, 16.0]])

    train_z, calibration_z, stats = module.train_only_channel_zscore(
        train, calibration)
    test_z = module.apply_train_only_channel_zscore(test, stats)

    assert np.allclose(stats["channel_mean"], [3.0, 4.0])
    assert np.allclose(stats["channel_scale"], [np.sqrt(8 / 3), 1.0])
    assert np.allclose(train_z.mean(axis=1), [0.0, 0.0])
    assert np.allclose(calibration_z[0], (calibration[0] - 3.0) / np.sqrt(8 / 3))
    assert np.allclose(test_z[1], [10.0, 12.0])

def test_pair_shared_projection_matches_delay_window_least_squares():
    rng = np.random.default_rng(5)
    coefficients = rng.normal(size=(2, 3, 2))
    shared, projection, rank, condition, diagnostics = module.shared_basis_projection(
        coefficients, ("a", "b"), (("a", "b"), ("b", "a")))
    calcium = rng.normal(size=(2, 13))
    occurrences = module.project_delay_windows(
        calcium, ("a", "b"), shared, projection, embed_width=3, chunk_size=4)
    windows = np.lib.stride_tricks.sliding_window_view(
        calcium.T, 3, axis=0).transpose(0, 2, 1)
    expected = windows.reshape(len(windows), -1) @ projection

    assert rank == 2
    assert np.isfinite(condition)
    assert occurrences.shape == (11, 2)
    assert np.allclose(occurrences, expected)



def test_basis_comparison_can_hold_shared_channel_order_fixed():
    coefficients = np.random.default_rng(51).normal(size=(2, 3, 3))
    shared, _, rank, _, _ = module.shared_basis_projection(
        coefficients,
        ("b", "a", "c"),
        (("a", "b", "c"), ("c", "b", "a")),
        shared_channel_names=("a", "b"),
    )

    assert shared == ("a", "b")
    assert rank == 2

def test_rank_deficient_projection_is_reported_not_reduced():
    coefficients = np.asarray([[[1.0]], [[2.0]]])
    shared, projection, rank, condition, _ = module.shared_basis_projection(
        coefficients, ("a",), (("a",), ("a",)))
    assert rank == 1
    assert projection.shape == (1, 0)
    assert np.isinf(condition)


def test_native_physical_lags_are_reported_and_matched_by_seconds():
    source_frames, source_tau = module.nearest_native_lag(0.24263, 5.0)
    target_frames, target_tau = module.nearest_native_lag(0.17484, 5.0)
    assert source_frames == 21
    assert target_frames == 29
    assert source_tau == pytest.approx(21 * 0.24263)
    assert target_tau == pytest.approx(29 * 0.17484)
    assert module.physical_lags_match(source_tau, target_tau, 5.0, 0.03)
    assert not module.physical_lags_match(source_tau, target_tau, 5.0, 0.001)


def test_requested_lag_gate_checks_each_native_recording():
    source_tau = 8 * 0.24263170833333336
    target_tau = 11 * 0.17483961666666667

    assert module.physical_lags_match(source_tau, target_tau, 2.0, 0.03)
    assert module.native_lag_error_fraction(target_tau, 2.0) > 0.03
    assert not module.physical_lags_match_requested(
        source_tau, target_tau, 2.0, 0.03)

    for requested_tau, frames in ((2.0, 8), (5.0, 20), (10.0, 41)):
        actual_tau = frames * 0.2469135802469136
        assert module.physical_lags_match_requested(
            actual_tau, actual_tau, requested_tau, 0.03)


def test_diagonal_subject_lag_matching_ignores_repeated_recording_spread():
    source_taus = (4.8, 5.2)
    target_taus = (4.8, 5.2)
    assert module._max_subject_group_lag_difference(
        "worm-a", "worm-a", source_taus, target_taus
    ) == 0.0
    assert module._max_subject_group_lag_difference(
        "worm-a", "worm-b", source_taus, (5.0,)
    ) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="at least one recording"):
        module._max_subject_group_lag_difference("worm-a", "worm-b", (), (5.0,))


def test_control_path_starts_at_tde_window_right_edge():
    raw_frames, embed_width = 80, 4
    occurrences = np.arange(raw_frames - embed_width + 1, dtype=np.float64)[:, None]
    stimulus = np.arange(raw_frames, dtype=np.float64)
    batch = module.make_transition_batch(
        occurrences, stimulus, ((0, raw_frames),),
        dt_s=0.1, lag_frames=3, embed_width=embed_width,
        history_count=1, control_knots=5)

    assert batch.start_occurrence_indices[0] == 3
    assert batch.start_frame_indices[0] == 6
    assert np.allclose(batch.control_path[0], [6.0, 6.75, 7.5, 8.25, 9.0])
    assert batch.history[0, 0, 0] == 0.0
    assert batch.delta[0, 0] == 3.0
    assert batch.tau_s[0] == pytest.approx(0.3)



def test_concatenated_recordings_keep_distinct_trial_blocks_and_physical_lags():
    left_current = np.arange(8, dtype=np.float64)[:, None]
    right_current = np.arange(6, dtype=np.float64)[:, None] + 10.0
    left = _batch(
        left_current,
        left_current,
        np.zeros((8, 1, 1)),
        blocks=2,
        embed_width=5,
        lag_frames=1,
    )
    right = _batch(
        right_current,
        right_current,
        np.zeros((6, 1, 1)),
        blocks=2,
        embed_width=5,
        lag_frames=2,
    )
    combined = module.concatenate_transition_batches((left, right))

    assert np.array_equal(np.unique(combined.trial_ids), np.arange(4))
    assert np.array_equal(combined.trial_ids[8:], np.array([2, 3, 2, 3, 2, 3]))
    assert np.array_equal(combined.tau_s[:8], np.ones(8))
    assert np.array_equal(combined.tau_s[8:], np.full(6, 2.0))
    assert combined.lag_frames == 2
    assert combined.embed_width == 5

def test_transfer_and_history_contrasts_have_positive_when_worse_convention():
    current = np.zeros((6, 1))
    batch = _batch(current, current, np.zeros((6, 1, 1)), blocks=2)
    cross = np.full(6, 3.0)
    within = np.full(6, 2.0)
    transfer = module.summarize_transfer_contrast(
        cross, within, batch, bootstrap_draws=0)
    history = module.summarize_history_contrast(
        np.full(6, 3.0), np.full(6, 2.0), batch, bootstrap_draws=0)

    assert transfer["mean_nats_per_transition"] == pytest.approx(1.0)
    assert "higher held-out NLL" in transfer["interpretation"]
    assert history["mean_nats_per_transition"] == pytest.approx(1.0)
    assert "history lowers" in history["interpretation"]
    with pytest.raises(ValueError, match="identical target transitions"):
        module.summarize_transfer_contrast(cross[:-1], within, batch, bootstrap_draws=0)


def test_support_diagnostic_thins_transitions_by_shared_raw_context():
    current = np.arange(40, dtype=np.float64)[:, None]
    batch = _batch(
        current,
        np.sin(current),
        np.zeros((40, 1, 1)),
        blocks=4,
        embed_width=7,
        lag_frames=3,
    )
    result = module.support_overlap(batch, batch)

    assert result["state"]["support_subsample_stride_frames"] == 10
    assert result["state"]["source_support_sample_count"] == 4
    assert result["state"]["target_support_sample_count"] == 4


def test_random_feature_conditional_model_captures_nonlinear_state_and_noise():
    rng = np.random.default_rng(23)
    n_train, n_test = 1400, 700
    current = rng.uniform(-3.0, 3.0, size=(n_train + n_test, 1))
    sigma = 0.06 + 0.10 * (1.0 + np.sin(current[:, 0]))
    delta = (0.8 * np.sin(1.2 * current[:, 0])
             + sigma * rng.normal(size=n_train + n_test))[:, None]
    history = rng.normal(size=(n_train + n_test, 2, 1))
    all_batch = _batch(current, delta, history, blocks=35)
    train = module.TransitionBatch(
        **{**all_batch.__dict__, **{
            "current": all_batch.current[:n_train],
            "delta": all_batch.delta[:n_train],
            "history": all_batch.history[:n_train],
            "control_path": all_batch.control_path[:n_train],
            "tau_s": all_batch.tau_s[:n_train],
            "start_occurrence_indices": all_batch.start_occurrence_indices[:n_train],
            "start_frame_indices": all_batch.start_frame_indices[:n_train],
            "trial_ids": all_batch.trial_ids[:n_train],
        }},
    )
    test = module.TransitionBatch(
        **{**all_batch.__dict__, **{
            "current": all_batch.current[n_train:],
            "delta": all_batch.delta[n_train:],
            "history": all_batch.history[n_train:],
            "control_path": all_batch.control_path[n_train:],
            "tau_s": all_batch.tau_s[n_train:],
            "start_occurrence_indices": all_batch.start_occurrence_indices[n_train:],
            "start_frame_indices": all_batch.start_frame_indices[n_train:],
            "trial_ids": all_batch.trial_ids[n_train:],
        }},
    )
    model = module.StateConditionalGaussian(
        n_features=48, ridge=1.0, seed=42).fit(train)
    score = model.score_nll(test)
    null_variance = float(np.var(train.delta[:, 0]))
    null_residual = test.delta[:, 0] - float(train.delta[:, 0].mean())
    null_nll = 0.5 * (np.log(2 * np.pi * null_variance)
                      + null_residual * null_residual / null_variance)

    assert np.isfinite(score).all()
    assert float(score.mean()) < float(null_nll.mean()) - 0.15


def test_history_model_improves_heldout_score_when_current_state_omits_driver():
    rng = np.random.default_rng(44)
    n_train, n_test = 1200, 600
    n = n_train + n_test
    current = rng.normal(size=(n, 1))
    history = rng.normal(size=(n, 2, 1))
    delta = (0.7 * np.sin(history[:, 0, 0])
             + 0.05 * rng.normal(size=n))[:, None]
    all_batch = _batch(current, delta, history, blocks=30)

    def subset(start, stop):
        return module.TransitionBatch(
            current=all_batch.current[start:stop],
            delta=all_batch.delta[start:stop],
            history=all_batch.history[start:stop],
            control_path=all_batch.control_path[start:stop],
            tau_s=all_batch.tau_s[start:stop],
            start_occurrence_indices=all_batch.start_occurrence_indices[start:stop],
            start_frame_indices=all_batch.start_frame_indices[start:stop],
            trial_ids=all_batch.trial_ids[start:stop],
            lag_frames=all_batch.lag_frames,
        )

    train, test = subset(0, n_train), subset(n_train, n)
    state_model = module.StateConditionalGaussian(
        n_features=48, ridge=1.0, seed=7).fit(train)
    history_model = module.StateConditionalGaussian(
        n_features=48, ridge=1.0, seed=7, include_history=True).fit(train)

    assert history_model.score_nll(test).mean() < state_model.score_nll(test).mean() - 0.25

def test_projection_spectrum_effective_rank_and_nested_coverage_are_reported():
    coefficients = np.zeros((2, 1, 4), dtype=np.float64)
    coefficients[:, 0, 0] = (2.0, 0.0)
    coefficients[:, 0, 1] = (0.0, 1.0)
    coefficients[:, 0, 2] = (1.0, 0.0)
    coefficients[:, 0, 3] = (0.0, 2.0)
    names = ("a", "b", "c", "d")
    channel_sets = (names, tuple(reversed(names)))

    shared, projection, rank, condition, diagnostics = module.shared_basis_projection(
        coefficients,
        names,
        channel_sets,
        shared_channel_names=("a", "b"),
    )
    coverage = module.projection_coverage_sweep(
        coefficients, names, channel_sets, (2, 3, 4, 5))

    assert shared == ("a", "b")
    assert rank == 2
    assert condition == pytest.approx(2.0)
    assert np.allclose(projection, np.diag((0.5, 1.0)))
    assert diagnostics["coefficient_design_singular_values"] == pytest.approx([2.0, 1.0])
    assert diagnostics["projection_effective_rank_entropy"] == pytest.approx(
        np.exp(-((2.0 / 3.0) * np.log(2.0 / 3.0) + (1.0 / 3.0) * np.log(1.0 / 3.0))))
    assert coverage["levels"]["2"]["rank"] == 2
    assert coverage["levels"]["4"]["status"] == "scored"
    assert coverage["levels"]["5"]["status"] == "unavailable"


def test_train_only_channel_normalization_reuses_training_statistics_on_test():
    train = np.asarray([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    test = np.asarray([[11.0, 13.0], [8.0, 9.0]])

    normalized_train, normalized_test, stats = module.train_only_channel_zscore(
        train, test)

    assert np.allclose(normalized_train.mean(axis=1), 0.0)
    assert np.allclose(normalized_train.std(axis=1), (1.0, 0.0))
    assert np.allclose(stats["channel_mean"], (2.0, 5.0))
    assert np.allclose(stats["channel_scale"], (np.sqrt(2.0 / 3.0), 1.0))
    assert normalized_test[0, 0] == pytest.approx(
        (11.0 - 2.0) / np.sqrt(2.0 / 3.0))
    assert stats["near_constant_channel_count"] == 1
    assert stats["upstream_preprocessing_verified"] is False


def test_delay_window_decoder_measures_heldout_reconstruction_from_train_fit():
    train_signal = np.arange(20, dtype=np.float64)[None, :]
    test_signal = (np.arange(20, 30, dtype=np.float64))[None, :]
    train_states = train_signal[0, :-1, None]
    test_states = test_signal[0, :-1, None]

    result = module.delay_window_reconstruction_metrics(
        train_signal,
        test_signal,
        ("neuron-1",),
        ("neuron-1",),
        train_states,
        test_states,
        embed_width=2,
    )

    assert result["train_window_count"] == 19
    assert result["test_window_count"] == 9
    assert result["r2_vs_training_mean"] > 0.999
    assert result["normalized_rmse_vs_training_mean"] < 0.01


def test_state_covariance_effective_rank_detects_redundant_coordinates():
    rng = np.random.default_rng(8)
    driver = rng.normal(size=500)
    states = np.column_stack((driver, 2.0 * driver, rng.normal(scale=1e-3, size=500)))

    result = module.state_covariance_diagnostics(states)

    assert result["sample_count"] == 500
    assert result["covariance_eigenvalues_descending"][0] > 0
    assert result["effective_rank_entropy"] < 1.1
    assert result["effective_rank_participation_ratio"] < 1.1


def test_variance_floor_scale_changes_floor_and_retains_finite_scores():
    rng = np.random.default_rng(912)
    current = rng.normal(size=(600, 1))
    delta = 0.2 * current + 0.1 * rng.normal(size=(600, 1))
    batch = _batch(current, delta, np.zeros((600, 2, 1)), blocks=20)

    default = module.StateConditionalGaussian(
        n_features=8, ridge=1.0, seed=31).fit(batch)
    raised = module.StateConditionalGaussian(
        n_features=8, ridge=1.0, seed=31, variance_floor_scale=10.0).fit(batch)

    assert np.all(raised.var_floor >= default.var_floor * 9.9)
    assert raised.fit_diagnostics()["variance_floor_scale"] == 10.0
    assert np.isfinite(raised.score_nll(batch)).all()


def test_shared_shrinkage_nll_terms_match_direct_gaussian_formula():
    rng = np.random.default_rng(17)
    current = rng.normal(size=(420, 2))
    delta = np.column_stack((
        0.3 * current[:, 0] + rng.normal(scale=0.2, size=420),
        -0.2 * current[:, 1] + 0.5 * rng.normal(scale=0.3, size=420),
    ))
    batch = _batch(current, delta, rng.normal(size=(420, 2, 2)), blocks=21)
    model = module.StateConditionalGaussian(
        n_features=12,
        ridge=0.5,
        seed=19,
        shrinkage=0.25,
        covariance_mode="shared_shrinkage",
    ).fit(batch)

    terms = model.score_nll_terms(batch)
    residual = batch.delta - model.predict_mean(batch)
    whitened = np.linalg.solve(model.shared_covariance_cholesky, residual.T).T
    expected_quadratic = np.sum(whitened * whitened, axis=1)
    expected_logdet = np.linalg.slogdet(model.shared_covariance)[1]
    expected_constant = 2 * np.log(2.0 * np.pi)

    assert np.allclose(terms["mahalanobis_squared"], expected_quadratic)
    assert np.allclose(terms["logdet_covariance"], expected_logdet)
    assert np.allclose(terms["normalization_constant"], expected_constant)
    assert np.allclose(
        terms["nll_per_transition"],
        0.5 * (expected_quadratic + expected_logdet + expected_constant),
    )
    assert model.logvar_coef is None


def test_shared_covariance_uses_training_residual_shrinkage_formula():
    rng = np.random.default_rng(28)
    current = rng.normal(size=(300, 2))
    delta = rng.normal(size=(300, 2)) @ np.asarray([[1.0, 0.4], [0.2, 0.7]])
    batch = _batch(current, delta, rng.normal(size=(300, 2, 2)))
    shrinkage = 0.35
    model = module.StateConditionalGaussian(
        n_features=8,
        ridge=1.0,
        seed=11,
        shrinkage=shrinkage,
        covariance_mode="shared_shrinkage",
    ).fit(batch)
    residual = batch.delta - model.predict_mean(batch)
    empirical = residual.T @ residual / batch.size
    expected = (
        (1.0 - shrinkage) * empirical
        + shrinkage * np.diag(np.diag(empirical))
        + model.shared_covariance_jitter * np.eye(2)
    )

    assert np.allclose(model.shared_covariance, expected)
    assert model.fit_diagnostics()["effective_degrees_of_freedom"] > 0


def test_score_summary_reports_aggregate_and_per_dimension_units():
    summary = module.summarize_scores(
        np.asarray([1.0, -2.0, 4.0]),
        np.asarray([0, 0, 1]),
        draws=0,
        seed=5,
        output_dimension=2,
    )

    assert summary["aggregate_total_nats"] == pytest.approx(3.0)
    assert summary["mean_nats_per_transition"] == pytest.approx(1.0)
    assert summary["mean_nats_per_projected_dimension"] == pytest.approx(0.5)
    assert summary["output_dimension"] == 2


def test_nll_decomposition_and_covariance_floor_diagnostics_are_exposed():
    rng = np.random.default_rng(92)
    current = rng.normal(size=(500, 2))
    delta = 0.2 * current + rng.normal(scale=0.15, size=(500, 2))
    batch = _batch(current, delta, rng.normal(size=(500, 2, 2)))
    model = module.StateConditionalGaussian(
        n_features=12, ridge=1.0, seed=4).fit(batch)

    terms = model.score_nll_terms(batch)
    summary = module.summarize_nll_terms(terms, output_dimension=2)
    diagnostics = model.score_diagnostics(batch)

    assert np.allclose(
        terms["nll_per_transition"],
        terms["nll_quadratic_term"]
        + terms["nll_logdet_term"]
        + terms["nll_constant_term"],
    )
    assert summary["mean_nats_per_transition"] == pytest.approx(
        float(terms["nll_per_transition"].mean()))
    assert summary["mean_nats_per_projected_dimension"] == pytest.approx(
        float(terms["nll_per_transition"].mean()) / 2)
    assert diagnostics["covariance_spectrum_sample_count"] == 256
    assert diagnostics["covariance_eigenvalue_min"] > 0.0
    assert 0.0 <= diagnostics["variance_floor_hit_coordinate_fraction"] <= 1.0


@pytest.mark.parametrize(
    "covariance_mode", ("conditional_variance", "shared_shrinkage"))
def test_covariance_scale_is_fit_and_diagnosed_on_separate_calibration_batch(
    covariance_mode,
):
    rng = np.random.default_rng(2026)

    def make_batch(count, offset):
        current = rng.normal(size=(count, 2)) + offset
        delta = np.column_stack((
            0.25 * current[:, 0] + rng.normal(scale=0.2, size=count),
            -0.15 * current[:, 1] + rng.normal(scale=0.3, size=count),
        ))
        return _batch(
            current, delta, rng.normal(size=(count, 2, 2)), blocks=20)

    train = make_batch(320, 0.0)
    calibration = make_batch(180, 1.5)
    model = module.StateConditionalGaussian(
        n_features=12,
        ridge=1.0,
        seed=37,
        covariance_mode=covariance_mode,
    ).fit(train)
    assert model.fit_diagnostics()["calibration_transition_count"] == 0

    uncalibrated = model.score_nll_terms(calibration)
    expected_scale = max(
        uncalibrated["mahalanobis_squared"].mean() / calibration.delta.shape[1],
        1e-8,
    )
    report = model.calibrate(calibration, seed=71)
    calibrated = model.score_nll_terms(calibration)

    assert report["covariance_calibration_scale"] == pytest.approx(expected_scale)
    assert calibrated["mahalanobis_squared"].mean() / 2 == pytest.approx(1.0)
    assert report["transition_count"] == calibration.size
    assert set(report["mahalanobis_coverage_by_nominal_probability"]) == {
        "0.5", "0.8", "0.9", "0.95", "0.99"}
    assert report["whitened_coordinate_pit"]["sample_count"] == 2 * calibration.size
    assert report["random_projection_pit"]["projection_count"] == 32
    repeat = model.calibration_diagnostics(calibration, seed=71)
    assert repeat["covariance_calibration_scale"] == pytest.approx(expected_scale)
    assert repeat["mahalanobis_squared_per_dimension"] == pytest.approx(1.0)
    assert np.allclose(
        calibrated["nll_per_transition"],
        calibrated["nll_quadratic_term"]
        + calibrated["nll_logdet_term"]
        + calibrated["nll_constant_term"],
    )


def test_transition_batches_stay_in_raw_segment_and_tag_trial_blocks():
    embed_width, lag_frames, history_count = 3, 4, 1
    raw_frames = 40
    occurrences = np.arange(raw_frames - embed_width + 1, dtype=np.float64)[:, None]
    batch = module.make_transition_batch(
        occurrences,
        np.linspace(0.0, 1.0, raw_frames),
        ((0, 20), (20, 40)),
        dt_s=0.1,
        lag_frames=lag_frames,
        embed_width=embed_width,
        history_count=history_count,
        control_knots=3,
    )

    starts = batch.start_occurrence_indices
    assert np.array_equal(
        starts, np.arange(history_count * lag_frames, len(occurrences) - lag_frames))
    assert starts.min() >= history_count * lag_frames
    assert np.all(starts + lag_frames < len(occurrences))
    assert np.array_equal(np.unique(batch.trial_ids), [0, 1])
    current_end = starts + embed_width - 1
    future_end = starts + lag_frames + embed_width - 1
    assert np.any((current_end < 20) & (future_end >= 20))
    full_segment = module.transition_frame_envelope(batch, 0, raw_frames)
    assert full_segment["no_future_calcium_leakage"]
    assert full_segment["first_current_right_edge_frame"] == (
        starts.min() + embed_width - 1)

    clipped_segment = module.transition_frame_envelope(batch, 0, 20)
    assert not clipped_segment["target_windows_within_segment"]
    assert not clipped_segment["no_future_calcium_leakage"]

    shifted_batch = replace(
        batch, start_frame_indices=batch.start_frame_indices + raw_frames)
    outside_segment = module.transition_frame_envelope(
        shifted_batch, 0, raw_frames)
    assert not outside_segment["current_windows_within_segment"]
    assert not outside_segment["no_future_calcium_leakage"]


def test_pooled_recordings_remain_separate_crossfit_time_series():
    batches = []
    for recording_id, seed in enumerate((717, 818)):
        rng = np.random.default_rng(seed)
        current = rng.normal(size=(120, 2))
        history = rng.normal(size=(120, 2, 2))
        delta = 0.2 * current + rng.normal(scale=0.4, size=(120, 2))
        batch = _batch(current, delta, history, blocks=12)
        batches.append(replace(
            batch, recording_ids=np.full(batch.size, recording_id)))

    pooled = module.concatenate_transition_batches(batches)
    assert np.array_equal(np.unique(pooled.recording_ids), [0, 1])
    assert len(np.intersect1d(
        np.unique(pooled.trial_ids[:120]), np.unique(pooled.trial_ids[120:]))) == 0

    result = module.cross_fitted_mean_probe(
        pooled, n_features=8, ridge=1.0, seed=23, max_folds=3,
        bootstrap_draws=20)
    assert result["status"] == "scored"
    assert result["recording_count"] == 2
    assert result["fold_count"] == 6
    assert sorted(result["recording_id_by_fold"]) == [0, 0, 0, 1, 1, 1]
    assert result["context_embargo_frames"] == 3
    assert result["embargoed_transition_count"] > 0


@pytest.mark.parametrize(
    "covariance_mode", ("conditional_variance", "shared_shrinkage"))
def test_energy_score_matches_independent_gaussian_draw_formula(covariance_mode):
    rng = np.random.default_rng(410)

    def make_batch(count):
        current = rng.normal(size=(count, 2))
        delta = current @ np.asarray([[0.3, 0.1], [-0.1, 0.4]])
        delta += rng.normal(size=(count, 2)) * np.asarray([0.2, 0.35])
        return _batch(current, delta, rng.normal(size=(count, 2, 2)))

    train, calibration, test = make_batch(240), make_batch(100), make_batch(40)
    model = module.StateConditionalGaussian(
        n_features=12,
        ridge=0.8,
        seed=13,
        covariance_mode=covariance_mode,
    ).fit(train)
    model.calibrate(calibration, seed=17)
    draws, seed = 8, 29
    actual = model.score_energy(
        test, draws=draws, seed=seed, chunk_size=test.size)

    prediction = model.predict_mean(test)
    random_draws = np.random.default_rng(seed).normal(
        size=(2, test.size, draws, test.delta.shape[1]))
    if covariance_mode == "shared_shrinkage":
        factor = (
            model.shared_covariance_cholesky
            * np.sqrt(model.covariance_calibration_scale)
        )
        perturbations = np.einsum("ij,nmj->nmi", factor, random_draws[0])
        independent = np.einsum("ij,nmj->nmi", factor, random_draws[1])
    else:
        features = model._rff(model._raw_features(test), fit=False)
        log_var = model.logvar_center + features @ model.logvar_coef
        scales = np.sqrt(
            np.maximum(np.exp(np.clip(log_var, -30.0, 20.0)), model.var_floor)
            * model.covariance_calibration_scale
        )
        factor = scales[:, :, None] * model.correlation_cholesky[None, :, :]
        perturbations = np.einsum(
            "nij,nmj->nmi", factor, random_draws[0])
        independent = np.einsum("nij,nmj->nmi", factor, random_draws[1])
    expected = np.linalg.norm(
        prediction[:, None, :] + perturbations - test.delta[:, None, :],
        axis=2,
    ).mean(axis=1)
    expected -= 0.5 * np.linalg.norm(
        perturbations - independent, axis=2).mean(axis=1)

    assert np.allclose(actual, expected)


def test_ou_markov_closure_does_not_need_past_history_in_mean_probe():
    rng = np.random.default_rng(581)
    trial_count, frame_count, alpha = 24, 140, 0.82
    current_rows, delta_rows, history_rows, trial_ids = [], [], [], []
    for trial in range(trial_count):
        state = np.empty(frame_count)
        state[0] = rng.normal()
        for frame in range(frame_count - 1):
            state[frame + 1] = alpha * state[frame] + rng.normal(scale=0.35)
        for frame in range(2, frame_count - 1):
            current_rows.append([state[frame]])
            delta_rows.append([state[frame + 1] - state[frame]])
            history_rows.append([[state[frame - 1]], [state[frame - 2]]])
            trial_ids.append(trial)
    count = len(current_rows)
    batch = module.TransitionBatch(
        current=np.asarray(current_rows),
        delta=np.asarray(delta_rows),
        history=np.asarray(history_rows),
        control_path=np.zeros((count, 5)),
        tau_s=np.ones(count),
        start_occurrence_indices=np.arange(count),
        start_frame_indices=np.arange(count),
        trial_ids=np.asarray(trial_ids),
        lag_frames=1,
        embed_width=1,
    )

    result = module.cross_fitted_mean_probe(
        batch, n_features=24, ridge=1.0, seed=23, max_folds=4,
        bootstrap_draws=100,
    )

    assert result["status"] == "scored"
    assert result["split_strategy"] == (
        "contiguous_recording_time_blocks_with_context_embargo")
    assert abs(result["state_minus_history_mean_squared_error"]) < 0.08


def test_hidden_stochastic_volatility_remains_visible_after_scalar_calibration():
    rng = np.random.default_rng(903)

    def make_batch(count):
        current = rng.normal(size=(count, 1))
        high_volatility = rng.random(count) < 0.05
        scale = np.where(high_volatility, 4.0, 0.5)
        delta = (rng.normal(size=count) * scale)[:, None]
        return _batch(current, delta, rng.normal(size=(count, 2, 1)), blocks=50)

    train, calibration, test = (
        make_batch(4000), make_batch(3000), make_batch(5000))
    model = module.StateConditionalGaussian(
        n_features=16,
        ridge=1.0,
        seed=19,
        covariance_mode="shared_shrinkage",
    ).fit(train)
    model.calibrate(calibration, seed=29)
    diagnostics = model.calibration_diagnostics(test, seed=31)

    assert diagnostics["mahalanobis_squared_per_dimension"] == pytest.approx(
        1.0, abs=0.15)
    assert diagnostics["mahalanobis_coverage_by_nominal_probability"]["0.99"] < 0.99


def test_cross_fitted_mean_probe_detects_a_hidden_slow_variable():
    rng = np.random.default_rng(581)
    trial_count, frame_count, persistence = 16, 160, 0.99
    current_rows, delta_rows, history_rows, trial_ids = [], [], [], []
    for trial in range(trial_count):
        latent = np.empty(frame_count)
        observed = np.empty(frame_count)
        latent[0] = rng.normal()
        observed[0] = latent[0] + rng.normal(scale=0.9)
        for frame in range(1, frame_count):
            latent[frame] = (
                persistence * latent[frame - 1] + rng.normal(scale=0.14))
            observed[frame] = latent[frame] + rng.normal(scale=0.9)
        for frame in range(2, frame_count - 1):
            current_rows.append([observed[frame]])
            delta_rows.append([
                latent[frame] + rng.normal(scale=0.18)])
            history_rows.append([
                [observed[frame - 1]], [observed[frame - 2]]])
            trial_ids.append(trial)
    count = len(current_rows)
    batch = module.TransitionBatch(
        current=np.asarray(current_rows),
        delta=np.asarray(delta_rows),
        history=np.asarray(history_rows),
        control_path=np.zeros((count, 5)),
        tau_s=np.ones(count),
        start_occurrence_indices=np.arange(count),
        start_frame_indices=np.arange(count),
        trial_ids=np.asarray(trial_ids),
        lag_frames=1,
        embed_width=1,
    )

    result = module.cross_fitted_mean_probe(
        batch, n_features=32, ridge=0.4, seed=23, max_folds=4,
        bootstrap_draws=100,
    )

    assert result["status"] == "scored"
    assert result["split_strategy"] == (
        "contiguous_recording_time_blocks_with_context_embargo")
    assert result["state_minus_history_mean_squared_error"] > 0.05
    assert result["state_minus_history_mean_huber_loss"] > 0.02


def test_recording_block_bootstrap_resamples_recordings_with_reused_trial_ids():
    values = np.asarray([1.0, 1.0, 9.0, 9.0])
    trial_ids = np.zeros(4, dtype=np.int64)
    recording_ids = np.asarray([0, 0, 1, 1])

    interval = module.recording_block_bootstrap_ci(
        values, trial_ids, recording_ids, draws=1000, seed=12)
    repeated = module.recording_block_bootstrap_ci(
        values, trial_ids, recording_ids, draws=1000, seed=12)

    assert interval == repeated
    assert interval == pytest.approx((1.0, 9.0))
    assert module.block_bootstrap_ci(
        values, trial_ids, draws=1000, seed=12) is None
    weighted_interval = module.recording_block_bootstrap_ci(
        np.asarray([1.0] + [9.0] * 9),
        np.zeros(10, dtype=np.int64),
        np.asarray([0] + [1] * 9),
        draws=5000,
        seed=12,
    )
    assert weighted_interval == pytest.approx((5.0, 9.0))


def test_score_summaries_scope_reused_trial_ids_by_recording():
    values = np.asarray([1.0, 1.0, 9.0, 9.0])
    trial_ids = np.zeros(4, dtype=np.int64)
    recording_ids = np.asarray([0, 0, 1, 1])

    nll_summary = module.summarize_scores(
        values,
        trial_ids,
        draws=1000,
        seed=12,
        recording_ids=recording_ids,
    )
    energy_summary = module.summarize_energy_scores(
        values,
        trial_ids,
        draws=1000,
        seed=12,
        output_dimension=1,
        recording_ids=recording_ids,
    )

    assert nll_summary["trial_block_count"] == 2
    assert nll_summary["trial_block_bootstrap_95pct_ci_nats_per_transition"] == [
        1.0, 9.0]
    assert energy_summary["trial_block_count"] == 2
    assert energy_summary[
        "trial_block_bootstrap_95pct_ci_energy_score_per_transition"
    ] == [1.0, 9.0]


def test_single_recording_bootstrap_reuses_existing_block_interval():
    values = np.asarray([1.0, 3.0, 2.0, 4.0])
    trial_ids = np.asarray([0, 0, 1, 1])
    recording_ids = np.full(4, 7, dtype=np.int64)

    assert module.recording_block_bootstrap_ci(
        values, trial_ids, recording_ids, draws=200, seed=19
    ) == module.block_bootstrap_ci(values, trial_ids, draws=200, seed=19)


def test_training_subset_keeps_whole_trial_blocks_and_is_deterministic():
    batch = _batch(
        np.arange(40, dtype=np.float64)[:, None],
        np.arange(40, dtype=np.float64)[:, None],
        np.zeros((40, 2, 1)),
        blocks=4,
    )
    subset, metadata = module.subset_training_batch_by_trial_blocks(
        batch, 0.5, seed=31)
    repeated, repeated_metadata = module.subset_training_batch_by_trial_blocks(
        batch, 0.5, seed=31)

    assert metadata == repeated_metadata
    assert np.array_equal(subset.start_frame_indices, repeated.start_frame_indices)
    assert subset.size == 20
    assert len(np.unique(subset.trial_ids)) == 2
    assert subset is not batch
    full, _ = module.subset_training_batch_by_trial_blocks(
        batch, 1.0, seed=31)
    assert full is batch
    unlabeled = replace(batch, trial_ids=np.where(
        batch.trial_ids == 0, -1, batch.trial_ids))
    with pytest.raises(ValueError, match="require recording and trial IDs"):
        module.subset_training_batch_by_trial_blocks(
            unlabeled, 0.5, seed=31)


def test_closure_stability_gate_is_per_target_and_requires_all_axes_and_cis():
    axes = {
        "feature_counts": (8, 16),
        "ridge_values": (0.1, 1.0),
        "random_seeds": (3, 7),
        "variance_floor_scales": (0.1, 1.0),
        "training_subset_hashes": ("subset-a", "subset-b"),
    }

    def observations(mean, ci):
        return [
            {"mean": mean, "ci": ci},
            {"mean": mean * 1.2, "ci": ci},
        ]

    scores = {
        "target-a": {
            "nll": observations(1.0, (0.2, 1.8)),
            "energy": observations(0.5, (0.1, 0.9)),
        },
        "target-b": {
            "nll": observations(-1.0, (-1.8, -0.2)),
            "energy": observations(-0.5, (-0.9, -0.1)),
        },
    }
    report = module.assess_closure_stability(
        scores, axes, expected_configuration_count=2)

    assert report["status"] == "pass"
    assert report["cross_target_sign_agreement_required"] is False
    assert report["per_target"]["target-a"]["status"] == "stable"
    assert report["per_target"]["target-b"]["status"] == "stable"

    unstable_scores = {
        **scores,
        "target-a": {
            **scores["target-a"],
            "nll": [
                {"mean": 1.0, "ci": (0.2, 1.8)},
                {"mean": -1.0, "ci": (-1.8, -0.2)},
            ],
        },
    }
    assert module.assess_closure_stability(
        unstable_scores, axes, expected_configuration_count=2
    )["status"] == "unstable"
    incomplete_axes = {**axes, "ridge_values": (1.0,)}
    assert module.assess_closure_stability(
        scores, incomplete_axes, expected_configuration_count=2
    )["status"] == "incomplete_grid"
    inconclusive_scores = {
        **scores,
        "target-a": {
            **scores["target-a"],
            "nll": [
                {"mean": 1.0, "ci": (-0.1, 1.8)},
                {"mean": 1.2, "ci": (0.2, 1.8)},
            ],
        },
    }
    assert module.assess_closure_stability(
        inconclusive_scores, axes, expected_configuration_count=2
    )["status"] == "inconclusive"
    incomplete_scores = {
        **scores,
        "target-a": {
            **scores["target-a"],
            "energy": observations(0.5, (0.1, 0.9))[:1],
        },
    }
    assert module.assess_closure_stability(
        incomplete_scores, axes, expected_configuration_count=2
    )["status"] == "incomplete_runs"


def test_linear_conditional_gaussian_scores_affine_transitions():
    def batch(seed, count, frame_offset):
        rng = np.random.default_rng(seed)
        current = rng.normal(size=(count, 2))
        controls = rng.normal(size=(count, 5))
        history = rng.normal(size=(count, 1, 2))
        delta = (
            current @ np.asarray([[0.6, -0.2], [0.1, 0.4]])
            + controls @ np.asarray([
                [0.1, -0.1],
                [-0.05, 0.08],
                [0.07, 0.03],
                [0.02, -0.04],
                [-0.03, 0.06],
            ])
            + rng.normal(scale=0.2, size=(count, 2))
        )
        return module.TransitionBatch(
            current=current,
            delta=delta,
            history=history,
            control_path=controls,
            tau_s=np.ones(count),
            start_occurrence_indices=np.arange(count),
            start_frame_indices=np.arange(count) + frame_offset,
            trial_ids=np.arange(count) // 20,
            recording_ids=np.zeros(count, dtype=np.int64),
            lag_frames=1,
            embed_width=1,
        )

    train = batch(31, 400, 0)
    calibration = batch(32, 200, 1000)
    test = batch(33, 200, 2000)
    model = module.LinearConditionalGaussian(
        ridge=1.0, shrinkage=0.1).fit(train)
    calibration_result = model.calibrate(calibration, seed=12)
    terms = model.score_nll_terms(test, covariance_spectrum_sample_count=32)
    test_calibration = model.calibration_diagnostics(test, seed=12)
    baseline_residual = test.delta - train.delta.mean(axis=0)

    assert np.mean(terms["residual"] ** 2) < np.mean(baseline_residual ** 2) * 0.25
    assert np.all(model.shared_covariance_eigenvalues > 0)
    assert calibration_result["transition_count"] == calibration.size
    assert np.isfinite(test_calibration["mahalanobis_squared_per_dimension"])
    assert terms["conditional_covariance_eigenvalues"].shape == (32, 2)
    assert np.isfinite(model.score_energy(test, draws=8, seed=18)).all()


def test_full_factorial_effects_recover_main_and_interaction_contrasts():
    configurations = [
        {"features": 8, "ridge": 0.5},
        {"features": 8, "ridge": 1.0},
        {"features": 16, "ridge": 0.5},
        {"features": 16, "ridge": 1.0},
    ]
    coded_features = np.asarray([-1.0, -1.0, 1.0, 1.0])
    coded_ridge = np.asarray([-1.0, 1.0, -1.0, 1.0])
    outcomes = (
        5.0
        + 2.0 * coded_features
        - 0.5 * coded_ridge
        + 3.0 * coded_features * coded_ridge
    )

    result = module.summarize_full_factorial_effects(
        configurations, outcomes, ("features", "ridge"))
    effects = {tuple(term["factors"]): term for term in result["effects"]}

    assert result["status"] == "complete_saturated_design"
    assert result["residual_degrees_of_freedom"] == 0
    assert result["configuration_rows_are_independent_biological_replicates"] is False
    assert effects[("features",)]["orthogonal_contrast"] == pytest.approx(4.0)
    assert effects[("ridge",)]["orthogonal_contrast"] == pytest.approx(-1.0)
    assert effects[("features", "ridge")]["orthogonal_contrast"] == pytest.approx(6.0)
    assert module.summarize_full_factorial_effects(
        configurations[:-1], outcomes[:-1], ("features", "ridge")
    )["status"] == "incomplete_two_level_full_factorial"

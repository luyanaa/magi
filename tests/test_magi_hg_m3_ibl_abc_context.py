"""Consumer-visible guards for the M3 A/B/C v2 behavior context."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.magi_hg_round import m3_ibl_abc_context as context
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def _empty_trials(**overrides) -> dict:
    trials = {key: np.array([], dtype=float) for key in context.TASK_KEYS}
    trials.update(overrides)
    return trials


def _behavior(wheel_t, wheel_x, trials: dict) -> dict:
    return {"wheel_t": np.asarray(wheel_t, dtype=float),
            "wheel_x": np.asarray(wheel_x, dtype=float),
            "trials": trials}


def test_wheel_and_event_boundaries_are_half_open_at_the_origin():
    wheel_t = np.array([-1.0, 0.0, 0.999999, 1.0, 2.0, 2.5, 2.999999, 3.0, 4.0])
    wheel_x = np.arange(len(wheel_t), dtype=float)
    trials = {"intervals_0": np.array([0.5, 2.0, 3.0]),
              "stimOn_times": np.array([0.75, 2.2, 3.0]),
              "feedback_times": np.array([2.5, 3.0])}
    behavior = _behavior(wheel_t, wheel_x, trials)
    ctx = context.make_context(behavior, np.array([1.0, 3.0]), 0)
    # Origin-1 samples at 0.0 and 2.0 are used; samples at 1.0 and 3.0 are withheld.
    np.testing.assert_array_equal(ctx.wheel, np.array([[1.0, 1.0], [2.0, 2.0]]))
    np.testing.assert_allclose(ctx.task, [[0.5, 0.25, 180.0], [1.0, 0.8, 0.5]], rtol=0, atol=1e-12)
    assert ctx.phase.tolist() == ["stim_on", "feedback"]
    assert ctx.moving.tolist() == [True, True]
    assert ctx.wheel_samples.tolist() == [2, 3]
    assert ctx.values.shape == (2, 5)

    at_origin = wheel_x.copy()
    at_origin[[3, 7]] += 100.0
    np.testing.assert_array_equal(
        ctx.wheel,
        context.make_context(_behavior(wheel_t, at_origin, trials),
                             np.array([1.0, 3.0]), 0).wheel)
    at_start = wheel_x.copy()
    at_start[1] += 100.0
    assert not np.array_equal(
        ctx.wheel,
        context.make_context(_behavior(wheel_t, at_start, trials),
                             np.array([1.0, 3.0]), 0).wheel)

    exact = {key: value.copy() for key, value in trials.items()}
    exact["feedback_times"] = np.array([1.0, 2.5, 3.0])
    exact_ctx = context.make_context(_behavior(wheel_t, wheel_x, exact),
                                     np.array([1.0, 3.0]), 0)
    np.testing.assert_array_equal(ctx.task, exact_ctx.task)
    assert ctx.phase.tolist() == exact_ctx.phase.tolist()


def test_event_boundaries_moving_threshold_and_recency_cap():
    trials = {"intervals_0": np.array([1.0]),
              "stimOn_times": np.array([2.0]),
              "feedback_times": np.array([3.0])}
    wheel_t = np.arange(-2.0, 5.0, 0.25)
    wheel_x = np.zeros(len(wheel_t), dtype=float)
    behavior = _behavior(wheel_t, wheel_x, trials)
    ctx = context.make_context(behavior, np.array([0.5, 1.5, 2.5, 3.5, 4.5]), 0)
    assert ctx.phase.tolist() == ["no_event", "start", "stim_on", "feedback", "feedback"]
    assert ctx.task[0].tolist() == [180.0, 180.0, 180.0]
    assert ctx.task[1].tolist() == [0.5, 180.0, 180.0]
    assert ctx.task[2].tolist() == [1.5, 0.5, 180.0]
    assert ctx.moving.tolist() == [False] * 5

    exact = context.make_context(behavior, np.array([2.0]), 0)
    assert exact.task[0].tolist() == [1.0, 180.0, 180.0]
    assert exact.phase[0] == "start"

    caps = _behavior([499.5, 499.9], [0.0, 0.01],
                     {"intervals_0": np.array([0.0]),
                      "stimOn_times": np.array([0.0]),
                      "feedback_times": np.array([0.0])})
    capped = context.make_context(caps, np.array([500.0]), 0)
    assert capped.task[0].tolist() == [180.0, 180.0, 180.0]
    assert capped.phase[0] == "feedback"

    for delta, moving in ((0.02, True),
                          (np.nextafter(0.02, 0.0), False),
                          (-0.02, True)):
        row = context.make_context(
            _behavior([0.0, 0.5], [0.0, delta], _empty_trials()),
            np.array([1.0]), 0)
        assert row.wheel[0, 0] == pytest.approx(delta)
        assert row.wheel[0, 1] == pytest.approx(abs(delta))
        assert bool(row.moving[0]) is moving
        assert row.phase[0] == "no_event"


def test_empty_and_single_sample_wheel_intervals_are_recorded_zero():
    wheel_t = np.array([-2.0, -1.5, -0.5, 0.5, 1.5, 2.5, 3.1, 3.4, 5.0])
    wheel_x = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    behavior = _behavior(wheel_t, wheel_x, _empty_trials())
    origins = np.array([0.0, 1.0, 2.0, 4.0, 5.0, 6.0])
    ctx = context.make_context(behavior, origins, 0)
    # [-1, 0) has one sample; the older -1.5 sample is not backfilled.  [0, 1),
    # [1, 2) and [5, 6) each have one sample; [4, 5) is empty because the sample
    # exactly at 5.0 is withheld.  Only [3, 4) has two recorded samples.
    np.testing.assert_array_equal(ctx.wheel_samples, np.array([1, 1, 1, 2, 0, 1]))
    np.testing.assert_array_equal(ctx.wheel, np.array([[0.0, 0.0], [0.0, 0.0],
                                                       [0.0, 0.0], [10.0, 10.0],
                                                       [0.0, 0.0], [0.0, 0.0]]))
    assert ctx.moving.tolist() == [False, False, False, True, False, False]
    assert ctx.phase.tolist() == ["no_event"] * 6

    past = wheel_x.copy()
    past[1] += 1000.0  # Before origin-1 for origin 0; must not enter the window.
    future = wheel_x.copy()
    future[8] += 1000.0  # Exactly at origin 5 and future to origin 4.
    for changed in (past, future):
        other = context.make_context(_behavior(wheel_t, changed, _empty_trials()),
                                     origins, 0)
        np.testing.assert_array_equal(ctx.wheel, other.wheel)
        np.testing.assert_array_equal(ctx.wheel_samples, other.wheel_samples)


def test_support_start_scopes_origins_without_embargo_rows():
    wheel_t = np.arange(-2.0, 400.0, 0.5)
    wheel_x = 0.1 * wheel_t
    trials = {"intervals_0": np.array([0.0, 300.0]),
              "stimOn_times": np.array([0.2, 300.2]),
              "feedback_times": np.array([0.8, 300.8])}
    behavior = _behavior(wheel_t, wheel_x, trials)
    origins = np.array([100.0, 150.0, 320.0, 399.0])
    ctx = context.make_context(behavior, origins, 100)
    assert len(ctx) == len(origins)
    # Pre-support prehistory is used, and no row is masked inside the long gap.
    assert ctx.task[0, 0] == pytest.approx(100.0)
    assert ctx.task[1, 0] == pytest.approx(150.0)
    assert ctx.task[2, 0] == pytest.approx(20.0)
    assert ctx.wheel[2].tolist() == pytest.approx([0.05, 0.05])
    assert np.isfinite(ctx.values).all()
    with pytest.raises(IntakeError, match="support"):
        context.make_context(behavior, np.array([99.999]), 100)
    with pytest.raises(IntakeError, match="non-decreasing"):
        context.make_context(behavior, np.array([150.0, 120.0]), 100)
    with pytest.raises(IntakeError, match="nonempty"):
        context.make_context(behavior, np.array([]), 100)


def test_incomplete_trials_and_ignored_outcome_fields_are_irrelevant():
    wheel_t = np.arange(-2.0, 12.0, 0.25)
    wheel_x = np.sin(wheel_t)
    trials = {"intervals_0": np.array([1.0, 5.0]),
              "stimOn_times": np.array([1.2, 5.2]),
              "feedback_times": np.array([1.8, np.nan]),
              "intervals_1": np.array([2.0, np.nan]),
              "choice": np.array([1.0, -1.0]),
              "reward": np.array([1.0, 0.0])}
    behavior = _behavior(wheel_t, wheel_x, trials)
    copies = {key: np.array(value, dtype=float, copy=True)
              for key, value in trials.items()}
    ctx = context.make_context(behavior, np.array([3.0, 5.5]), 0)
    np.testing.assert_allclose(ctx.task, np.array([[2.0, 1.8, 1.2],
                                                   [0.5, 0.3, 3.7]]))
    assert ctx.phase.tolist() == ["feedback", "stim_on"]

    changed = {key: np.array(value, copy=True) for key, value in trials.items()}
    changed["intervals_1"] = np.array([9.0, 9.5])
    changed["choice"] = np.array([0.0, 0.0])
    changed["reward"] = np.array([0.0, 0.0])
    changed["outcome"] = np.array([7.0, 7.0])
    np.testing.assert_array_equal(
        ctx.task,
        context.make_context(_behavior(wheel_t, wheel_x, changed),
                             np.array([3.0, 5.5]), 0).task)

    future = {key: np.array(value, copy=True) for key, value in trials.items()}
    future["feedback_times"] = np.array([1.8, 6.0])
    np.testing.assert_array_equal(
        ctx.task,
        context.make_context(_behavior(wheel_t, wheel_x, future),
                             np.array([3.0, 5.5]), 0).task)

    start_only = {key: np.array(value, copy=True) for key, value in trials.items()}
    start_only["intervals_0"] = np.array([1.0, 4.0, 5.0])
    lone = context.make_context(_behavior(wheel_t, wheel_x, start_only),
                                np.array([4.5]), 0)
    assert lone.phase[0] == "start"
    assert lone.task[0, 0] == pytest.approx(0.5)
    for key, value in copies.items():
        np.testing.assert_array_equal(trials[key], value)


def _prediction_fixture(seed: int = 11):
    rng = np.random.default_rng(seed)
    wheel_t = np.arange(-4.0, 120.0, 0.25)
    wheel_x = np.cumsum(rng.normal(0.0, 0.05, len(wheel_t)))
    starts = np.arange(-3.0, 80.0, 2.0)
    trials = {"intervals_0": starts,
              "stimOn_times": starts + 0.4,
              "feedback_times": starts + 1.1}
    behavior = _behavior(wheel_t, wheel_x, trials)
    train = context.make_context(behavior, np.arange(1.0, 41.0), 0)
    eval_ctx = context.make_context(behavior, np.arange(41.0, 56.0), 0)
    return train, eval_ctx, behavior


def test_context_predictions_are_centered_and_keep_the_frozen_names():
    train, eval_ctx, _ = _prediction_fixture()
    rng = np.random.default_rng(23)
    residual = rng.normal(size=(40, 4, 2)) + 2.5
    predictions = context.context_predictions(train, eval_ctx, residual)
    assert set(predictions) == {"C1", "C2", "C2_time_shift", "C2_within_phase_wheel"}
    for value in predictions.values():
        assert value.shape == (15, 4, 2)
        assert np.isfinite(value).all()

    rolled = context.Context(wheel=np.roll(train.wheel, 37, axis=0),
                             task=np.roll(train.task, 37, axis=0),
                             phase=train.phase, moving=train.moving)
    shifted = context.context_predictions(rolled, eval_ctx, residual)["C2"]
    np.testing.assert_array_equal(predictions["C2_time_shift"], shifted)
    assert not np.allclose(predictions["C2"], predictions["C2_time_shift"])

    mean_context = context.Context(
        wheel=np.tile(train.wheel.mean(axis=0), (1, 1)),
        task=np.tile(train.task.mean(axis=0), (1, 1)),
        phase=np.array(["no_event"], dtype="<U8"),
        moving=np.array([False]))
    mean_prediction = context.context_predictions(train, mean_context, residual)["C2"][0]
    np.testing.assert_allclose(mean_prediction, np.zeros((4, 2)),
                               rtol=0.0, atol=1e-12)
    fit_predictions = context.context_predictions(train, train, residual)
    for name in ("C1", "C2"):
        np.testing.assert_allclose(fit_predictions[name].mean(axis=0),
                                   np.zeros((4, 2)), rtol=0.0, atol=1e-12)
    constant = np.full((40, 4, 2), 3.7)
    constant_predictions = context.context_predictions(train, eval_ctx, constant)
    for name in ("C1", "C2", "C2_time_shift", "C2_within_phase_wheel"):
        np.testing.assert_allclose(constant_predictions[name], 0.0,
                                   rtol=0.0, atol=1e-12)

    shifted_train = context.Context(train.wheel + 123.0, train.task + 45.0,
                                    train.phase, train.moving)
    shifted_eval = context.Context(eval_ctx.wheel + 123.0, eval_ctx.task + 45.0,
                                   eval_ctx.phase, eval_ctx.moving)
    np.testing.assert_allclose(
        context.context_predictions(shifted_train, shifted_eval, residual)["C2"],
        predictions["C2"], rtol=0.0, atol=1e-10)

    with pytest.raises(IntakeError, match="both"):
        context.context_predictions(train, eval_ctx, residual,
                                    global_fit=np.zeros((40, 1)))
    global_fit = rng.normal(size=(40, 1))
    global_eval = rng.normal(size=(15, 1))
    with_global = context.context_predictions(train, eval_ctx, residual,
                                              global_fit, global_eval)
    assert with_global["C3"].shape == (15, 4, 2)
    assert np.isfinite(with_global["C3"]).all()
    train_global = rng.normal(size=(40, 1))
    constant_global = context.context_predictions(
        train, eval_ctx, constant, global_fit, global_eval)
    np.testing.assert_allclose(constant_global["C3"], 0.0,
                               rtol=0.0, atol=1e-12)
    fit_global = context.context_predictions(
        train, train, residual, train_global, train_global)["C3"]
    np.testing.assert_allclose(fit_global.mean(axis=0), np.zeros((4, 2)),
                               rtol=0.0, atol=1e-12)
    with pytest.raises(IntakeError, match=r"\[n_fit, h, 2\]"):
        context.context_predictions(train, eval_ctx, residual[:, :, :1])


def test_within_phase_wheel_placebo_keeps_event_design_and_centered_rows():
    rng = np.random.default_rng(29)
    values = rng.normal(size=(22, 5))
    phase = np.array(["no_event"] * 5 + ["start"] * 3
                     + ["stim_on"] * 8 + ["feedback"] * 6)
    design = context._within_phase_wheel_placebo(values, phase)
    # Task recencies are never rotated.
    np.testing.assert_array_equal(design[:, 2:], values[:, 2:])
    for name in context.PHASES:
        index = np.flatnonzero(phase == name)
        if len(index) >= 4:
            assert not np.array_equal(design[index, :2], values[index, :2])
            for column in (0, 1):
                assert sorted(design[index, column].tolist()) == sorted(
                    values[index, column].tolist())
            np.testing.assert_allclose(design[index, :2].mean(axis=0),
                                       values[index, :2].mean(axis=0),
                                       rtol=0.0, atol=1e-12)
        else:
            np.testing.assert_array_equal(design[index], values[index])
    with pytest.raises(IntakeError, match="strata"):
        context._within_phase_wheel_placebo(
            values[:8], np.array(["start", "stim_on", "no_event", "feedback"] * 2))

    train, eval_ctx, _ = _prediction_fixture(seed=31)
    residual = np.zeros((40, 2, 2))
    residual[:, :, 0] = 4.0 * train.wheel[:, 0][:, None]
    residual[:, :, 1] = -3.0 * train.wheel[:, 1][:, None]
    predictions = context.context_predictions(train, eval_ctx, residual)
    assert not np.allclose(predictions["C2"],
                           predictions["C2_within_phase_wheel"])


def test_behavior_only_is_the_fit_target_mean_plus_the_centered_ridge():
    train, eval_ctx, _ = _prediction_fixture(seed=37)
    rng = np.random.default_rng(41)
    targets = rng.normal(size=(40, 4, 2))
    result = context.behavior_only(train, eval_ctx, targets)
    assert result.shape == (15, 4, 2) and np.isfinite(result).all()
    mean_context = context.Context(
        wheel=np.tile(train.wheel.mean(axis=0), (1, 1)),
        task=np.tile(train.task.mean(axis=0), (1, 1)),
        phase=np.array(["no_event"], dtype="<U8"),
        moving=np.array([False]))
    np.testing.assert_allclose(
        context.behavior_only(train, mean_context, targets)[0],
        targets.mean(axis=0), rtol=0.0, atol=1e-12)
    zero_bias = context.context_predictions(train, eval_ctx, targets)["C2"]
    np.testing.assert_allclose(
        result, targets.mean(axis=0)[None, :, :] + zero_bias,
        rtol=0.0, atol=1e-12)
    constant = np.full((40, 4, 2), 2.5)
    np.testing.assert_allclose(
        context.behavior_only(train, eval_ctx, constant), 2.5,
        rtol=0.0, atol=1e-12)
    with pytest.raises(IntakeError, match=r"\[n_fit, h, 2\]"):
        context.behavior_only(train, eval_ctx, targets[:, 0])


def test_joint_diagnostic_covers_the_registered_horizon_list():
    train, eval_ctx, behavior = _prediction_fixture(seed=43)
    rng = np.random.default_rng(47)
    fit_origins = np.arange(1.0, 41.0)
    eval_origins = np.arange(41.0, 56.0)
    horizons = [100, 500, 1000, 5000, 15000, 30000]
    target_fit = rng.normal(5.0, 1.0, size=(40, len(horizons), 2))
    target_eval = rng.normal(5.0, 1.0, size=(15, len(horizons), 2))
    base_fit = rng.normal(5.0, 0.5, size=(40, len(horizons), 2))
    base_eval = rng.normal(5.0, 0.5, size=(15, len(horizons), 2))
    diagnostic = context.joint_diagnostic(
        train, eval_ctx, behavior, horizons, fit_origins, eval_origins,
        target_fit, target_eval, base_fit, base_eval)
    assert diagnostic["anchor"] == {"bin_ms": 1000, "dim": 2}
    assert diagnostic["horizons_ms"] == horizons
    assert set(diagnostic["horizons"]) == set(horizons)
    assert "labels only" in diagnostic["wheel_label"]
    for index, horizon in enumerate(horizons):
        residual = (target_fit[:, index, :] - base_fit[:, index, :])[:, None, :]
        correction = context.context_predictions(
            train, eval_ctx, residual)["C2"][:, 0, :]
        expected_neural = float(np.mean(np.square(
            base_eval[:, index, :] + correction - target_eval[:, index, :])))
        expected_baseline = float(np.mean(np.square(
            base_eval[:, index, :] - target_eval[:, index, :])))
        record = diagnostic["horizons"][horizon]
        assert record["heads"].startswith("independent")
        assert record["neural"]["mse_hz2"] == pytest.approx(expected_neural)
        assert record["neural"]["baseline_mse_hz2"] == pytest.approx(
            expected_baseline)
        assert record["neural"]["n_origins"] == 15
        wheel = record["wheel"]
        assert wheel["interval_s"] == [max(horizon - 1000, 0) / 1000.0,
                                       horizon / 1000.0]
        assert wheel["n_origins"] == 15
        if horizon == 100:
            assert wheel["status"] == "missing"
            assert wheel["n_scored"] == 0
            assert wheel["coverage"]["evaluation"]["n_single_sample"] == 15
            assert wheel["mse_rad2"] is None
        else:
            assert wheel["status"] == "observed"
            assert wheel["n_scored"] == 15
            assert wheel["coverage"]["evaluation"]["n_observed"] == 15
            assert np.isfinite(wheel["mse_rad2"]) and wheel["mse_rad2"] >= 0.0
            assert np.isfinite(wheel["baseline_mse_rad2"])
            assert wheel["baseline_mse_rad2"] >= 0.0
    json.dumps(diagnostic)
    with pytest.raises(IntakeError, match="unique"):
        context.joint_diagnostic(
            train, eval_ctx, behavior, [1000, 1000], fit_origins, eval_origins,
            target_fit[:, :1, :], target_eval[:, :1, :],
            base_fit[:, :1, :], base_eval[:, :1, :])


def test_joint_anchor_marks_sparse_wheel_intervals_without_failing():
    wheel_t = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 1.8,
                        2.6, 2.9, 3.5, 4.5, 9.4, 9.7])
    wheel_x = np.arange(len(wheel_t), dtype=float)
    behavior = _behavior(wheel_t, wheel_x, _empty_trials())
    train_a = context.make_context(behavior, np.array([1.0, 2.0]), 0)
    eval_a = context.make_context(behavior, np.array([5.0, 7.0, 9.0]), 0)
    rng = np.random.default_rng(59)
    targets_fit = {1000: rng.normal(size=(2, 2))}
    targets_eval = {1000: rng.normal(size=(3, 2))}
    base_fit = {1000: rng.normal(size=(2, 2))}
    base_eval = {1000: rng.normal(size=(3, 2))}
    diagnostic = context.joint_diagnostic(
        train_a, eval_a, behavior, [1000], np.array([1.0, 2.0]),
        np.array([5.0, 7.0, 9.0]), targets_fit, targets_eval,
        base_fit, base_eval)
    wheel = diagnostic["horizons"][1000]["wheel"]
    assert wheel["status"] == "observed"
    assert wheel["n_scored"] == 1
    assert wheel["coverage"]["evaluation"]["n_zero_sample"] == 2
    assert wheel["coverage"]["evaluation"]["n_observed"] == 1
    assert np.isfinite(wheel["mse_rad2"])
    json.dumps(diagnostic)

    eval_b = context.make_context(behavior, np.array([5.0, 7.0]), 0)
    missing_eval = context.joint_diagnostic(
        train_a, eval_b, behavior, [1000], np.array([1.0, 2.0]),
        np.array([5.0, 7.0]), targets_fit,
        {1000: targets_eval[1000][:2]}, base_fit,
        {1000: base_eval[1000][:2]})
    missing_wheel = missing_eval["horizons"][1000]["wheel"]
    assert missing_wheel["status"] == "missing"
    assert missing_wheel["mse_rad2"] is None
    assert missing_wheel["reason"] == "no observed evaluation intervals"
    json.dumps(missing_eval)

    train_c = context.make_context(behavior, np.array([5.0, 7.0]), 0)
    eval_c = context.make_context(behavior, np.array([9.0]), 0)
    missing_fit = context.joint_diagnostic(
        train_c, eval_c, behavior, [1000], np.array([5.0, 7.0]),
        np.array([9.0]), targets_fit, {1000: targets_eval[1000][2:]},
        base_fit, {1000: base_eval[1000][2:]})
    missing_fit_wheel = missing_fit["horizons"][1000]["wheel"]
    assert missing_fit_wheel["status"] == "missing"
    assert missing_fit_wheel["reason"] == "fewer than two observed fit intervals"
    json.dumps(missing_fit)


def test_joint_wheel_head_retains_its_fitted_mean():
    behavior = _behavior([1.0, 1.5, 2.0, 2.5, 5.0, 5.5],
                         [0.0, 0.2, 0.2, 0.6, 1.0, 2.0], _empty_trials())
    train = context.Context(wheel=np.zeros((2, 2)),
                            task=np.full((2, 3), 180.0),
                            phase=np.array(["no_event", "no_event"]),
                            moving=np.zeros(2, dtype=bool))
    eval_ctx = context.Context(wheel=np.zeros((1, 2)),
                               task=np.full((1, 3), 180.0),
                               phase=np.array(["no_event"]),
                               moving=np.zeros(1, dtype=bool))
    rng = np.random.default_rng(61)
    diagnostic = context.joint_diagnostic(
        train, eval_ctx, behavior, [1000], np.array([1.0, 2.0]),
        np.array([5.0]), {1000: rng.normal(size=(2, 2))},
        {1000: rng.normal(size=(1, 2))},
        {1000: rng.normal(size=(2, 2))},
        {1000: rng.normal(size=(1, 2))})
    wheel = diagnostic["horizons"][1000]["wheel"]
    assert wheel["status"] == "observed"
    assert wheel["n_scored"] == 1
    assert wheel["fit_mean_rad"] == pytest.approx(0.3)
    assert wheel["mse_rad2"] == pytest.approx(0.49)
    assert wheel["baseline_mse_rad2"] == pytest.approx(0.49)
    json.dumps(diagnostic)


def test_future_wheel_label_is_strictly_inside_the_target_interval():
    behavior = _behavior([0.0, 0.4, 0.999999, 1.0, 1.5, 2.0],
                         [0.0, 0.1, 0.3, 9.0, 1.0, 4.0], _empty_trials())
    labels, counts = context._future_abs_wheel(
        behavior, np.array([0.0, 1.0]), 1000)
    # Samples exactly at the interval end are excluded; a sample exactly at the
    # start is included because the target interval is half-open [start, end).
    np.testing.assert_allclose(labels, [0.3, 8.0], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(counts, [3, 2])
    sparse = _behavior([0.0, 0.5], [0.2, 0.9], _empty_trials())
    labels, counts = context._future_abs_wheel(sparse, np.array([0.5, 3.0]), 1000)
    np.testing.assert_array_equal(labels, [0.0, 0.0])
    np.testing.assert_array_equal(counts, [1, 0])
    # Short targets start at the origin rather than one second before it.
    labels, counts = context._future_abs_wheel(behavior, np.array([0.0]), 500)
    np.testing.assert_allclose(labels, [0.1], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(counts, [2])
    labels, counts = context._future_abs_wheel(behavior, np.array([0.0]), 100)
    np.testing.assert_array_equal(labels, [0.0])
    np.testing.assert_array_equal(counts, [1])
    past_guard = _behavior([-0.5, 0.05], [1000.0, 1.0], _empty_trials())
    labels, counts = context._future_abs_wheel(past_guard, np.array([0.0]), 100)
    np.testing.assert_array_equal(labels, [0.0])
    np.testing.assert_array_equal(counts, [1])
    delayed = _behavior([4.2, 4.7], [5.0, 7.0], _empty_trials())
    labels, counts = context._future_abs_wheel(delayed, np.array([0.0]), 5000)
    np.testing.assert_allclose(labels, [2.0], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(counts, [2])


def _audit_behavior() -> dict:
    wheel_t = np.arange(-1.0, 200.0, 0.25)
    wheel_x = 0.3 * np.sin(wheel_t) + 0.01 * wheel_t
    starts = np.arange(0.5, 195.0, 3.0)
    return _behavior(wheel_t, wheel_x,
                     {"intervals_0": starts,
                      "stimOn_times": starts + 0.4,
                      "feedback_times": starts + 1.0})


def test_audit_prefix_reconstructs_untouched_clocks_and_detects_changes():
    behavior = _audit_behavior()
    wheel_before = behavior["wheel_x"].copy()
    starts_before = behavior["trials"]["intervals_0"].copy()
    result = context.audit_prefix(behavior, np.arange(0.0, 151.0), 0)
    assert result["pass"] is True
    assert result["cuts_s"] == [60.0, 120.0]
    assert result["n_origins"] == 151
    for check in result["checks"]:
        assert check["future_wheel"]["pre_cut_rows_equal"] is True
        assert check["future_wheel"]["at_cut_rows_equal"] is True
        assert check["future_wheel"]["changed_rows_after_cut"] > 0
        assert check["future_wheel"]["status"] == "detected"
        assert check["wheel_coverage"]["n_zero_sample"] == 0
        assert check["future_events"]["pre_cut_rows_equal"] is True
        assert check["future_events"]["at_cut_rows_equal"] is True
        assert check["future_events"]["changed_rows_after_cut"] > 0
        assert check["earlier_wheel"]["pre_delivery_rows_equal"] is True
        assert check["earlier_wheel"]["changed_rows_after_delivery"] > 0
        assert check["earlier_wheel"]["status"] == "detected"
        assert check["earlier_wheel"]["witness_changed"] is True
        assert check["earlier_wheel"]["witness_origin_s"] == check["cut_s"]
    json.dumps(result)
    np.testing.assert_array_equal(behavior["wheel_x"], wheel_before)
    np.testing.assert_array_equal(behavior["trials"]["intervals_0"], starts_before)

    missing_cut = np.arange(0.0, 151.0)
    missing_cut = missing_cut[missing_cut != 120.0]
    with pytest.raises(IntakeError, match="120"):
        context.audit_prefix(behavior, missing_cut, 0)


def test_audit_prefix_tolerates_empty_wheel_intervals():
    wheel_t = np.concatenate([np.arange(-1.0, 55.0, 0.5),
                              np.arange(60.5, 115.0, 0.5),
                              np.arange(120.5, 160.0, 0.5)])
    wheel_x = 0.2 * np.sin(wheel_t) + 0.01 * wheel_t
    starts = np.arange(0.5, 155.0, 3.0)
    behavior = _behavior(wheel_t, wheel_x,
                         {"intervals_0": starts,
                          "stimOn_times": starts + 0.4,
                          "feedback_times": starts + 1.0})
    result = context.audit_prefix(behavior, np.arange(0.0, 151.0), 0)
    assert result["pass"] is True
    for check in result["checks"]:
        assert check["wheel_coverage"]["n_zero_sample"] > 0
        assert check["future_wheel"]["pre_cut_rows_equal"] is True
        assert check["future_wheel"]["at_cut_rows_equal"] is True
        assert check["future_wheel"]["detectable"] is True
        assert check["future_wheel"]["status"] == "detected"
        assert check["earlier_wheel"]["status"] == "detected"
        assert check["earlier_wheel"]["witness_changed"] is True
        assert check["earlier_wheel"]["changed_rows_after_delivery"] > 0
        assert check["earlier_wheel"]["witness_origin_s"] == {
            60.0: 55.0, 120.0: 115.0}[check["cut_s"]]
    json.dumps(result)


def test_audit_prefix_reports_sparse_whole_windows_without_failing():
    wheel_t = np.arange(0.0, 160.0, 1.0)
    wheel_x = np.sin(wheel_t)
    starts = np.arange(0.5, 155.0, 3.0)
    behavior = _behavior(wheel_t, wheel_x,
                         {"intervals_0": starts,
                          "stimOn_times": starts + 0.4,
                          "feedback_times": starts + 1.0})
    result = context.audit_prefix(behavior, np.arange(0.0, 151.0), 0)
    assert result["pass"] is True
    for check in result["checks"]:
        assert check["wheel_coverage"]["n_observed"] == 0
        assert check["future_wheel"]["status"] == "insufficient_wheel_samples_after_cut"
        assert check["future_wheel"]["detectable"] is False
        assert check["earlier_wheel"]["status"] == "insufficient_wheel_samples_before_cut"
        assert check["earlier_wheel"]["witness_changed"] is False
        assert check["earlier_wheel"]["witness_origin_s"] is None
    json.dumps(result)


def test_invalid_contracts_raise_intake_error_consistently():
    with pytest.raises(IntakeError, match="misaligned"):
        context.make_context({"wheel_t": [0.0, 1.0], "wheel_x": [0.0],
                              "trials": _empty_trials()}, [1.0], 0)
    with pytest.raises(IntakeError, match="missing stimOn_times"):
        context.make_context({"wheel_t": [0.0, 1.0], "wheel_x": [0.0, 1.0],
                              "trials": {"intervals_0": [0.0],
                                         "feedback_times": []}}, [1.0], 0)
    with pytest.raises(IntakeError, match="not ordered"):
        context.make_context(
            _behavior([0.0, 1.0], [0.0, 1.0],
                      {"intervals_0": np.array([2.0, 1.0]),
                       "stimOn_times": np.array([]),
                       "feedback_times": np.array([])}), [2.0], 0)
    empty = context.make_context(_behavior([0.0], [0.0], _empty_trials()), [0.0], 0)
    np.testing.assert_array_equal(empty.wheel, np.array([[0.0, 0.0]]))
    np.testing.assert_array_equal(empty.wheel_samples, np.array([0]))
    train, eval_ctx, _ = _prediction_fixture(seed=53)
    with pytest.raises(IntakeError, match="Context"):
        context.context_predictions(train, object(), np.zeros((40, 1, 2)))


def test_module_imports_stay_within_numpy_and_stdlib():
    source = Path(context.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    absolute, calls = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            absolute.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                assert node.level == 1 and node.module == "m0_ibl_sources"
            else:
                absolute.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.add(node.func.id)
    assert absolute <= {"numpy", "dataclasses", "__future__"}
    assert not absolute & {"urllib", "requests", "socket", "http", "pyarrow",
                           "pandas", "scipy", "sklearn", "subprocess", "os",
                           "pathlib", "io"}
    assert "open" not in calls
    for name in ("Context", "make_context", "context_predictions",
                 "behavior_only", "joint_diagnostic", "audit_prefix"):
        assert hasattr(context, name)

import numpy as np
import pytest

from experiments.magi_hg_round import pi3_ibl_assay as assay
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def test_target_uses_exact_half_open_window_and_never_fills_missing_samples():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 13.5, 14.0, 14.5, 15.0, 15.5])
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    result = assay.targets(t, x, np.array([10.0]), 5000)
    assert result["valid"].tolist() == [True]
    assert result["samples"].tolist() == [2]
    # start boundary is the last sample strictly before 14.0 (13.5); x(15.0) is excluded.
    assert result["target"][0] == pytest.approx(2.0)
    short = assay.targets(t, x, np.array([10.0]), 1000)
    assert short["valid"].tolist() == [False]
    assert np.isnan(short["target"][0])
    with pytest.raises(IntakeError):
        assay.targets(t, x, np.array([10.0]), 1500)


def test_wheel_features_are_strictly_past_and_a_future_sample_cannot_change_them():
    t = np.arange(0.0, 40.0, 0.5)
    x = np.sin(t)
    origins = np.array([20.0, 21.0])
    before, counts = assay.wheel_features(t, x, origins)
    keep = t < 20.0
    after, _ = assay.wheel_features(t[keep], x[keep], origins[:1])
    np.testing.assert_array_equal(before[:1], after)
    changed = x.copy()
    changed[t >= 21.0] += 1e6
    injected, _ = assay.wheel_features(t, changed, origins)
    np.testing.assert_array_equal(before, injected)
    assert counts.min() >= 2


def test_task_recency_excludes_an_event_exactly_at_the_origin_and_caps_at_180_seconds():
    trials = {key: np.array([5.0, 10.0, 15.0, 20.0]) for key in assay.TASK_KEYS}
    rows = assay.task_features(trials, np.array([20.0, 20.5, 0.0]))
    np.testing.assert_allclose(rows[:, 0], [5.0, 0.5, assay.FEATURE_CAP_S])
    np.testing.assert_allclose(rows[:, 1], [5.0, 0.5, assay.FEATURE_CAP_S])


def test_neural_columns_read_the_two_fixed_preceding_seconds():
    counts = np.arange(180 * 4, dtype=np.float64).reshape(180, 4)
    columns = assay.neural_columns(counts, np.array([10]))
    np.testing.assert_array_equal(columns, np.concatenate((counts[8], counts[9]))[None, :])
    changed = counts.copy()
    changed[10:] += 1e6
    np.testing.assert_array_equal(assay.neural_columns(changed, np.array([10])), columns)
    with pytest.raises(IntakeError):
        assay.neural_columns(counts, np.array([0]))


def test_pca_and_ridge_transforms_never_fit_on_application_rows():
    rng = np.random.default_rng(7)
    fit = rng.normal(size=(112, 80))
    evaluation = rng.normal(size=(151, 80))
    basis = assay.pca_fit(fit, 8)
    altered = evaluation * 1e3
    np.testing.assert_array_equal(assay.pca_fit(fit, 8).components, basis.components)
    np.testing.assert_array_equal(assay.pca_apply(basis, evaluation),
                                  ((evaluation - basis.center) / basis.scale) @ basis.components.T)
    assert not np.allclose(assay.pca_apply(basis, altered), assay.pca_apply(basis, evaluation))
    residual = rng.normal(size=112)
    correction = assay.correction_fit(fit[:, :8], residual, 3.0)
    assert correction.mean == 0.0
    assert not np.allclose(assay.fit_behavior(fit[:, :8], residual, {"selected": 3.0}).mean, 0.0)


def test_behavior_selection_is_deterministic_and_includes_the_fit_mean_candidate():
    rng = np.random.default_rng(11)
    features = rng.normal(size=(112, 16))
    target = rng.normal(size=112)
    first = assay.select_behavior(features, target)
    second = assay.select_behavior(features, target)
    assert first == second
    assert first["selected"] in ("mean", *assay.PENALTIES)
    assert set(first["cv_mean_mse"]) == {"mean", *assay.PENALTIES}


def synthetic_mouse(seed, signal: float, n_fit: int = 112, n_eval: int = 151):
    rng = np.random.default_rng(seed)
    total = n_fit + n_eval
    behavior = rng.normal(size=(total, 16))
    latent = rng.normal(size=(total, 4))
    target = behavior @ rng.normal(size=16) * 0.15 + 0.45 * rng.normal(size=total)
    neural = latent @ rng.normal(size=(4, 80)) * 0.6 + rng.normal(size=(total, 80))
    if signal:
        target += latent[:, 0] * signal
    return (behavior[:n_fit], target[:n_fit], neural[:n_fit],
            behavior[n_fit:], target[n_fit:], neural[n_fit:])


def run_arm(seed, signal, shift_same=False):
    xb, y, nf, xbe, ye, ne = synthetic_mouse(seed, signal)
    selection = assay.select_behavior(xb, y)
    behavior = assay.fit_behavior(xb, y, selection)
    base = behavior.predict(xbe)
    correction_selection = assay.select_correction(xb, selection, y, nf)
    penalty = correction_selection["selected"]
    residual = y - behavior.predict(xb)
    if penalty is None:
        neural = base.copy()
    else:
        basis = assay.pca_fit(nf, assay.PRIMARY_DIM)
        correction = assay.correction_fit(assay.pca_apply(basis, nf), residual, penalty)
        neural = base + correction.predict(assay.pca_apply(basis, ne))
    if shift_same:
        shifted = neural.copy()
    else:
        shifted = base.copy()
    return behavior.kind, penalty, assay.score(base, ye)["mse"], assay.score(neural, ye)["mse"], assay.score(shifted, ye)["mse"]


def test_nested_correction_is_quiet_on_a_null_neural_stream_and_detects_a_real_signal():
    null_rows = [run_arm(seed, 0.0) for seed in range(12)]
    null_gain = np.mean([(row[2] - row[3]) / row[2] for row in null_rows])
    assert abs(null_gain) < 0.06
    signal_rows = [run_arm(seed, 1.2) for seed in range(12)]
    signal_gain = np.mean([(row[2] - row[3]) / row[2] for row in signal_rows])
    assert signal_gain > 0.05
    assert sum(1 for row in signal_rows if row[3] < row[2]) >= 10


def test_primary_gate_requires_both_controls_and_five_mice():
    behavior = [1.0] * 6
    neural = [0.9] * 6
    shift = [0.95] * 6
    passed = assay.primary_gate(behavior, neural, shift, positive_mice=6)
    assert passed["supports"] is True and passed["status"] == "supported"
    tied_shift = assay.primary_gate(behavior, neural, neural, positive_mice=6)
    assert tied_shift["supports"] is False
    null = assay.primary_gate(behavior, behavior, behavior, positive_mice=0)
    assert null["supports"] is False and null["status"] == "not_identified_no_positive_neural_correction"
    one_win_short = assay.primary_gate([1.0] * 6, [1.0, 1.0, 0.9, 0.9, 0.9, 0.9], [1.0] * 6, positive_mice=6)
    assert one_win_short["neural_vs_behavior"]["wins"] == 4
    assert one_win_short["supports"] is False


def test_shift_control_blocks_an_arm_that_only_reproduces_its_own_shift():
    rows = [run_arm(seed, 1.2, shift_same=True) for seed in range(6)]
    behavior = [row[2] for row in rows]
    neural = [row[3] for row in rows]
    shift = [row[4] for row in rows]
    gate = assay.primary_gate(behavior, neural, shift, positive_mice=6)
    assert gate["neural_vs_behavior"]["equal_mouse_mean_relative_gain"] > 0.02
    assert gate["supports"] is False


def test_dimension_curve_reports_every_frozen_dimension_and_identifies_a_low_rank_signal():
    xb, y, nf, xbe, ye, ne = synthetic_mouse(21, 1.2)
    selection = assay.select_behavior(xb, y)
    behavior = assay.fit_behavior(xb, y, selection)
    curve = assay.dimension_curve(xb, y, nf, ne, xbe, ye, selection, behavior)
    assert list(curve) == [str(dim) for dim in assay.DIMENSIONS]
    assert all("eval_mse" in row and "selected_penalty" in row for row in curve.values())
    assert curve["32"]["unsupported"] is False or curve["32"]["eval_mse"] is not None
    identified = assay.d_neural_from_curve(curve)
    assert identified["identified"] is True
    assert identified["d_neural"] in assay.DIMENSIONS


def neural_world(seed, signal: bool):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 700.0, 0.1)
    x = np.cumsum(rng.normal(scale=0.02, size=len(t)))
    wheel = {"wheel_t": t, "wheel_x": x}
    trials = {key: np.arange(40.0, 660.0, 7.0) for key in assay.TASK_KEYS}
    fit_span, cal_span, eval_span = [30, 210], [270, 450], [450, 630]
    fit_stream = assay.clip_stream({**wheel, "trials": trials}, *fit_span)
    support_stream = assay.clip_stream({**wheel, "trials": trials}, cal_span[0], eval_span[1])
    fit_origins = fit_span[0] + np.arange(39, 151, dtype=np.float64)
    eval_origins = eval_span[0] + np.arange(0, 151, dtype=np.float64)

    def y5(origins):
        return assay.targets(wheel["wheel_t"], wheel["wheel_x"], origins, 5000)["target"]

    def counts(origins):
        matrix = 5.0 + rng.poisson(3.0, size=(180, 40)).astype(np.float64)
        if signal:
            future = y5(origins + 1.0)
            matrix[:, 0] = 1000.0 + 300.0 * np.where(np.isfinite(future), future, 0.0)
        return np.rint(matrix).astype(np.int64)

    fit_counts = counts(fit_span[0] + np.arange(180))
    cal_counts = counts(cal_span[0] + np.arange(180))
    eval_counts = counts(eval_span[0] + np.arange(180))
    combined = np.vstack((cal_counts, eval_counts))
    return (fit_stream, support_stream, fit_origins, eval_origins,
            fit_counts, combined, np.arange(39, 151),
            {"current": 180 + np.arange(151), "shifted": 180 + np.arange(151) - assay.SHIFT_S})


def test_neural_arm_recovers_a_past_bin_signal_and_the_shift_control_does_not():
    fit_stream, support, fo, eo, fit_counts, combined, fit_bins, eval_bins = neural_world(5, True)
    result = assay.evaluate_horizon(fit_stream, support, fit_stream["trials"], support["trials"],
                                    fo, eo, 5000, counts_fit=fit_counts, counts_eval=combined,
                                    fit_bins=fit_bins, eval_bins=eval_bins)
    diagnostics = result["diagnostics"]
    assert diagnostics["correction_penalty"] is not None
    assert diagnostics["correction_zero_identity"] is False
    assert result["scores"]["behavior_plus_neural"]["mse"] < result["scores"]["behavior_only"]["mse"]
    assert result["scores"]["behavior_plus_neural"]["mse"] < result["scores"]["behavior_plus_past_shift"]["mse"]
    assert diagnostics["d_neural"]["identified"] is True
    assert diagnostics["eval_rows"] <= 151 and diagnostics["fit_rows"] <= 112


def test_neural_arm_is_exactly_the_behavior_baseline_when_the_correction_selects_zero():
    fit_stream, support, fo, eo, fit_counts, combined, fit_bins, eval_bins = neural_world(6, False)
    result = assay.evaluate_horizon(fit_stream, support, fit_stream["trials"], support["trials"],
                                    fo, eo, 5000, counts_fit=fit_counts, counts_eval=combined,
                                    fit_bins=fit_bins, eval_bins=eval_bins)
    diagnostics = result["diagnostics"]
    base = result["scores"]["behavior_only"]["mse"]
    neural = result["scores"]["behavior_plus_neural"]["mse"]
    if diagnostics["correction_penalty"] is None:
        assert diagnostics["correction_zero_identity"] is True
        assert neural == pytest.approx(base, rel=0.0, abs=0.0)
    else:
        assert neural <= base * 1.05


def test_support_floor_counts_used_rows_not_candidates():
    from experiments.magi_hg_round import pi3_ibl_neural as runner
    cfg = runner.contract.pinned_json(runner.PROTOCOL)
    animals = [{"subject": s, "engineering_pass": True, "horizons": {"5000": {"diagnostics": {
        "fit_rows": 112, "eval_rows": 151, "task_events": True, "correction_penalty": 1.0,
    }}}} for s in cfg["cohort_order"]]
    animals[-1]["horizons"]["5000"]["diagnostics"]["fit_rows"] = 111
    decision = runner.verdict(animals, {"5000": {}}, cfg)
    assert decision["status"] == "support_insufficient"
    assert decision["primary_neural_supported"] is None
    assert decision["support_insufficient"] == [animals[-1]["subject"]]

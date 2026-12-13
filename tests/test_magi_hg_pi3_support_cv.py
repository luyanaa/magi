import numpy as np
import pytest

from experiments.magi_hg_round import pi3_support_cv as support


def _chronological(rows: int) -> np.ndarray:
    return np.arange(rows, dtype=np.float64)


def _behavior_case(seed: int = 0, rows: int = 120, eval_rows: int = 40):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, support.FEATURE_WIDTH))
    eval_features = rng.normal(size=(eval_rows, support.FEATURE_WIDTH))
    target = 2.0 * features[:, 16] - features[:, 17] + 0.05 * rng.normal(size=rows)
    eval_target = 2.0 * eval_features[:, 16] - eval_features[:, 17] + 0.05 * rng.normal(size=eval_rows)
    return features, target, _chronological(rows), eval_features, eval_target


def _neural_case(seed: int = 0, rows: int = 180, eval_rows: int = 60):
    rng = np.random.default_rng(seed)
    bins = 600
    factors = np.zeros((bins, 2), dtype=np.float64)
    innovations = rng.normal(size=(bins, 2))
    for index in range(1, bins):
        factors[index] = 0.9 * factors[index - 1] + innovations[index]
    counts = 20.0 + factors
    fit_bins = np.arange(150, 150 + rows, dtype=np.int64)
    eval_bins = np.arange(450, 450 + eval_rows, dtype=np.int64)
    features = rng.normal(size=(rows, support.FEATURE_WIDTH))
    eval_features = rng.normal(size=(eval_rows, support.FEATURE_WIDTH))
    current, _ = support.low_rank_columns(counts, fit_bins)
    current_eval, _ = support.low_rank_columns(counts, eval_bins)
    target = (3.0 * current[:, 0] + 2.0 * current[:, 2]
              + 1.5 * current[:, 1] + 1.0 * current[:, 3]
              + 0.05 * rng.normal(size=rows))
    eval_target = (3.0 * current_eval[:, 0] + 2.0 * current_eval[:, 2]
                   + 1.5 * current_eval[:, 1] + 1.0 * current_eval[:, 3]
                   + 0.05 * rng.normal(size=eval_rows))
    return {
        "X": features,
        "y": target,
        "origins": _chronological(rows),
        "counts": counts,
        "bins": fit_bins,
        "X_eval": eval_features,
        "y_eval": eval_target,
        "counts_eval": counts,
        "bins_eval": eval_bins,
    }


def test_folds_purge_actual_times_and_partition_the_remainder_exactly():
    origins = np.array([0, 1, 2, 5, 6, 10, 11, 12, 20, 21, 22,
                        40, 41, 42, 60, 61, 62, 80, 81, 82], dtype=np.float64)
    pairs = support.folds(origins, 5)
    assert len(pairs) == support.N_FOLDS
    split = len(origins) // 2
    covered = np.concatenate([valid for _, valid in pairs])
    np.testing.assert_array_equal(covered, np.arange(split, len(origins)))
    previous = None
    for train, valid in pairs:
        assert train.dtype == np.int64 and valid.dtype == np.int64
        np.testing.assert_array_equal(valid, np.arange(valid[0], valid[-1] + 1))
        assert np.all(train < valid[0])
        np.testing.assert_array_equal(
            train, np.arange(valid[0])[origins[:valid[0]] + 5.0 <= origins[valid[0]]])
        assert len(train) >= support.MIN_TRAIN_ROWS
        if previous is not None:
            assert set(previous).issubset(set(train.tolist()))
        previous = train.tolist()


def test_folds_allow_exact_half_open_equality_and_purge_only_strictly_later_targets():
    origins = np.array([0.0, 5.0, 10.0, 10.001, 11.0, 12.0,
                        40.0, 41.0, 42.0, 43.0, 44.0, 45.0])
    train, valid = support.folds(origins, 30)[0]
    assert valid[0] == 6
    # origin=10 ends its target exactly at the first validation origin (allowed);
    # origin=10.001 reaches past it and is purged even though the row count is small.
    np.testing.assert_array_equal(train, np.array([0, 1, 2], dtype=np.int64))


def test_folds_with_h30_use_the_large_hole_not_a_row_count_approximation():
    origins = np.concatenate((np.arange(0, 10, dtype=np.float64),
                              np.arange(100, 110, dtype=np.float64),
                              np.arange(200, 210, dtype=np.float64)))
    pairs = support.folds(origins, 30)
    train, valid = pairs[0]
    assert valid[0] == 15
    np.testing.assert_array_equal(train, np.arange(0, 10))
    assert np.all(origins[train] + 30.0 <= origins[valid[0]])
    for train, valid in pairs:
        assert np.all(origins[train] + 30.0 <= origins[valid[0]])


def test_folds_fail_closed_on_bad_or_insufficient_support():
    with pytest.raises(ValueError):
        support.folds(np.arange(9, dtype=np.float64), 5)
    with pytest.raises(ValueError):
        support.folds(np.arange(12, dtype=np.float64), 0)
    with pytest.raises(ValueError):
        support.folds(np.arange(12, dtype=np.float64), 100)
    with pytest.raises(ValueError):
        support.folds(np.array([0.0, 2.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]), 1)
    with pytest.raises(ValueError):
        support.folds(np.array([0.0, 1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]), 1)


def test_behavior_selects_by_fit_only_cv_and_ignores_evaluation_labels():
    features, target, origins, eval_features, eval_target = _behavior_case(seed=3)
    first = support.behavior(features, target, origins, 5, eval_features, eval_target)
    assert first["selected"] in support.ARMS
    assert set(first["cv_mse"]) == set(support.ARMS)
    assert set(first["eval_mse"]) == {*support.ARMS, "selected"}
    assert first["eval_mse"]["selected"] == first["eval_mse"][first["selected"]]

    changed_eval = eval_features.copy()
    changed_eval[:, support.WHEEL_WIDTH:] *= 1e6
    changed_target = -eval_target + 1e6
    second = support.behavior(features, target, origins, 5, changed_eval, changed_target)
    assert second["selected"] == first["selected"]
    assert second["selected_penalty"] == first["selected_penalty"]
    assert second["cv_mse"] == first["cv_mse"]
    assert second["fold_sizes"] == first["fold_sizes"]
    assert second["eval_mse"] != first["eval_mse"]


def test_behavior_ties_prefer_the_mean_and_constant_features_fail_softly_to_it():
    rng = np.random.default_rng(11)
    rows, eval_rows = 120, 30
    features = np.zeros((rows, support.FEATURE_WIDTH))
    eval_features = np.zeros((eval_rows, support.FEATURE_WIDTH))
    target = rng.normal(size=rows)
    eval_target = rng.normal(size=eval_rows)
    result = support.behavior(features, target, _chronological(rows), 5,
                              eval_features, eval_target)
    assert result["selected"] == "mean"
    assert result["selected_penalty"] is None
    risks = [result["cv_mse"][arm] for arm in support.ARMS]
    assert max(risks) - min(risks) < 1e-15
    assert result["eval_mse"]["selected"] == result["eval_mse"]["mean"]
    equal = {arm: 1.0 for arm in support.ARMS}
    assert support._select_family(equal) == "mean"
    assert support._select_family({**equal, "mean": 2.0}) == "wheel_ar"
    assert support._select_family({"mean": 2.0, "wheel_ar": 1.0,
                                   "task": 1.0, "wheel_task": 1.0}) == "wheel_ar"


def test_behavior_binary_targets_are_clipped_linear_probabilities_with_brier_loss():
    rng = np.random.default_rng(17)
    rows, eval_rows = 140, 40
    features = rng.normal(size=(rows, support.FEATURE_WIDTH))
    eval_features = rng.normal(size=(eval_rows, support.FEATURE_WIDTH))
    latent = features[:, 16] + 0.5 * features[:, 17]
    target = (latent > np.median(latent)).astype(np.float64)
    eval_latent = eval_features[:, 16] + 0.5 * eval_features[:, 17]
    eval_target = (eval_latent > np.median(eval_latent)).astype(np.float64)
    eval_features[:, 16] = 1e6
    result = support.behavior(features, target, _chronological(rows), 5,
                              eval_features, eval_target, binary=True)
    assert result["selected"] in support.ARMS
    assert min(result["eval_mse"].values()) >= 0.0
    # Without clipping the extreme linear-probability row would dwarf 1.0.
    assert max(result["eval_mse"].values()) <= 1.0 + 1e-12
    assert result["eval_mse"]["wheel_task"] <= 1.0 + 1e-12
    with pytest.raises(ValueError):
        support.behavior(features, target + 0.5, _chronological(rows), 5,
                         eval_features, eval_target, binary=True)


def test_behavior_fails_closed_when_purged_fit_support_or_eval_rows_are_empty():
    rng = np.random.default_rng(19)
    features = rng.normal(size=(20, support.FEATURE_WIDTH))
    target = rng.normal(size=20)
    eval_features = rng.normal(size=(10, support.FEATURE_WIDTH))
    eval_target = rng.normal(size=10)
    with pytest.raises(ValueError):
        support.behavior(features, target, _chronological(20), 30, eval_features, eval_target)
    with pytest.raises(ValueError):
        support.behavior(features, target, _chronological(20), 5,
                         np.empty((0, support.FEATURE_WIDTH)), np.array([], dtype=np.float64))


def test_low_rank_columns_are_two_bins_by_two_regions_and_never_wrap():
    counts = np.arange(300 * 2, dtype=np.float64).reshape(300, 2)
    bins = np.array([2, 3, 38, 39, 40], dtype=np.int64)
    current, current_ok = support.low_rank_columns(counts, bins)
    assert current_ok.tolist() == [True] * 5
    np.testing.assert_allclose(current[0], [counts[0, 0], counts[0, 1], counts[1, 0], counts[1, 1]])

    shifted, shifted_ok = support.low_rank_columns(counts, bins, 37)
    assert shifted_ok.tolist() == [False, False, False, True, True]
    assert np.isnan(shifted[~shifted_ok]).all()
    np.testing.assert_allclose(shifted[3], [counts[0, 0], counts[0, 1], counts[1, 0], counts[1, 1]])
    np.testing.assert_allclose(shifted[4], [counts[1, 0], counts[1, 1], counts[2, 0], counts[2, 1]])
    direct, direct_ok = support.low_rank_columns(counts, bins - 37, 0)
    np.testing.assert_array_equal(shifted_ok, direct_ok)
    np.testing.assert_allclose(shifted[shifted_ok], direct[direct_ok])


def test_neural_current_signal_beats_zero_and_the_matched_shift_control():
    case = _neural_case(seed=5)
    result = support.neural(
        case["X"], case["y"], case["origins"], case["counts"], case["bins"], 5,
        behavior_X_eval=case["X_eval"], y_eval=case["y_eval"],
        counts_eval=case["counts_eval"], bins_eval=case["bins_eval"])
    assert result is not None
    assert result["selected"] == "ridge"
    assert result["selected_penalty"] in support.PENALTIES
    assert result["cv_mse"]["zero"] == result["cv_mse"]["behavior"]
    assert result["cv_mse"]["current"] < result["cv_mse"]["behavior"]
    assert result["cv_mse"]["current"] < result["cv_mse"]["shifted"]
    assert result["eval_mse"]["zero"] == result["eval_mse"]["behavior"]
    assert result["eval_mse"]["current"] < result["eval_mse"]["behavior"]
    assert result["eval_mse"]["current"] < result["eval_mse"]["shifted"]
    assert result["control"] == {"matched": True, "same_train_basis": True,
                                 "same_selected_penalty": True, "no_wraparound": True,
                                 "shift_s": 37}
    assert all(row["pca_dim"] == 2 for row in result["per_fold"])
    assert all(row["correction_penalty"] in support.PENALTIES for row in result["per_fold"])
    assert result["n_fit_used"] == len(case["X"])


def test_neural_selection_is_unchanged_by_evaluation_labels():
    case = _neural_case(seed=7)
    first = support.neural(
        case["X"], case["y"], case["origins"], case["counts"], case["bins"], 5,
        behavior_X_eval=case["X_eval"], y_eval=case["y_eval"],
        counts_eval=case["counts_eval"], bins_eval=case["bins_eval"])
    assert first is not None
    second = support.neural(
        case["X"], case["y"], case["origins"], case["counts"], case["bins"], 5,
        behavior_X_eval=case["X_eval"], y_eval=case["y_eval"] + 1e6,
        counts_eval=case["counts_eval"], bins_eval=case["bins_eval"])
    assert second is not None
    assert second["selected"] == first["selected"]
    assert second["selected_penalty"] == first["selected_penalty"]
    assert second["cv_mse"] == first["cv_mse"]
    assert second["per_fold"] == first["per_fold"]
    assert second["eval_mse"] != first["eval_mse"]


def test_neural_exact_zero_correction_is_an_identity_for_current_and_shifted():
    rng = np.random.default_rng(31)
    rows, eval_rows = 160, 40
    features = rng.normal(size=(rows, support.FEATURE_WIDTH))
    eval_features = rng.normal(size=(eval_rows, support.FEATURE_WIDTH))
    counts = 20.0 + rng.normal(size=(500, 2))
    bins = np.arange(100, 100 + rows, dtype=np.int64)
    eval_bins = np.arange(350, 350 + eval_rows, dtype=np.int64)
    # A constant target makes every behavior residual exactly zero, so the
    # zero correction ties every ridge candidate and must win without changing
    # either the current or shifted prediction.
    target = np.full(rows, 5.0)
    eval_target = np.full(eval_rows, 2.0)
    result = support.neural(features, target, _chronological(rows), counts, bins, 5,
                            binary=False)
    assert result is not None
    assert result["selected"] == "zero"
    assert result["selected_penalty"] is None
    assert result["eval_mse"] is None
    assert result["n_eval_used"] == 0
    assert result["correction_cv"]["selected_penalty"] is None
    assert result["cv_mse"]["current"] == result["cv_mse"]["zero"]
    assert result["cv_mse"]["shifted"] == result["cv_mse"]["zero"]
    assert result["cv_mse"]["zero"] == result["cv_mse"]["behavior"]
    assert all(row["correction"] == "zero" for row in result["per_fold"])

    with_eval = support.neural(features, target, _chronological(rows), counts, bins, 5,
                               behavior_X_eval=eval_features, y_eval=eval_target,
                               counts_eval=counts, bins_eval=eval_bins)
    assert with_eval is not None
    assert with_eval["selected"] == "zero"
    assert with_eval["eval_mse"]["current"] == with_eval["eval_mse"]["zero"]
    assert with_eval["eval_mse"]["shifted"] == with_eval["eval_mse"]["zero"]
    assert with_eval["eval_mse"]["zero"] == with_eval["eval_mse"]["behavior"]


def test_neural_returns_null_when_purged_fit_support_is_insufficient():
    rng = np.random.default_rng(23)
    rows = 20
    features = rng.normal(size=(rows, support.FEATURE_WIDTH))
    target = rng.normal(size=rows)
    counts = np.full((400, 2), 5.0)
    bins = np.arange(100, 100 + rows, dtype=np.int64)
    result = support.neural(features, target, _chronological(rows), counts, bins, 30)
    assert result is None


def test_neural_binary_path_scores_clipped_brier_with_the_zero_identity():
    case = _neural_case(seed=29)
    cut = np.median(case["y"])
    cut_eval = np.median(case["y_eval"])
    target = (case["y"] > cut).astype(np.float64)
    eval_target = (case["y_eval"] > cut_eval).astype(np.float64)
    result = support.neural(
        case["X"], target, case["origins"], case["counts"], case["bins"], 5,
        binary=True, behavior_X_eval=case["X_eval"], y_eval=eval_target,
        counts_eval=case["counts_eval"], bins_eval=case["bins_eval"])
    assert result is not None
    assert result["binary"] is True
    assert result["selected"] in {"zero", "ridge"}
    for mapping in (result["cv_mse"], result["eval_mse"]):
        assert all(0.0 <= value <= 1.0 for value in mapping.values())
        assert mapping["zero"] == mapping["behavior"]
        assert mapping["selected"] == mapping["current"]

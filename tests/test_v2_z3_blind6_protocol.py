"""Unit tests for Z3 pre-registered blind-6 confirmation protocol invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.zebrafish_v2_round import (
    z1_p_preprocessing_causality as z1p,
    z3_blind6_confirmation as z3,
)


def test_split_for_length_matches_pre_registered_3_1_2() -> None:
    s_long = z3.split_for_length(7560)
    assert s_long == {
        "n_frames": 7560,
        "train_end": 3780,
        "val_end": 5040,
        "eval_end": 7560,
        "n_windows": 16,
        "causality_cut": 5140,
    }
    s_short = z3.split_for_length(4800)
    assert s_short == {
        "n_frames": 4800,
        "train_end": 2400,
        "val_end": 3200,
        "eval_end": 4800,
        "n_windows": 10,
        "causality_cut": 3300,
    }
    with pytest.raises(ValueError):
        z3.split_for_length(3600)


def test_whole_row_nan_and_constant_roi_filtering_on_4800_frames() -> None:
    rng = np.random.default_rng(20261499)
    raw = rng.normal(loc=480.0, scale=12.0, size=(4800, 128)).astype(np.float32)
    # 32 whole-row NaN ROIs (matching short_trials mixed_rows == 0 layout)
    raw[:, :32] = np.nan
    # 8 constant rows
    raw[:, 32:40] = 500.0
    keep = z1p.filter_train_rois(raw, train_end=2400)
    assert keep.tolist() == list(range(40, 128))
    selected = raw[:, keep]
    assert np.all(np.isfinite(selected))


def test_exact_binomial_sign_test_p_values() -> None:
    assert math.isclose(z3.exact_sign_test_p(6, 6), 1.0 / 64.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(z3.exact_sign_test_p(5, 6), 7.0 / 64.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(z3.exact_sign_test_p(0, 6), 1.0, rel_tol=0.0, abs_tol=1e-12)
    with pytest.raises(ValueError):
        z3.exact_sign_test_p(7, 6)


def test_prefix_invariance_causality_on_4800_frame_split() -> None:
    rng = np.random.default_rng(20261488)
    raw = (450.0 + rng.normal(0.0, 5.0, size=(4800, 32))).astype(np.float64)
    report = z1p.verify_causality(raw, train_end=2400, cut=3300, dt_s=0.50)
    assert report["raw_slow_drift"]["strictly_causal"] is True
    assert report["raw_slow_drift"]["max_abs_diff_up_to_cut"] == 0.0
    assert report["causal_ewma"]["strictly_causal"] is True
    assert report["causal_ewma"]["max_abs_diff_up_to_cut"] == 0.0
    assert report["published_centered"]["strictly_causal"] is False
    assert report["published_centered"]["lookahead_frames"] > 0

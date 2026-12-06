from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c21_target_aware_opto_card as c21
import h6_c22_target_validation_audit as c22


def test_noself_masks_observed_and_frozen_forecast_self_and_nonself_directions() -> None:
    chart = SimpleNamespace(components=np.eye(3), eigenvalues=np.ones(3))
    p, d = c22._pca_maps(chart)
    np.testing.assert_allclose(p @ d, np.eye(3), atol=1e-12)
    standardized_y = np.zeros((3, 3), dtype=np.float64)
    standardized_y[1] = [5.0, 0.0, 0.0]
    standardized_y[2] = [0.0, 3.0, 4.0]
    true_self = c22._noself_true_delta(
        standardized_y=standardized_y, p=p, origin=0, target_frames=[1], kept_channel=0,
    )
    true_nonself = c22._noself_true_delta(
        standardized_y=standardized_y, p=p, origin=0, target_frames=[2], kept_channel=0,
    )
    np.testing.assert_array_equal(true_self, np.zeros((1, 3)))
    np.testing.assert_array_equal(true_nonself, [[0.0, 3.0, 4.0]])

    anchor_x = np.zeros((3, 3), dtype=np.float64)
    forecast = np.zeros((18,), dtype=np.float64)
    forecast.reshape(6, 3)[0] = [7.0, 0.0, 0.0]
    forecast.reshape(6, 3)[1] = [0.0, 6.0, 8.0]
    pred_self = c22._noself_forecast_delta(
        forecast_18d=forecast, anchor_x=anchor_x, origin=0, target_steps=[1], kept_channel=0, p=p, d=d,
    )
    pred_nonself = c22._noself_forecast_delta(
        forecast_18d=forecast, anchor_x=anchor_x, origin=0, target_steps=[2], kept_channel=0, p=p, d=d,
    )
    np.testing.assert_array_equal(pred_self, np.zeros((1, 3)))
    np.testing.assert_array_equal(pred_nonself, [[0.0, 6.0, 8.0]])

    changed_future_y = standardized_y.copy()
    changed_future_y[1:] = [[100.0, -50.0, 20.0], [-30.0, 40.0, 70.0]]
    pred_after_future_label_change = c22._noself_forecast_delta(
        forecast_18d=forecast, anchor_x=anchor_x, origin=0, target_steps=[2], kept_channel=0, p=p, d=d,
    )
    assert not np.array_equal(changed_future_y, standardized_y)
    np.testing.assert_array_equal(pred_after_future_label_change, pred_nonself)


def test_past_only_prediction_ignores_future_schedule_but_known_stream_changes() -> None:
    h_step, origin = 2, 10
    phi = np.zeros((40, 6, 3), dtype=np.float64)
    phi[origin + 2 * h_step : origin + 3 * h_step, 0, :] = [1.0, 0.0, 0.0]
    theta = np.zeros(12, dtype=np.float64)
    theta[0] = 2.0
    known = c21.predict_isotropic_pulse_kernel(
        phi_iso=phi, origins=np.asarray([origin]), theta=theta, H_step=h_step,
    )
    past = c21.predict_isotropic_pulse_kernel(
        phi_iso=phi, origins=np.asarray([origin]), theta=theta, H_step=h_step, past_only=True,
    )
    np.testing.assert_array_equal(known[0, 3:6], [2.0, 0.0, 0.0])
    np.testing.assert_array_equal(past[0], np.zeros(18))

    changed_future_y = np.full((40, 3), 1000.0)
    same_known = c21.predict_isotropic_pulse_kernel(
        phi_iso=phi, origins=np.asarray([origin]), theta=theta, H_step=h_step,
    )
    same_past = c21.predict_isotropic_pulse_kernel(
        phi_iso=phi, origins=np.asarray([origin]), theta=theta, H_step=h_step, past_only=True,
    )
    assert changed_future_y[origin + 2 * h_step, 0] != 0.0
    np.testing.assert_array_equal(same_known, known)
    np.testing.assert_array_equal(same_past, past)

    changed_phi = phi.copy()
    changed_phi[origin + 2 * h_step : origin + 3 * h_step, 0, :] = [3.0, 0.0, 0.0]
    known_after_schedule_change = c21.predict_isotropic_pulse_kernel(
        phi_iso=changed_phi, origins=np.asarray([origin]), theta=theta, H_step=h_step,
    )
    past_after_schedule_change = c21.predict_isotropic_pulse_kernel(
        phi_iso=changed_phi, origins=np.asarray([origin]), theta=theta, H_step=h_step, past_only=True,
    )
    assert not np.array_equal(known_after_schedule_change, known)
    np.testing.assert_array_equal(past_after_schedule_change, past)


def test_matched_direction_preserves_phase_and_loading_norm_without_identity() -> None:
    features = {
        10: np.asarray([1.0, 0.0, 0.0, 1.0]),
        11: np.asarray([1.1, 0.1, 0.1, 1.1]),
        12: np.asarray([0.9, -0.1, -0.1, 0.9]),
    }
    plan = c22._match_target_identity(
        features=features, prefix_counts={10: 0, 11: 0, 12: 0},
        total_counts={10: 1, 11: 1, 12: 1}, record_id="matched-test",
    )
    mapping = plan["mapping"]
    assert mapping
    assert all(target != partner for target, partner in mapping.items())
    assert len(set(mapping.values())) == len(mapping)
    assert {row["prefix_count_bin"] for row in plan["assignments"]} == {"0"}
    assert {row["schedule_frequency_bin"] for row in plan["assignments"]} == {"1"}
    assert [c22._prefix_count_bin(n) for n in (0, 1, 2, 4)] == ["0", "1", ">=2", ">=2"]

    p = np.zeros((3, 4), dtype=np.float64)
    p[:, 0] = [3.0, 0.0, 0.0]
    p[:, 1] = [0.0, 4.0, 0.0]
    p[:, 2] = [0.0, 0.0, 2.0]
    raw_to_kept = {10: 0, 11: 1, 12: 2, 13: 3}
    directions = c22._matched_directions(
        p=p, raw_to_kept=raw_to_kept, mapping={10: 11, 11: 10, 12: 13},
    )
    assert set(directions) == {10, 11}
    assert 12 not in directions  # zero-loading partner is not a common-support direction
    np.testing.assert_allclose(directions[10], [0.0, 3.0, 0.0])
    np.testing.assert_allclose(directions[11], [4.0, 0.0, 0.0])
    assert np.linalg.norm(directions[10]) == np.linalg.norm(p[:, 0])

    events = [
        {"valid_raw": True, "kept": True, "target": 10, "start": 4, "event_index": 0},
        {"valid_raw": True, "kept": True, "target": 12, "start": 7, "event_index": 1},
    ]
    phi = c22._build_phi_from_directions(n_frames=20, H_step=2, text_events=events, directions=directions)
    np.testing.assert_array_equal(phi[4, 0], directions[10])
    np.testing.assert_array_equal(phi[6, 1], directions[10])
    np.testing.assert_array_equal(phi[5, 1], np.zeros(3))
    np.testing.assert_array_equal(phi[7, 0], np.zeros(3))  # unmatched target 12 contributes no event direction


def test_sparse_cycle_equal_mse_averages_only_observed_cycles() -> None:
    target = np.zeros((3, 1), dtype=np.float64)
    prediction = np.asarray([[1.0], [2.0], [4.0]])
    cids = np.asarray([0, 0, 2], dtype=np.int64)
    actual = c22._cycle_equal_mse(
        target=target, prediction=prediction, cids=cids, cycle_range=[0, 1, 2],
    )
    assert actual == 9.25
    assert c22._cycle_equal_mse(
        target=np.empty((0, 1)), prediction=np.empty((0, 1)), cids=np.empty(0, dtype=np.int64), cycle_range=[0, 1, 2],
    ) is None

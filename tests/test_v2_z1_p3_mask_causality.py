"""Original-ROI perturbations through the real sparse recovery and ACK loop."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.zebrafish_v2_round import z1_p_preprocessing_causality as z1p
from experiments.zebrafish_v2_round.z1_p3_mask_causality import MaskCausalROIRecovery


CALIBRATION = 100.0 + np.random.default_rng(71).normal(0, 1, size=(192, 4))
RAW_WINDOW = (102.0 + np.random.default_rng(97).normal(0, 2, size=(9, 4))).astype(np.float32)
PLAN = np.array([[0, 1], [2, 3], [0, 2], [1, 3], [0, 2]])
RESTORE = len(RAW_WINDOW) - len(PLAN)
GAP = 2


@pytest.fixture(scope="module", params=("raw_slow_drift", "causal_ewma"))
def recovery(request: pytest.FixtureRequest) -> MaskCausalROIRecovery:
    return MaskCausalROIRecovery(CALIBRATION, request.param, rank=3, slow_rank=1)


@pytest.mark.parametrize("poison", [1e5, np.nan], ids=["finite", "nan"])
@pytest.mark.parametrize("missing", ["blackout", "unselected", "unacknowledged", "ack_cursor"])
def test_hidden_raw_cannot_change_receiver(recovery: MaskCausalROIRecovery, missing: str, poison: float) -> None:
    arrivals = np.ones(len(PLAN), dtype=bool)
    ack = missing == "ack_cursor"
    changed = RAW_WINDOW.copy()
    if missing == "blackout":
        changed[RESTORE - GAP:RESTORE] = poison
    elif missing == "unselected":
        changed[RESTORE, [2, 3]] = poison  # Channel 2 reappears on the next delivered command.
    else:
        arrivals[0] = False
        changed[RESTORE] = poison  # Channel 0 is issued here and delivered later.

    expected = recovery.replay(RAW_WINDOW, RAW_WINDOW, PLAN, gap=GAP, arrivals=arrivals, advance_on_ack=ack)
    observed = recovery.replay(changed, RAW_WINDOW, PLAN, gap=GAP, arrivals=arrivals, advance_on_ack=ack)
    np.testing.assert_array_equal(observed.commands, expected.commands)
    np.testing.assert_array_equal(observed.receiver_observations, expected.receiver_observations)
    np.testing.assert_array_equal(observed.receiver_mean, expected.receiver_mean)
    np.testing.assert_array_equal(observed.receiver_covariance, expected.receiver_covariance)
    np.testing.assert_array_equal(observed.reference_mean, expected.reference_mean)
    assert np.isfinite(observed.receiver_observations[arrivals]).all()
    if not arrivals[0]:
        assert np.isnan(observed.receiver_observations[0]).all()
        np.testing.assert_array_equal(observed.commands[1], PLAN[0] if ack else PLAN[1])


def test_delivered_value_changes_receiver_but_not_reference(recovery: MaskCausalROIRecovery) -> None:
    changed = RAW_WINDOW.copy()
    changed[RESTORE, PLAN[0, 0]] += 20.0
    expected = recovery.replay(RAW_WINDOW, RAW_WINDOW, PLAN, gap=GAP)
    observed = recovery.replay(changed, RAW_WINDOW, PLAN, gap=GAP)
    assert observed.receiver_observations[0, 0] != expected.receiver_observations[0, 0]
    assert not np.array_equal(observed.receiver_mean[0], expected.receiver_mean[0])
    np.testing.assert_array_equal(observed.reference_mean, expected.reference_mean)


def test_ewma_reacquisition_advances_only_on_deliveries() -> None:
    recovery = MaskCausalROIRecovery(CALIBRATION, "causal_ewma", rank=3, slow_rank=1)
    arrivals = np.array([True, True, False, True, True])
    replay = recovery.replay(RAW_WINDOW, RAW_WINDOW, PLAN, gap=GAP, arrivals=arrivals)

    # ROI 0 is read only at warm frames 0/1 and at the first/last recovery frame.
    # A dense EWMA on just those delivered samples must give the same ROI-0 values.
    delivered_0 = RAW_WINDOW[[0, 1, RESTORE, len(RAW_WINDOW) - 1], 0]
    series = np.r_[CALIBRATION[:, 0], delivered_0][:, None]
    expected = z1p.preprocess_arm(series, "causal_ewma", len(CALIBRATION))[:, 0]
    train = expected[:len(CALIBRATION)]
    expected_z = (expected[-2:] - train.mean()) / train.std()
    np.testing.assert_allclose(replay.receiver_observations[[0, -1], 0], expected_z, atol=1e-10, rtol=1e-10)


def test_same_uninterrupted_streams_have_identical_state(recovery: MaskCausalROIRecovery) -> None:
    replay = recovery.replay(RAW_WINDOW, RAW_WINDOW, PLAN, gap=0, advance_on_ack=True)
    np.testing.assert_array_equal(replay.receiver_mean, replay.reference_mean)
    np.testing.assert_array_equal(replay.commands, PLAN)

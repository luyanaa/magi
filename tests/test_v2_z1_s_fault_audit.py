"""Boundary tests for the development-only finite-path audit."""
from __future__ import annotations

import numpy as np

from experiments.zebrafish_v2_round import z1_p_preprocessing_causality as z1p, z1_x_budget_and_sync as zx
from experiments.zebrafish_v2_round.z1_p3_mask_causality import _ROIReader
from experiments.zebrafish_v2_round.z1_s_fault_audit import Initial, OU, _envelope, _operators, _replay


def test_stacked_task_envelope_counts_immediate_forcing_and_order() -> None:
    phis = np.array([[[0.5, 2.0], [0.0, 0.5]], [[0.5, 0.0], [2.0, 0.5]], np.eye(2)*0.4])
    readout = np.array([[0.0, 1.0]])
    dt = 0.5
    env = _envelope(phis, readout, dt, L=2)
    matrices = (phis[2] @ phis[1] @ phis[0], phis[2] @ phis[1], phis[2], np.eye(2))
    np.testing.assert_allclose(env.terminal, [np.linalg.norm(m, 2) for m in matrices])
    np.testing.assert_allclose(env.beta, max(np.linalg.norm(phis[1] @ phis[0], 2), np.linalg.norm(phis[2] @ phis[1], 2)))
    assert env.beta > 1.0  # Schur-stable steps do not certify a contracting block.
    np.testing.assert_allclose(env.energy[-1], np.sqrt(dt))
    expected = np.sqrt(dt)*np.vstack([readout, readout @ phis[1], readout @ phis[2] @ phis[1]])
    np.testing.assert_allclose(env.energy[1], np.linalg.norm(expected, 2))


def test_ack_uses_issued_packet_for_reference_and_never_reads_hidden_raw() -> None:
    model = OU(np.array([0.8]), np.array([[0.2]]), np.array([[1.0], [2.0]]), np.ones(2))
    plan = np.array([[0], [1], [0]])
    arrivals = np.array([False, True, True])
    clean = np.array([[2.0, 5.0], [3.0, 6.0], [4.0, 7.0]])
    hidden = np.array([[np.nan, np.nan], [3.0, np.nan], [np.nan, 7.0]])
    P = np.ones((1, 1))
    def initial(raw: np.ndarray) -> Initial:
        return Initial(np.zeros((1, 1)), P, (_ROIReader(raw, np.zeros(2), np.ones(2), None, 0.0),))
    operators = _operators(model, model, P, P, plan, arrivals, ack=True)
    np.testing.assert_array_equal(np.stack([p.cells for p in operators]), [[0], [0], [1]])
    design = z1p.RecoveryDesign(model.decay, model.noise, model.white, np.eye(1))
    legacy, used, _ = zx.walk_with_arrivals(design, model.decay, model.loading, np.ones(2), clean[None],
                                           np.zeros((2, 1, 1)), np.stack((P, P)), plan,
                                           arrivals=arrivals, advance_on_ack=True)
    np.testing.assert_array_equal(used, np.stack([p.cells for p in operators]))
    env = _envelope(np.stack([p.phi for p in operators]), np.eye(1), 0.5, 2)
    caps = dict(initial_difference=1.0, reference_innovation=10.0,
                delivered_preprocessing_difference=1.0, previous_reference_state=10.0)
    row = _replay(model, model, initial(hidden), initial(clean), operators, env, caps, False, 0, 0.5)
    np.testing.assert_allclose(row["root_mean_empirical_J"], np.sqrt(0.5*np.sum((legacy[0]-legacy[1])**2)))
    assert row["within_conditional_caps"] == 1
    assert row["prep_forcing_l2_max"] == row["model_forcing_l2_max"] == 0.0

    # A diagnostic path can be valid without belonging to a tighter conditional budget.
    row = _replay(model, model, initial(hidden), initial(clean), operators, env,
                  {**caps, "initial_difference": 0.0, "reference_innovation": 0.01}, False, 0, 0.5)
    assert row["within_conditional_caps"] == 0
    assert row["root_mean_empirical_J"] > row["conditional_root_J_bound"]

import copy
import json
from pathlib import Path

import numpy as np

from tools import p2_synthetic_shift_register as p2


def _protocol():
    return json.loads(Path(p2.DEFAULT_PROTOCOL).read_text(encoding="utf-8"))


def test_shift_register_moves_exact_recent_observation_blocks():
    shift, injection = p2._shift_register_matrices(observation_dimension=2, history_length=3)
    history = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    x_next = np.array([7.0, 8.0])

    updated = shift @ history + injection @ x_next

    assert np.array_equal(updated, np.array([7.0, 8.0, 1.0, 2.0, 3.0, 4.0]))


def test_learned_ridge_model_recovers_linear_new_observation_map():
    rng = np.random.default_rng(20261015)
    x = rng.normal(size=(500, 5))
    coefficient = rng.normal(size=(5, 2))
    target = x @ coefficient + np.array([1.5, -0.75])
    model = p2._fit_ridge(x[:400], target[:400], alpha=1e-8)

    prediction = p2._predict(model, x[400:])

    assert p2._risk(prediction, target[400:]) < 1e-10
    assert p2._risk(prediction, target[400:]) < p2._risk(
        np.broadcast_to(target[:400].mean(axis=0), target[400:].shape), target[400:]
    )


def test_generated_observation_path_obeys_shift_and_projection_identities():
    protocol = _protocol()
    p2._validate_protocol(protocol)
    process = protocol["synthetic_process"]
    shift, injection = p2._shift_register_matrices(
        process["observation_dimension"], process["history_length"]
    )
    projection = p2._projection(protocol)

    data = p2._generate_process(protocol, shift, injection, projection)

    assert data["history"].shape == (8000, 24)
    assert data["x_target"].shape == (8000, 3)
    assert data["z_current"].shape == (8000, 14)
    assert data["maximum_shift_error"] <= 1e-12
    assert data["maximum_projection_error"] <= 1e-12


def test_protocol_rejects_calibration_boundary_drift():
    protocol = _protocol()
    altered = copy.deepcopy(protocol)
    altered["temporal_design"]["calibration_transition_indices_half_open"][0] = 5999

    try:
        p2._validate_protocol(altered)
    except ValueError as error:
        assert "boundaries changed" in str(error)
    else:
        raise AssertionError("modified P2-C calibration boundary was accepted")

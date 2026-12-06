import json
from pathlib import Path

import numpy as np

from tools import p2_history_markov_null as p2


def test_target_decomposition_uses_common_origin_and_exact_future_taps():
    windows = np.zeros((15, p2.WIDTH, 1), dtype=np.float64)
    values = np.arange(len(windows), dtype=np.float64)
    windows[:, 0, 0] = 0.5 * values
    windows[:, -1, 0] = values + 2.0
    blocks = np.zeros((p2.WIDTH, 1, 1), dtype=np.float64)
    blocks[0, 0, 0] = 3.0
    blocks[-1, 0, 0] = 2.0
    z = np.einsum("ndc,dck->nk", windows, blocks)
    item = {"width_data": {p2.WIDTH: {
        "z": z, "windows": windows, "blocks": blocks,
    }}}

    origins, total, new, error = p2._targets(item, horizon=2, max_order=4)

    assert np.array_equal(origins, np.arange(4, 13))
    assert np.allclose(total[:, 0] - new[:, 0], 3.0 * windows[origins + 2, 0, 0])
    assert np.allclose(new[:, 0], 2.0 * windows[origins + 2, -1, 0])
    assert error == 0.0


def test_fitted_var1_and_simulator_preserve_affine_stable_dynamics():
    rng = np.random.default_rng(20261012)
    calcium = np.empty((2, 1200), dtype=np.float64)
    calcium[:, 0] = [1.0, -2.0]
    operator = np.array([[0.65, 0.1], [-0.05, 0.55]])
    for frame in range(1, calcium.shape[1]):
        calcium[:, frame] = operator @ calcium[:, frame - 1] + rng.normal(0.0, 0.03, 2)
    calcium += np.array([[4.0], [-3.0]])

    model = p2._fit_var1(calcium, ridge_scale=1e-6, stability_ceiling=0.999)
    simulated = p2._simulate_var1(model, frames=500, seed=17, burn_in=100)

    assert model["fit_transition_count"] == calcium.shape[1] - 1
    assert model["spectral_radius"] < 1.0
    assert np.allclose(simulated.mean(axis=1), model["mean"], atol=0.08)
    assert np.all(np.isfinite(simulated))
    summary = p2._var1_summary(model)
    decoded = json.loads(json.dumps(summary, allow_nan=False))
    assert decoded["mean"] == model["mean"].tolist()
    assert "operator" not in decoded
    assert "innovation_covariance" not in decoded


def test_frozen_protocol_rejects_horizon_drift():
    protocol = json.loads(Path(p2.DEFAULT_PROTOCOL).read_text(encoding="utf-8"))
    p2._validate_protocol(protocol)
    protocol["prediction_estimands"]["horizons"][0]["lag_frames"] += 1

    try:
        p2._validate_protocol(protocol)
    except ValueError as error:
        assert "horizon contract" in str(error)
    else:
        raise AssertionError("modified P2-B horizon was accepted")


def test_frozen_protocol_rejects_projection_digest_drift():
    protocol = json.loads(Path(p2.DEFAULT_PROTOCOL).read_text(encoding="utf-8"))
    for key in ("basis_archive_sha256", "projection_array_sha256"):
        altered = json.loads(json.dumps(protocol))
        altered["source_and_projection"][key] = "0" * 64
        try:
            p2._validate_protocol(altered)
        except ValueError as error:
            assert "projection contract" in str(error)
        else:
            raise AssertionError(f"modified {key} was accepted")

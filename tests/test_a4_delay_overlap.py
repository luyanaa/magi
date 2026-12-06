"""Regression tests for the development-only A4 delay-overlap diagnostics."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "a4_delay_overlap", ROOT / "tools" / "a4_delay_overlap.py"
)
_A4 = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_A4)


def test_projection_taps_and_component_split_follow_delay_major_order():
    transfer = _A4._load_transfer_module()
    rng = np.random.default_rng(4201)
    channels, width, dimension = 3, 7, 2
    names = tuple(f"N{i}" for i in range(channels))
    calcium = rng.normal(size=(channels, 32))
    projection = rng.normal(size=(width * channels, dimension))

    z, windows, blocks = _A4._project_width(
        transfer, calcium, names, projection, width
    )
    manual = windows.reshape(len(windows), -1) @ projection
    np.testing.assert_allclose(z, manual, rtol=1e-13, atol=1e-13)

    origins = np.arange(len(z) - width)
    known, new = _A4._components(windows, blocks, origins, 3)
    np.testing.assert_allclose(z[origins + 3], known + new, rtol=1e-13, atol=1e-13)
    known_at_full_width, new_at_full_width = _A4._components(
        windows, blocks, origins, width
    )
    np.testing.assert_array_equal(known_at_full_width, np.zeros_like(known_at_full_width))
    np.testing.assert_allclose(
        z[origins + width], new_at_full_width, rtol=1e-13, atol=1e-13
    )


def test_known_component_is_invariant_to_raw_frames_after_current_endpoint():
    transfer = _A4._load_transfer_module()
    rng = np.random.default_rng(4202)
    channels, width, dimension = 2, 8, 3
    names = ("A", "B")
    calcium = rng.normal(size=(channels, 40))
    projection = rng.normal(size=(width * channels, dimension))
    _, windows, blocks = _A4._project_width(
        transfer, calcium, names, projection, width
    )
    origin, horizon = 5, 3
    known, new = _A4._components(windows, blocks, np.asarray([origin]), horizon)

    changed = calcium.copy()
    current_endpoint = origin + width - 1
    changed[:, current_endpoint + 1:] += rng.normal(
        size=changed[:, current_endpoint + 1:].shape
    ) * 10.0
    _, changed_windows, changed_blocks = _A4._project_width(
        transfer, changed, names, projection, width
    )
    changed_known, changed_new = _A4._components(
        changed_windows, changed_blocks, np.asarray([origin]), horizon
    )

    np.testing.assert_allclose(known, changed_known, rtol=0.0, atol=1e-13)
    assert not np.allclose(new, changed_new)


def test_deterministic_shift_projection_drops_oldest_and_adds_zero():
    rng = np.random.default_rng(4203)
    channels, width, dimension = 2, 6, 3
    calcium = rng.normal(size=(channels, 27))
    projection = rng.normal(size=(width * channels, dimension))
    blocks = projection.reshape(width, channels, dimension)
    windows = _A4._window_view(calcium, width)

    shifted = np.concatenate(
        [windows[:, 1:, :], np.zeros((len(windows), 1, channels))], axis=1
    )
    expected = shifted.reshape(len(shifted), -1) @ projection
    actual = _A4._shifted_projection(windows, blocks)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_ridge_forecast_is_additive_for_known_and_new_targets():
    rng = np.random.default_rng(4204)
    x_train = rng.normal(size=(160, 9))
    x_test = rng.normal(size=(31, 9))
    known_train = rng.normal(size=(160, 4))
    new_train = rng.normal(size=(160, 4))
    known_test = rng.normal(size=(31, 4))
    new_test = rng.normal(size=(31, 4))
    alpha = 1e-2

    total, _ = _A4._ridge_predict(
        x_train, known_train + new_train, x_test, alpha
    )
    known, _ = _A4._ridge_predict(x_train, known_train, x_test, alpha)
    new, _ = _A4._ridge_predict(x_train, new_train, x_test, alpha)

    np.testing.assert_allclose(total, known + new, rtol=1e-11, atol=1e-11)
    errors_total = total - (known_test + new_test)
    errors_known = known - known_test
    errors_new = new - new_test
    risk_total = np.mean(np.sum(errors_total ** 2, axis=1))
    risk_decomposed = np.mean(
        np.sum(errors_known ** 2 + errors_new ** 2
               + 2.0 * errors_known * errors_new, axis=1)
    )
    np.testing.assert_allclose(risk_total, risk_decomposed, rtol=1e-12, atol=1e-12)
def test_control_knots_are_aligned_from_current_window_endpoint_to_target():
    transfer = _A4._load_transfer_module()
    z = np.arange(80, dtype=np.float64).reshape(40, 2)
    stimulus = np.arange(60, dtype=np.float64)
    origins = np.asarray([3, 6])
    width, horizon, history_depth = 5, 4, 2

    features, controls = _A4._design(
        z, stimulus, origins, horizon, history_depth, width, transfer
    )

    expected = np.stack([
        np.linspace(origin + width - 1, origin + width - 1 + horizon, 5)
        for origin in origins
    ])
    np.testing.assert_allclose(controls, expected, rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(features[:, :2], z[origins])
    np.testing.assert_array_equal(features[:, 2:6], np.stack([
        z[origins - 1], z[origins - 2]
    ], axis=1).reshape(len(origins), -1))
    np.testing.assert_allclose(features[:, -5:], expected, rtol=0.0, atol=1e-13)

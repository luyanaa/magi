import numpy as np

from tools.audit_c0v2_1b_generalization import (
    _common_phase_surrogate,
    _embed_blocks,
    _embed_physical,
    _evenly_spaced_indices,
    _frame_blocks,
    _physical_support_frames,
    _subspace_geometry,
    _training_segments,
)


def test_embargo_separates_training_raw_frames_from_heldout_support():
    fold = {"fold": 1, "start_frame": 20, "stop_frame": 40}
    segments = _training_segments(101, fold, embargo=3)

    assert segments == [[0, 17], [43, 101]]
    assert segments[0][1] <= fold["start_frame"] - 3
    assert segments[1][0] >= fold["stop_frame"] + 3

    blocks = _frame_blocks(segments, block_frames=8)
    assert all(block["stop_frame"] <= 17 or block["start_frame"] >= 43 for block in blocks)
    assert all(block["stop_frame"] - block["start_frame"] == 8 for block in blocks)


def test_evenly_spaced_block_selection_is_stable_and_includes_extremes():
    assert _evenly_spaced_indices(10, 3) == [0, 4, 9]
    assert _evenly_spaced_indices(7, 1) == [3]


def test_equalized_blocks_produce_exactly_width_plus_one_windows():
    width = 4
    values = np.arange(80, dtype=np.float64).reshape(40, 2)
    target_blocks = [
        {"start_frame": 0, "stop_frame": 2 * width},
        {"start_frame": 10, "stop_frame": 10 + 2 * width},
    ]
    source_blocks = [
        {"start_frame": 0, "stop_frame": 11},
        {"start_frame": 20, "stop_frame": 31},
    ]
    plan = {
        "width_frames": width,
        "alignment_mode": "physical_lag_grid",
        "source_subject": "6",
        "target_dt_s": 1.0,
        "source_dt_s": 0.5,
    }

    def fake_delayembed(batch, embedding_width, n_jobs):
        frames = batch[:, :, 0]
        windows = np.stack([
            frames[start:start + embedding_width]
            for start in range(frames.shape[0] - embedding_width + 1)
        ])
        return windows[:, :, :, None]

    target_embedding = _embed_blocks(values, target_blocks, plan, fake_delayembed)
    source_embedding = _embed_blocks(values, source_blocks, plan, fake_delayembed, source=True)

    assert target_embedding.shape == (2 * (width + 1), width, 2)
    assert source_embedding.shape == (2 * (width + 1), width, 2)


def test_physical_grid_uses_exact_target_lags_and_support_rounding():
    assert _physical_support_frames(30, 0.2426317083, 0.1751764483) == 42
    assert _physical_support_frames(120, 0.2426317083, 0.1751764483) == 166
    assert _physical_support_frames(30, 0.2, 0.2) == 30

    source_dt = 0.5
    values = (np.arange(20, dtype=np.float64) * source_dt)[:, None]
    embedded = _embed_physical(values, width=4, target_dt_s=1.0, source_dt_s=source_dt)

    assert embedded.shape == (14, 4, 1)
    np.testing.assert_allclose(embedded[0, :, 0], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(embedded[1, :, 0], [0.5, 1.5, 2.5, 3.5])


def test_subspace_geometry_returns_rank_length_spectrum_and_true_overlap():
    first = np.eye(4, dtype=np.float64)[:2].reshape(2, 2, 2)
    identical = first[[1, 0]]
    orthogonal = np.eye(4, dtype=np.float64)[2:].reshape(2, 2, 2)

    same = _subspace_geometry(first, identical)
    disjoint = _subspace_geometry(first, orthogonal)

    assert len(same["principal_angles_degrees"]) == 2
    np.testing.assert_allclose(same["mean_squared_cosine_overlap"], 1.0, atol=1e-12)
    np.testing.assert_allclose(disjoint["mean_squared_cosine_overlap"], 0.0, atol=1e-12)


def test_common_phase_null_preserves_every_channel_cross_periodogram():
    rng = np.random.default_rng(20261013)
    values = rng.normal(size=(127, 4))
    surrogate = _common_phase_surrogate(values, seed=13)
    original_spectrum = np.fft.rfft(values, axis=0)
    surrogate_spectrum = np.fft.rfft(surrogate, axis=0)
    original_cross = original_spectrum[:, :, None] * original_spectrum[:, None, :].conj()
    surrogate_cross = surrogate_spectrum[:, :, None] * surrogate_spectrum[:, None, :].conj()

    np.testing.assert_allclose(surrogate_cross, original_cross, rtol=1e-12, atol=1e-12)

import numpy as np

from tools.audit_c0v2_2_pooling import (
    _balanced_even_block_count,
    _common_channel_names,
    _embed_blocks,
    _pool_eligibility,
    _pooling_delta,
    _width_plan,
)


def test_joint_pool_channels_are_sorted_intersection_and_pass_both_gates():
    target = ["ASHL", "BAGL", "RIMR", "RMED"]
    source_a = ["BAGL", "ASHL", "RIMR"]
    source_b = ["RMED", "BAGL", "ASHL"]

    shared = _common_channel_names(target, source_a, source_b)
    eligible, coverage = _pool_eligibility(
        len(shared),
        len(target),
        minimum_shared_channels=3,
        minimum_target_coverage=0.75,
    )

    assert shared == ["ASHL", "BAGL"]
    assert coverage == 0.5
    assert eligible is False
    assert _pool_eligibility(3, 4, 3, 0.75) == (True, 0.75)


def test_matched_pool_budget_is_even_and_uses_same_total_windows():
    block_count = _balanced_even_block_count([9, 12, 7, 10, 8])
    width = 30
    windows_per_block = width + 1

    assert block_count == 6
    assert block_count % 2 == 0
    assert block_count == 2 * (block_count // 2)
    assert block_count * windows_per_block == (
        2 * (block_count // 2) * windows_per_block
    )


def test_width_plan_matches_all_four_arms_and_keeps_embargoed_training_blocks():
    records = {
        sample_id: {"sample_id": sample_id, "split": {"fit": [0, 500]}}
        for sample_id in ("2", "3", "5")
    }
    pool = {
        "pool_id": "target_2_sources_3_5",
        "target_sample_id": "2",
        "target_subject": "2",
        "source_a_sample_id": "3",
        "source_a_subject": "3",
        "source_b_sample_id": "5",
        "source_b_subject": "5",
        "channel_names": ["ASHL", "BAGL"],
        "target_dt_s": 0.2,
        "source_a_dt_s": 0.2,
        "source_b_dt_s": 0.2,
        "maximum_pairwise_relative_dt_difference": 0.0,
    }
    width = 4
    plan = _width_plan(pool, records, width, fold_count=5)
    q = plan["training_block_count_per_single_source_or_target_fit"]
    assert q >= 2 and q % 2 == 0
    assert plan["training_block_count_per_source_in_pooled_fit"] == q // 2
    assert plan["training_window_count_per_fit"] == q * (width + 1)
    assert len(plan["source_a_single_training_blocks"]) == q
    assert len(plan["source_a_pooled_training_blocks"]) == q // 2
    assert len(plan["source_b_pooled_training_blocks"]) == q // 2
    assert all(len(fold["target_training_blocks"]) == q for fold in plan["target_folds"])

    for fold in plan["target_folds"]:
        heldout_start, heldout_stop = fold["heldout_frame_range"]
        for block in fold["target_training_blocks"]:
            assert (
                block["stop_frame"] <= heldout_start - (width - 1)
                or block["start_frame"] >= heldout_stop + (width - 1)
            )

    def fake_delayembed(batch, embedding_width, n_jobs):
        frames = batch[:, :, 0]
        windows = np.stack(
            [
                frames[start : start + embedding_width]
                for start in range(frames.shape[0] - embedding_width + 1)
            ]
        )
        return windows[:, :, :, None]

    source_values = np.arange(1000, dtype=np.float64).reshape(500, 2)
    target_values = -source_values
    source_single = _embed_blocks(
        source_values, plan["source_a_single_training_blocks"], width, fake_delayembed
    )
    source_pool_a = _embed_blocks(
        source_values, plan["source_a_pooled_training_blocks"], width, fake_delayembed
    )
    source_pool_b = _embed_blocks(
        source_values, plan["source_b_pooled_training_blocks"], width, fake_delayembed
    )
    target_training = _embed_blocks(
        target_values, plan["target_folds"][0]["target_training_blocks"], width, fake_delayembed
    )

    assert source_single.shape[0] == plan["training_window_count_per_fit"]
    assert source_pool_a.shape[0] + source_pool_b.shape[0] == plan["training_window_count_per_fit"]
    assert target_training.shape[0] == plan["training_window_count_per_fit"]


def test_pooling_contrast_is_relative_to_the_average_single_source():
    np.testing.assert_allclose(_pooling_delta(0.7, 0.5, 0.6), 0.15)

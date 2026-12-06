from __future__ import annotations
import copy
import json
import numpy as np

from tools.audit_toyoshima_g3_c5_stability import (
    BENCHMARK_MODELS,
    SEEDS,
    _available_steps,
    _compare_metadata,
    _interval_ledger,
    _labels,
)


def test_right_edge_labels_do_not_cross_adjacent_intervals():
    labels = _labels(24, np.asarray([[0, 12], [12, 24]]), 1)
    assert labels[11] == 0
    assert labels[12] == 1
    assert _available_steps(8, labels, 2, None) == 1


def test_ledger_excludes_short_interval_and_uses_upper_median_start():
    metadata = {
        "trial_intervals": np.asarray([[0, 16], [16, 20]], dtype=np.int64),
        "dt_s": 1.0,
        "embed_width_frames": 1,
        "raw_start_frame": 100,
        "raw_end_frame": 120,
        "projected_row_count": 20,
    }
    ledger = _interval_ledger("synthetic", metadata, 2.0, "finite_h")
    assert ledger["common_rollout_steps"] == 4
    assert ledger["intervals"][0]["status"] == "eligible"
    assert ledger["intervals"][0]["selected_occurrence_start_index"] == 7
    assert ledger["intervals"][0]["selected_occurrence_start_raw_frame_split_local"] == 7
    assert ledger["intervals"][0]["selected_occurrence_start_raw_frame"] == 107
    assert ledger["intervals"][0]["raw_frame_bounds_split_local"] == [0, 16]
    assert ledger["intervals"][0]["raw_frame_bounds_source_recording"] == [100, 116]
    assert ledger["intervals"][1]["status"] == "excluded"
    assert ledger["intervals"][1]["reason"] == "insufficient_within_trial_test_sequence"


def test_c5_metadata_comparison_requires_complete_paired_benchmark_entries(tmp_path):
    sample = "toyoshima_salt__14"
    pair = {"trial_id": 0, "test_occurrence_start_index": 7}
    exclusion = {
        "trial_id": 1,
        "status": "insufficient_for_common_rollout_length",
        "max_available_rollout_steps": 1,
    }
    free_run = {
        "lag_frames": 2,
        "requested_rollout_steps": 10,
        "rollout_steps": 2,
        "acf_max_lag": 2,
        "trial_block_values": [pair],
        "excluded_trial_blocks": [exclusion],
    }
    subject = {"results": {}, "shared_generator_results": {}}
    for benchmark, models in BENCHMARK_MODELS.items():
        branch = "results" if benchmark == "finite_h" else "shared_generator_results"
        subject[branch] = {
            str(seed): {
                "2.0": {model: {"free_run": copy.deepcopy(free_run)} for model in models}
            }
            for seed in SEEDS
        }
    report = {"subjects": {sample: subject}}
    path = tmp_path / "per_subject_metrics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ledgers = [
        {
            "sample_id": sample,
            "benchmark": benchmark,
            "horizon_s": 2.0,
            "intervals": [
                {
                    "source_interval_position": 0,
                    "selected_occurrence_start_index": 7,
                    "eligible": True,
                    "lag_frames": 2,
                }
            ],
            "excluded_intervals": [
                {
                    "source_interval_position": 1,
                    "reason": "insufficient_for_common_rollout_length",
                    "max_available_rollout_steps": 1,
                }
            ],
            "common_rollout_steps": 2,
            "acf_max_lag": 2,
        }
        for benchmark in BENCHMARK_MODELS
    ]

    aligned = _compare_metadata(ledgers, path)

    assert aligned["expected_entry_count"] == 24
    assert aligned["observed_entry_count"] == 24
    assert aligned["all_metadata_fields_match"]
    entry = subject["results"]["42"]["2.0"]["M0_affine_gaussian"]["free_run"]
    entry["excluded_trial_blocks"][0]["status"] = "wrong_status"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    bad_status = _compare_metadata(ledgers, path)
    assert not bad_status["all_metadata_fields_match"]
    assert any(
        row["excluded_interval_status_and_available_length_match"] is False
        for row in bad_status["comparisons"]
    )
    entry["excluded_trial_blocks"][0]["status"] = exclusion["status"]
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    del subject["results"]["42"]["2.0"]["M0_affine_gaussian"]
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    incomplete = _compare_metadata(ledgers, path)

    assert not incomplete["all_metadata_fields_match"]
    assert incomplete["expected_entry_count"] - incomplete["observed_entry_count"] == 1
    assert any(row["trial_id_start_pairs_match"] is False for row in incomplete["comparisons"])

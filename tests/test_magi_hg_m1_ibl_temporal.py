"""Fixed-window spike counting and fully frozen single-session analysis."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.magi_hg_round import m0_ibl as m0, m1_ibl_regional_baseline as m1, m1_ibl_temporal as temporal
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def _planning_fixture():
    stats = [SimpleNamespace(min=0, max=10), SimpleNamespace(min=11, max=15), SimpleNamespace(min=16, max=20)]
    metadata = SimpleNamespace(schema=SimpleNamespace(to_arrow_schema=lambda: SimpleNamespace(get_field_index=lambda _: 0)),
                               row_group=lambda g: SimpleNamespace(column=lambda _: SimpleNamespace(statistics=stats[g])))
    groups = [{"times": (offset, offset+10), "samples": (offset+10, offset+16), "clusters": (offset+16, offset+19)}
              for offset in (100, 200, 300)]
    return SimpleNamespace(metadata=metadata, groups=groups, received=12)


def test_row_group_plan_respects_gaps_and_exclusive_window_end():
    view = _planning_fixture()
    cfg = {"row_groups_per_window": [[0], [2]], "sorted_projected_bytes": 50, "max_sorted_projected_bytes": 50}
    assert temporal._plan_groups(view, [[5,11], [16,20]], cfg) == [[0], [2]]
    with pytest.raises(IntakeError, match="bounded row-group plan"):
        temporal._plan_groups(view, [[5,12], [16,20]], cfg)
    with pytest.raises(IntakeError, match="recording support"):
        temporal._plan_groups(view, [[5,11], [16,21]], cfg)
    with pytest.raises(IntakeError, match="bounded row-group plan"):
        temporal._plan_groups(view, [[5,11], [16,20]], dict(cfg, max_sorted_projected_bytes=49))


def test_clipping_uses_fixed_panel_no_fit_or_boundary_leak():
    t = np.array([0.9,1.0,1.1,1.3,1.8,2.0,2.1,2.95,3.0,3.4,4.0])
    samples, clusters = np.arange(len(t)), np.array([4,4,3,1,1,3,1,8,3,8,4])
    groups = [(t[:6], samples[:6], clusters[:6]), (t[6:], samples[6:], clusters[6:])]
    x,s,u = temporal._clip_events(groups,1,3)
    np.testing.assert_array_equal(x,t[1:8]); np.testing.assert_array_equal(s,samples[1:8])
    # Cluster 4 stays in the first panel, despite no event in its second bin.
    np.testing.assert_array_equal(temporal._panel_counts(x,u,np.arange(1,4),[[3,4],[8]]), [[2,0],[1,1]])
    with pytest.raises(IntakeError, match="No sorted rows"):
        temporal._clip_events(groups,5,6)


def test_m0_ap_range_hashes_are_required_and_never_waived():
    old = {"purpose":"times", "row_group":1, "byte_range_half_open":[4,30], "sha256":"pin",
           "url":"https://test.invalid/spikes", "listed_etag":"tag"}
    unchanged = dict(old)
    novel_labels = dict(old,purpose="clusters",sha256="new")
    temporal._check_range_digests([unchanged,novel_labels],{("times",1):old})
    assert unchanged["matches_archived_m0_range"] and not novel_labels["matches_archived_m0_range"]
    with pytest.raises(IntakeError, match="identity mismatch"):
        temporal._check_range_digests([dict(old,sha256="different")],{("times",1):old})
    with pytest.raises(IntakeError, match="no prior M0 hash"):
        temporal._check_range_digests([dict(old,row_group=2)],{("times",1):old})


def test_behavior_coverage_cannot_be_replaced_by_activity_or_partial_trials():
    t = np.arange(30.)
    trials = dict(zip(m0.TRIAL_COLS, (t,t+0.9,t+0.1,t+0.8,np.ones_like(t))))
    vit = temporal._windows_cover_behavior(trials,t,t,[[2,10],[27,32]],3)
    assert vit == [{"complete_trials":8,"wheel_coverage_pass":True,"task_coverage_pass":True},
                   {"complete_trials":3,"wheel_coverage_pass":False,"task_coverage_pass":False}]


def test_m1_slow_fast_decision_requires_mean_and_temporal_recurrence():
    def diag(a,b,c):
        return {"deficits": {key:{"direction":True,"tail_and_direction":flag} for key,flag in zip(temporal.DEFICITS,[a,b,c])},
                "full_q_improves_both_short_leads":c}
    base = [diag(True,False,False), diag(True,True,False), diag(False,False,False)]
    assert not temporal._recurrence(base,2)["combined_slow_fast_comparison_warranted"]
    base[-1] = diag(False,True,False)
    decision = temporal._recurrence(base,2)
    assert decision["combined_slow_fast_comparison_warranted"]
    assert decision["deficits"]["th_acf1_negative"]["tail_windows"] == 2
    assert decision["deficits"]["th_low_band_low"]["direction_windows"] == 3
    assert not decision["deficits"]["th_low_band_low"]["replicates_in_this_session"]


def test_synthetic_holdout_changes_never_feed_back_into_frozen_generation():
    fit = np.array([[0.3,0.1],[0.2,0.35]])
    models = {"reference":m1.GaussianAR(fit, np.array([[1.,0.3],[0.3,1.]]))}
    settings = {"generation_draws":24,"generation_seed":11}
    diag = {"acf_lags_bins":[1,5,10],"psd_low_cutoff_hz":0.1,"envelope_quantiles":[.05,.5,.95]}
    blocks = np.random.default_rng(70).normal(size=(3,20,2)) + 10
    earlier = deepcopy(blocks)
    sim0, es0 = temporal._generation(blocks,np.array([10.,10.]),np.ones(2),models,diag,settings,1)
    blocks[1] += 20
    sim1, es1 = temporal._generation(blocks,np.array([10.,10.]),np.ones(2),models,diag,settings,1)
    assert sim0 == sim1 and es0[0] == es1[0] and es0[2] == es1[2]
    assert es1[1]["reference"] > es0[1]["reference"]
    np.testing.assert_array_equal(earlier[0],blocks[0])


def test_all_locked_windows_score_without_refitting_and_can_be_archived(monkeypatch):
    import json

    def fail_if_refit(*_args, **_kwargs):
        pytest.fail("Evaluation windows must never be passed to the fit routine")

    monkeypatch.setattr(m1, "_fit_models", fail_if_refit)
    cfg = m1._pinned_json(temporal.PROTOCOL, temporal.PROTOCOL_SHA256)
    original = m1._pinned_json(m1.PROTOCOL, m1.PROTOCOL_SHA256)
    a = [[0.2, 0.0], [0.0, 0.4]]
    fitted = {"fit_mean_hz_per_unit": [3.0, 4.0], "fit_scale_hz_per_unit": [1.0, 1.0],
              "fit_models_in_z": {name: {"a": a, "q": [[1.0, 0.15], [0.15, 1.0]]}
                                  for name in original["model"]["gaussian_arms"]}}
    rng = np.random.default_rng(770)
    result = {"windows": [{"session_s_half_open": window,
                           "panel_counts_by_bin": rng.poisson([130,160], size=(180,2)).tolist()}
                          for window in cfg["windows"]["session_axis_half_open_s"]]}
    temporal._evaluate(result, fitted, original, cfg)
    assert result["acceptance"]["engineering_pass"]
    assert result["recurrence"]["deficits"]["isocortex_mean_high"]["tail_windows"] == 3
    assert [b["forecast"]["origin_groups"]["secondary"]["last_origin_bin"] for b in result["windows"]] == [552,792,1032]
    assert json.loads(json.dumps(result, allow_nan=False))["recurrence"] == result["recurrence"]

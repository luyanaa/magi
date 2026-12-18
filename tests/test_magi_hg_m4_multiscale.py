import copy

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m3_ibl_short_assay as short
from experiments.magi_hg_round import m4_ibl_multiscale as run
from experiments.magi_hg_round import m4_ibl_multiscale_assay as assay
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def policy():
    return contract.pinned_json(run.PROTOCOL)


def test_smooth_gate_has_exact_boundaries_frozen_shape_and_zero_endpoint_slopes():
    assert assay.weight(0.0) == 1.0
    assert assay.weight(1.0) == 1.0
    assert assay.weight(2.0) == 0.84375
    assert assay.weight(3.0) == 0.5
    assert assay.weight(4.0) == 0.15625
    assert assay.weight(5.0) == 0.0
    assert assay.weight(6.0) == 0.0
    grid = np.linspace(0.0, 6.0, 601)
    values = assay.weight(grid)
    assert np.all(np.diff(values) <= 0.0)
    for boundary in (1.0, 5.0):
        eps = 1e-7
        left = (assay.weight(boundary) - assay.weight(boundary - eps)) / eps
        right = (assay.weight(boundary + eps) - assay.weight(boundary)) / eps
        assert abs(left - right) < 1e-4


def test_blend_is_bitwise_identity_at_both_locked_endpoints_and_validates_shapes():
    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    right = left + 5.0
    np.testing.assert_array_equal(assay.blend(left, right, 0.5), left)
    np.testing.assert_array_equal(assay.blend(left, right, 1.0), left)
    np.testing.assert_array_equal(assay.blend(left, right, 5.0), right)
    np.testing.assert_allclose(assay.blend(left, right, 3.0), 0.5 * left + 0.5 * right, atol=0.0)
    with pytest.raises(IntakeError, match="paired two-region"):
        assay.blend(left, right[:1], 3.0)
    with pytest.raises(IntakeError, match="nonnegative"):
        assay.blend(left, right, -1.0)


def test_descriptive_points_are_never_scored_and_the_one_second_head_is_declared_unavailable():
    cfg = policy()["assay"]
    table = assay.descriptive_table(cfg)
    assert [row["horizon_s"] for row in table] == cfg["gate"]["descriptive_horizons_s"]
    assert all(not row["scored"] for row in table)
    assert table[0]["horizon_s"] == 1.0 and table[0]["weight"] == 1.0
    assert all(row["weight"] == assay.weight(row["horizon_s"]) for row in table)
    assert cfg["gate"]["one_second"].startswith("The original M3 250 ms arm")
    assert "not scored" in cfg["gate"]["one_second"]


def synthetic_phases(seed=301, events=13000):
    rng = np.random.default_rng(seed)
    spans = [[5, 185], [245, 425], [425, 605]]
    panel = [list(range(25, 45)), list(range(20))]
    ids = sum(panel, [])
    phases = []
    for a, b in spans:
        times = np.sort(rng.uniform(a, b, events))
        clusters = rng.choice(ids, times.size).astype(np.uint16)
        phases.append({"times": times, "clusters": clusters, "span": [a, b]})
    return phases, panel


def test_gated_endpoints_reproduce_both_locked_arms_and_the_interior_is_descriptive():
    cfg = policy()
    phases, panel = synthetic_phases()
    result = assay.evaluate(phases, panel, cfg["assay"])
    baseline = short.evaluate(phases, panel, cfg["assay"])
    assert result["paired_eval_origins"] == 151
    assert result["gate"]["endpoints"]["500"]["exact_250ms_identity"]
    assert result["gate"]["endpoints"]["500"]["max_abs_difference_from_250ms"] == 0.0
    assert result["gate"]["endpoints"]["500"]["weight"] == 1.0
    assert result["gate"]["endpoints"]["5000"]["exact_1s_identity"]
    assert result["gate"]["endpoints"]["5000"]["max_abs_difference_from_1s"] == 0.0
    assert result["gate"]["endpoints"]["5000"]["weight"] == 0.0
    for horizon in ("500", "5000"):
        for arm in ("1000", "250"):
            assert result["arms"][horizon][arm]["matched_mse_hz2"] == pytest.approx(
                baseline["arms"][arm][horizon]["matched_mse_hz2"], abs=1e-12)
    assert result["gate"]["one_second"]["status"] == "not_scored"
    assert all(not row["scored"] for row in result["gate"]["descriptive"])
    assert all(check["actual_events_held_out"] > 0
               and all(value == 0.0 for value in check["prefix_max_abs_difference"].values())
               and all(value > 0.0 for value in check["past_event_positive_control_max_abs_difference"].values())
               for check in result["causal_prefix"])


def synthetic_row(index, gate_500, mse_1000_500, gate_5000, mse_1000_5000, identity=True):
    return {
        "subject": f"mouse-{index}", "engineering_pass": True,
        "assay": {
            "arms": {
                "500": {"1000": {"matched_mse_hz2": mse_1000_500},
                        "250": {"matched_mse_hz2": gate_500},
                        "gate": {"matched_mse_hz2": gate_500}},
                "5000": {"1000": {"matched_mse_hz2": mse_1000_5000},
                         "250": {"matched_mse_hz2": mse_1000_5000 + 1.0},
                         "gate": {"matched_mse_hz2": gate_5000}},
            },
            "gate": {"endpoints": {"5000": {"exact_1s_identity": identity,
                                            "max_abs_difference_from_1s": 0.0 if identity else 1e-12}}},
        },
    }


def test_primary_gate_requires_five_strict_wins_two_percent_and_the_exact_guard_identity():
    cfg = policy()
    rows = [synthetic_row(i, 90.0 if i < 5 else 101.0, 100.0, 100.0, 100.0) for i in range(6)]
    result = assay.verdict(rows, cfg, True)
    assert result["primary_multiscale_supported"]
    assert result["technical_5s_guard_identity_verified"]
    assert result["endpoints"]["500"]["descriptive_one_sided_sign_p"] == .109375
    assert result["decision"] == "multiscale_short_repeat_supported_keep_1s_at_5s"
    four_wins = [synthetic_row(i, 90.0 if i < 4 else 101.0, 100.0, 100.0, 100.0) for i in range(6)]
    assert not assay.verdict(four_wins, cfg, True)["primary_multiscale_supported"]
    assert not assay.verdict(rows, cfg, False)["primary_multiscale_supported"]
    assert assay.verdict(rows, cfg, False)["decision"] == "incomplete_no_replication_claim"
    thin = [synthetic_row(i, 99.0, 100.0, 100.0, 100.0) for i in range(6)]
    assert not assay.verdict(thin, cfg, True)["primary_multiscale_supported"]
    broken = [synthetic_row(i, 90.0, 100.0, 100.0, 100.0, identity=False) for i in range(6)]
    result = assay.verdict(broken, cfg, True)
    assert not result["primary_multiscale_supported"]
    assert result["decision"] == "engineering_invariant_failed"


def test_exclusion_table_is_grounded_and_a_prior_candidate_cannot_enter_the_pool():
    cfg = policy()
    _, exposure = run.materials(cfg)
    assert len(exposure["subject"]) == 18
    assert not ({row["subject"] for row in cfg["candidates_in_order"]} & set(exposure["subject"]))
    changed = copy.deepcopy(cfg)
    changed["candidates_in_order"][0] = {**changed["candidates_in_order"][0],
                                         "subject": changed["excluded_identities"][0]["subject"]}
    with pytest.raises(IntakeError, match="previously used"):
        run.materials(changed)
    changed = copy.deepcopy(cfg)
    changed["excluded_identities"].pop()
    with pytest.raises(IntakeError, match="exclusion table"):
        run.materials(changed)


def test_incomplete_split_writes_an_unscored_result_without_signal_access(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "version", lambda package: "test")
    cfg = policy()
    base, exposure = run.materials(cfg)
    split = {"schema": run.SPLIT, "protocol": run.PROTOCOL, "runner_sha256": run.runner_pins(),
             "excluded_identities": exposure, "screened": [], "subjects": [],
             "admission_complete": False, "event_rows_opened": 0,
             "transport": {"GETs": 0, "bytes": 0, "opens": [], "objects": []},
             "registry": {"GETs": 0}}
    pin = {"path": "synthetic-split", "sha256": "0" * 64, "commit": "0" * 40}
    result = run.score(cfg, base, tmp_path, split, pin, exposure)
    assert result["status"] == "unscored" and not result["scored"]
    assert result["animals"] == []
    assert result["acceptance"]["decision"] == "incomplete_no_replication_claim"
    assert result["blocking"]["event_rows_opened"] == 0

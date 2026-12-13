"""Preregistered constraints and synthetic edge cases for Z-Pool scaling."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.magi_hg_round import z_pool_scaling as runner
from experiments.magi_hg_round import z_pool_scaling_model as model


def _protocol() -> dict:
    return runner.read_protocol()


def _names_sha(names: list[str]) -> str:
    return sha256(json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _mini_protocol() -> tuple[dict, dict, list[int], list[int]]:
    """A small but structurally complete protocol for runtime unit tests."""
    p = deepcopy(_protocol())
    fish = [f"fish{i}" for i in range(1, 7)]
    ids = list(range(9))
    names = [f"r{i}" for i in ids]
    anchors = [i for i in ids if i % 3 != 2]
    held = [i for i in ids if i % 3 == 2]
    p["fish"] = fish
    p["panel"] = {
        "region_ids": ids, "anchor_ids": anchors, "heldout_ids": held,
        "region_count": len(ids), "anchor_count": len(anchors),
        "heldout_count": len(held), "region_names_sha256": _names_sha(names),
    }
    p["clock"].update({
        "scaling_prefix_s": [0, 12], "local_budgets_s": [12, 20, 30],
        "target_spontaneous_s": [120, 180], "target_transferred_s": [180, 240],
        "horizons_s": [4, 8],
    })
    p["model"]["pooled_centering_prefix_s"] = [0, 100]
    p["budget"] = {
        "total_donor_seconds": 60, "draws": 5, "draw_seed": 20261216,
        "allocations": [
            {"label": "d1", "arm": "pooled_d1", "donors": 1, "prefix_s": 60},
            {"label": "d2", "arm": "pooled_d2", "donors": 2, "prefix_s": 30},
            {"label": "d4", "arm": "pooled_d4", "donors": 4, "prefix_s": 15},
        ],
    }
    eq_allocations = []
    for k, pairs in ((1, [30]), (2, [15, 15]), (4, [8, 8, 7, 7])):
        eq_allocations.append({
            "label": f"eq30_d{k}", "arm": f"pooled_eq30_d{k}", "donors": k,
            "pairs_per_donor": pairs, "prefix_s_per_donor": [v+8 for v in pairs],
            "total_pairs": 30,
        })
    p["equal_pair_sensitivity"] = {
        "enabled": True, "horizon_s": 8, "total_pairs_per_draw": 30,
        "allocations": eq_allocations,
        "pair_allocation_rule": "test", "rule": "test",
    }
    p["evaluation"]["primary"] = {
        "condition": "spontaneous", "horizon_s": 8,
        "comparisons": [
            {"id": "pooled_d4_vs_pooled_d1", "candidate": "pooled_d4", "reference": "pooled_d1"},
            {"id": "hier_d4_local30_vs_pooled_d4", "candidate": "hier_d4_local30",
             "reference": "pooled_d4"},
            {"id": "hier_d4_local30_vs_local30", "candidate": "hier_d4_local30",
             "reference": "local30"},
        ],
        "equal_pair_comparison": ["pooled_eq30_d4", "pooled_eq30_d1"],
        "rule": "test",
    }
    p["evaluation"]["pair_families"] = [
        {"id": "pooled_budget", "pairs": [
            ["pooled_d2", "pooled_d1"], ["pooled_d4", "pooled_d1"], ["pooled_d4", "pooled_d2"]]},
        {"id": "hier_vs_pooled", "pairs": [
            [f"hier_d{k}_local{b}", f"pooled_d{k}"] for k in (1, 2, 4) for b in (12, 20, 30)]},
        {"id": "hier_vs_local", "pairs": [
            [f"hier_d{k}_local{b}", f"local{b}"] for k in (1, 2, 4) for b in (12, 20, 30)]},
        {"id": "pooled_vs_local30", "pairs": [
            [f"pooled_d{k}", "local30"] for k in (1, 2, 4)]},
        {"id": "local_vs_persistence", "pairs": [
            [f"local{b}", "persistence"] for b in (12, 20, 30)]},
        {"id": "pooled_vs_persistence", "pairs": [
            ["pooled_d1", "persistence"], ["pooled_d4", "persistence"]]},
        {"id": "equal_pair_budget", "pairs": [
            ["pooled_eq30_d2", "pooled_eq30_d1"],
            ["pooled_eq30_d4", "pooled_eq30_d1"],
            ["pooled_eq30_d4", "pooled_eq30_d2"]]},
    ]
    p["acceptance"].update({"required_fish": 6, "required_donors": 5, "required_draws": 5,
                            "required_local_budgets_s": [12, 20, 30],
                            "required_allocations": ["d1", "d2", "d4"]})
    return p, {"region_ids": ids, "names": names}, anchors, held


def _mini_records(fish: list[str], regions: int = 9, n: int = 300) -> dict:
    rng = np.random.default_rng(909)
    records = {}
    for name in fish:
        x = np.zeros((n, regions))
        for t in range(1, n):
            x[t] = 0.72*x[t-1]+rng.normal(scale=0.6, size=regions)
        y = x @ (rng.normal(size=(regions, regions))*0.15)+rng.normal(scale=0.25, size=(n, regions))
        records[name] = SimpleNamespace(context_target=x, probe_target=y)
    return records


def test_protocol_is_frozen_complete_and_prespecifies_the_primary():
    protocol = _protocol()
    raw = (runner.ROOT/runner.PROTOCOL_PATH).read_bytes()
    assert sha256(raw).hexdigest() == runner.PROTOCOL_SHA256
    assert protocol["promotion"] == "none" and protocol["scored"] is False
    assert protocol["blind_6"] is False and protocol["nl3"] is False
    assert protocol["data"]["dataset_doi"] == "10.5683/SP3/IIVGOB"
    assert protocol["data"]["version"] == "1.1"
    assert protocol["panel"]["region_count"] == 57
    assert (protocol["panel"]["anchor_count"], protocol["panel"]["heldout_count"]) == (38, 19)
    assert len(protocol["fish"]) == 22
    assert protocol["clock"]["horizons_s"] == [5, 10, 15]
    assert protocol["clock"]["local_budgets_s"] == [60, 120, 180]
    assert protocol["clock"]["scaling_prefix_s"] == [0, 60]
    assert protocol["model"]["pooled_centering_prefix_s"] == [0, 180]
    allocations = [(int(a["donors"]), int(a["prefix_s"]))
                   for a in protocol["budget"]["allocations"]]
    assert allocations == [(1, 600), (2, 300), (4, 150), (10, 60)]
    assert protocol["budget"]["draws"] == 21
    assert protocol["budget"]["draw_seed"] == 20261216
    assert protocol["equal_pair_sensitivity"]["total_pairs_per_draw"] == 450
    assert protocol["equal_pair_sensitivity"]["horizon_s"] == 15
    primary = protocol["evaluation"]["primary"]
    ids = {row["id"] for row in primary["comparisons"]}
    assert ids == {"pooled_d10_vs_pooled_d1", "hier_d10_local180_vs_pooled_d10",
                   "hier_d10_local180_vs_local180"}
    assert primary["equal_pair_comparison"] == ["pooled_eq450_d10", "pooled_eq450_d1"]
    assert protocol["evaluation"]["no_p_values"] is True
    assert protocol["evaluation"]["no_promotion"] is True
    assert "not a per-fish photodiode, verified stimulus" in protocol["clock"]["conditions_note"]
    assert model.synthetic_validation(protocol)["all_pass"] is True


def test_parent_pins_match_the_bytes_on_disk():
    protocol = _protocol()
    for key in ("zmap_protocol", "zmap_results"):
        pin = protocol["parents"][key]
        assert sha256((runner.ROOT/pin["path"]).read_bytes()).hexdigest() == pin["sha256"]


def test_draws_are_nested_balanced_and_never_contain_the_target():
    protocol = _protocol()
    target = "fish1"
    order = model.donor_order(protocol["fish"], target, protocol["budget"]["draw_seed"])
    assert len(order) == 21 and target not in order
    other = model.donor_order(protocol["fish"], "fish2", protocol["budget"]["draw_seed"])
    assert [name for name in order if name != "fish2"] == [
        name for name in other if name != target]
    draws = int(protocol["budget"]["draws"])
    windows_by_k = {}
    for spec in model.allocation_specs(protocol):
        windows = model.draw_windows(order, spec["donors"], draws)
        windows_by_k[spec["donors"]] = windows
        assert len(windows) == draws
        assert len({tuple(w) for w in windows}) == draws
        counts = {donor: 0 for donor in order}
        for window in windows:
            assert target not in window and len(set(window)) == len(window)
            for donor in window:
                counts[donor] += 1
        assert set(counts.values()) == {spec["donors"]}
    for r in range(draws):
        prior: set[str] = set()
        for k in sorted(windows_by_k):
            current = set(windows_by_k[k][r])
            assert prior <= current
            prior = current


def test_equal_pair_sensitivity_spends_exactly_450_pairs():
    protocol = _protocol()
    order = model.donor_order(protocol["fish"], "fish1", protocol["budget"]["draw_seed"])
    specs = model.equal_pair_specs(protocol, order, 15)
    assert [spec["arm"] for spec in specs] == [f"pooled_eq450_d{k}" for k in (1, 2, 4, 10)]
    for spec in specs:
        assert spec["total_pairs"] == 450
        assert sum(spec["pairs"]) == 450
        assert all(prefix == pair+15 for prefix, pair in zip(spec["prefix_s"], spec["pairs"],
                                                            strict=True))
    four = next(spec for spec in specs if spec["donors"] == 4)
    assert sorted(four["pairs"]) == [112, 112, 113, 113]
    ten = next(spec for spec in specs if spec["donors"] == 10)
    assert ten["pairs"] == (45,)*10 and ten["prefix_s"] == (60,)*10
    assert model.equal_pair_specs(protocol, order, 10) == []
    tampered = deepcopy(protocol)
    tampered["equal_pair_sensitivity"]["allocations"][2]["pairs_per_donor"] = [100, 100, 125, 125]
    with pytest.raises(ValueError):
        model.equal_pair_specs(tampered, order, 15)


def test_prefix_rows_are_half_open_at_the_horizon_boundary():
    t = model.origins([0, 60], 1000, 15, 1)
    np.testing.assert_array_equal(t, np.arange(45))
    assert int((t+15).max()) == 59 and int((t+15).min()) == 15
    assert len(model.origins([0, 60], 1000, 15, 5)) == 9
    assert len(model.origins([0, 60], 1000, 5, 5)) == 11
    assert len(model.origins([0, 20], 1000, 20, 1)) == 0
    with pytest.raises(ValueError):
        model.origins([0, 10], 1000, 5, 0)


def test_scaling_and_prediction_centers_never_read_past_their_prefix():
    protocol, panel, _, _ = _mini_protocol()
    records = _mini_records(protocol["fish"])
    view = model.standardize(records["fish1"], "fish1", 12)
    panel = {"region_ids": panel["region_ids"], "names": panel["names"]}
    anchors, held = model.split_indices(panel, protocol)
    center_before = model.center_pairs(view, [0, 12], 8, anchors, held)
    short_before = model.fit([model.pair_block(view, [0, 12], 8, anchors, held)], 0.01)

    changed = deepcopy(records["fish1"])
    changed.context_target[12:] += 9.0
    changed.probe_target[12:] -= 7.0
    changed = model.standardize(changed, "fish1", 12)
    np.testing.assert_array_equal(view.context[:12], changed.context[:12])
    np.testing.assert_array_equal(view.probe[:12], changed.probe[:12])
    center_after = model.center_pairs(changed, [0, 12], 8, anchors, held)
    np.testing.assert_array_equal(center_before[0], center_after[0])
    np.testing.assert_array_equal(center_before[1], center_after[1])
    short_after = model.fit([model.pair_block(changed, [0, 12], 8, anchors, held)], 0.01)
    np.testing.assert_array_equal(short_before, short_after)
    long_after = model.fit([model.pair_block(changed, [0, 20], 8, anchors, held)], 0.01)
    assert not np.array_equal(short_before, long_after)

    # A longer local budget may use its own prefix, and the pooled arm may use only
    # its preregistered [0,100) target-prefix centers, never the later test period.
    center20_before = model.center_pairs(view, [0, 20], 8, anchors, held)
    center20_after = model.center_pairs(changed, [0, 20], 8, anchors, held)
    assert not np.array_equal(center20_before[1], center20_after[1])
    pooled_prefix = int(protocol["model"]["pooled_centering_prefix_s"][1])
    pooled_before = model.center_pairs(view, [0, pooled_prefix], 8, anchors, held)
    farther = deepcopy(records["fish1"])
    farther.context_target[pooled_prefix:] *= 4.0
    farther.probe_target[pooled_prefix:] *= 4.0
    farther = model.standardize(farther, "fish1", 12)
    pooled_after = model.center_pairs(farther, [0, pooled_prefix], 8, anchors, held)
    np.testing.assert_array_equal(pooled_before[0], pooled_after[0])
    np.testing.assert_array_equal(pooled_before[1], pooled_after[1])


def test_hierarchical_delta_is_zero_on_the_pooled_map_and_shrinks_target_signal():
    rng = np.random.default_rng(71)
    B = rng.normal(size=(6, 3))*0.3
    x = rng.normal(size=(90, 6))
    y = x @ B
    adapted, delta = model.adapt(B, [(x, y)], 0.01)
    np.testing.assert_allclose(adapted, B, atol=1e-12)
    np.testing.assert_allclose(delta, 0.0, atol=1e-12)

    E = rng.normal(size=(6, 3))*0.2
    _, shrunk = model.adapt(B, [(x, x @ (B+E))], 0.01)
    assert np.linalg.norm(shrunk) > 0
    assert np.linalg.norm(shrunk) < np.linalg.norm(E)


def test_target_is_never_a_donor_and_only_the_delta_responds_to_its_prefix():
    protocol, panel, _, _ = _mini_protocol()
    records = _mini_records(protocol["fish"])
    views = {name: model.standardize(records[name], name, 12) for name in protocol["fish"]}
    target = "fish1"
    order = model.donor_order(protocol["fish"], target, protocol["budget"]["draw_seed"])
    anchors, held = model.split_indices(panel, protocol)
    spec = model.main_draws(protocol, order, 8)[2]
    assert all(target not in window for window in spec["windows"])
    donors = spec["windows"][0]
    parts = [model.pair_block(views[name], [0, spec["prefix_s"][0]], 8, anchors, held)
             for name in donors]
    base = model.fit(parts, 0.01)
    target_part = model.pair_block(views[target], [0, 30], 8, anchors, held)
    adapted_before, _ = model.adapt(base, [target_part], 0.01)
    changed = {name: view for name, view in views.items()}
    changed[target] = model.FishView(target, views[target].context+3.0,
                                     views[target].probe-2.5, views[target].n)
    changed_part = model.pair_block(changed[target], [0, 30], 8, anchors, held)
    base_after = model.fit([model.pair_block(changed[name], [0, spec["prefix_s"][0]], 8,
                                             anchors, held) for name in donors], 0.01)
    np.testing.assert_array_equal(base, base_after)
    adapted_after, _ = model.adapt(base, [changed_part], 0.01)
    assert not np.array_equal(adapted_before, adapted_after)


def test_draw_losses_are_averaged_and_predictions_are_not():
    combined = model.aggregate_draws([1.0, 3.0], [1.0, 9.0])
    assert combined["n_draws"] == 2
    assert combined["mean_rmse"] == 2.0
    assert combined["mean_mse"] == 5.0
    assert combined["sd_rmse"] == 1.0
    assert (combined["min_rmse"], combined["max_rmse"]) == (1.0, 3.0)
    truth = np.array([0.0, 2.0])
    pred_a, pred_b = np.array([1.0, 1.0]), np.array([-1.0, 3.0])
    loss = [model.score_prediction(pred, truth)[1] for pred in (pred_a, pred_b)]
    mean_loss = model.aggregate_draws(loss)["mean_rmse"]
    mean_prediction_loss = model.score_prediction((pred_a+pred_b)/2, truth)[1]
    assert mean_loss == 1.0 and mean_prediction_loss == 0.0


def test_panel_split_requires_the_frozen_ids_and_name_digest():
    protocol, panel, anchors, held = _mini_protocol()
    got_anchor, got_held = model.split_indices(panel, protocol)
    np.testing.assert_array_equal(got_anchor, np.asarray(anchors))
    np.testing.assert_array_equal(got_held, np.asarray(held))
    assert not (set(got_anchor.tolist()) & set(got_held.tolist()))
    tampered = deepcopy(panel)
    tampered["region_ids"][-1] += 1
    with pytest.raises(ValueError):
        model.split_indices(tampered, protocol)
    tampered = deepcopy(panel)
    tampered["names"][0] = "wrong"
    with pytest.raises(ValueError):
        model.split_indices(tampered, protocol)


def test_end_to_end_synthetic_cohort_reports_pairs_and_primary():
    protocol, panel, _, _ = _mini_protocol()
    records = _mini_records(protocol["fish"])
    analysis = model.run_analysis(records, panel, protocol)
    assert analysis["fold_admission"]["complete"] is True
    assert analysis["fold_admission"]["imputation"] is False
    assert analysis["fold_admission"]["scored_fish"] == 6
    row = analysis["rows"]["fish1"]["conditions"]["spontaneous"]["horizons"]["8"]
    assert row["n_origins"] == 11
    arms = row["arms"]
    for arm in ("local12", "local20", "local30", "pooled_d1", "pooled_d2", "pooled_d4",
                "hier_d4_local30", "pooled_eq30_d4", "persistence"):
        assert arm in arms
        assert arms[arm]["n_draws"] >= 1
        assert np.isfinite(arms[arm]["mean_rmse"])
        assert arms[arm]["min_rmse"] <= arms[arm]["mean_rmse"] <= arms[arm]["max_rmse"]
    assert arms["pooled_d1"]["training"]["total_pairs"] == 60-8
    assert arms["pooled_d2"]["training"]["total_pairs"] == 2*(30-8)
    assert arms["pooled_d4"]["training"]["total_pairs"] == 4*(15-8)
    assert arms["pooled_eq30_d4"]["training"]["total_pairs"] == 30
    assert arms["local12"]["training"]["total_pairs"] == 12-8
    assert arms["local30"]["training"]["total_pairs"] == 30-8
    assert arms["pooled_d1"]["training"]["center_prefix_s"] == 100
    assert arms["pooled_eq30_d4"]["training"]["center_prefix_s"] == 100
    assert arms["local12"]["training"]["center_prefix_s"] == 12
    assert arms["local20"]["training"]["center_prefix_s"] == 20
    assert arms["hier_d4_local30"]["training"]["center_prefix_s"] == 30
    assert analysis["checks"]["origin_interval_containment"] is True
    assert analysis["checks"]["training_prefix_containment"] is True
    assert analysis["checks"]["target_training_prefix_containment"] is True
    assert analysis["checks"]["center_prefix_containment"] is True
    assert analysis["checks"]["donors_exclude_target"] is True
    assert analysis["checks"]["draws_balanced_each_donor_used_equally"] is True
    assert analysis["checks"]["main_budgets_exact_donor_seconds"] is True
    assert analysis["checks"]["equal_pair_total_exact"] is True
    assert analysis["checks"]["synthetic"]["all_pass"] is True
    assert len(analysis["primary"]["comparisons"]) == 3
    assert all(item["available"] and item["result"]["n"] == 6
               for item in analysis["primary"]["comparisons"])
    assert analysis["primary"]["equal_pair_comparison"]["result"]["n"] == 6


def test_missing_record_is_unavailable_not_imputed():
    protocol, panel, _, _ = _mini_protocol()
    records = _mini_records(protocol["fish"])
    missing = protocol["fish"][3]
    del records[missing]
    analysis = model.run_analysis(records, panel, protocol)
    assert analysis["fold_admission"]["complete"] is False
    assert analysis["fold_admission"]["unavailable"] == {missing: "missing_record"}
    assert analysis["fold_admission"]["scored_fish"] == 5
    assert analysis["rows"][missing]["status"] == "unavailable"
    assert analysis["rows"][missing]["conditions"] == {}
    assert analysis["fold_admission"]["donors"]["fish1"] == 4
    assert analysis["fold_admission"]["required_donors"] == 5
    assert analysis["fold_admission"]["arm_failures"]["fish1"]["pooled_d1@8"] == "incomplete_donor_roster"
    arms = analysis["rows"]["fish1"]["conditions"]["spontaneous"]["horizons"]["8"]["arms"]
    assert "local12" in arms and "persistence" in arms
    assert arms["pooled_d1"] == {"available": False, "reason": "incomplete_donor_roster"}
    assert arms["hier_d1_local12"] == {"available": False, "reason": "incomplete_donor_roster"}
    comparison = analysis["primary"]["comparisons"][0]
    assert comparison["available"] is False and comparison["result"] is None
    # No synthetic fold was inserted for the missing fish.
    assert len(analysis["rows"]) == 6 and analysis["fold_admission"]["imputation"] is False


def test_runner_refuses_an_existing_archive_before_touching_the_cache(tmp_path, monkeypatch):
    protocol, _, _, _ = _mini_protocol()
    protocol["artifacts"]["results"] = "sealed.json"
    output = tmp_path/"sealed.json"
    output.write_text("prior evidence")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "read_protocol", lambda: protocol)
    with pytest.raises(FileExistsError):
        runner.execute(tmp_path/"missing_cache")
    assert output.read_text() == "prior evidence"


def test_runner_refuses_a_missing_cache_before_ingest(tmp_path, monkeypatch):
    protocol, _, _, _ = _mini_protocol()
    protocol["artifacts"]["results"] = "new.json"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "read_protocol", lambda: protocol)
    with pytest.raises(FileNotFoundError):
        runner.execute(tmp_path/"missing_cache")
    assert not (tmp_path/"new.json").exists()

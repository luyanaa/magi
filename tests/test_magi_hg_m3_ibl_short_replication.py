from urllib.request import Request

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract, m3_ibl_short_assay as short
from experiments.magi_hg_round import m3_ibl_short_replication as run, m3_ibl_abc_neural as prior
from experiments.magi_hg_round import m3_ibl_launch as legacy
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def policy():
    return contract.pinned_json(run.PROTOCOL)


def test_fractional_target_uses_exact_half_open_boundaries_and_the_5s_guard_is_one_second():
    times = np.array([200., 200.24999, 200.25, 200.4999, 200.5, 203.9999, 204., 204.9999, 205.])
    labels = np.array([0, 0, 1, 1, 1, 20, 20, 20, 20], dtype=np.uint16)
    bins = short.bin_panel(times, labels, list(range(40)), [200, 380])
    np.testing.assert_array_equal(short.targets(bins, np.array([0])), [[[.4, 0.], [0., .1]]])


def test_consumer_reproduces_m3_v2_at_the_two_locked_horizons_and_passes_raw_prefix():
    cfg, rng = policy(), np.random.default_rng(301)
    dev = contract.pinned_json(cfg["sources"]["development_protocol"])
    spans = [[5, 185], [245, 425], [425, 605]]
    panel = [list(range(25, 45)), list(range(20))]
    ids = sum(panel, [])
    phases, witness = [], {}
    for phase, (a, b) in zip(legacy.PHASES, spans, strict=True):
        t = np.sort(rng.uniform(a, b, 13000))
        c = rng.choice(ids, t.size).astype(np.uint16)
        phases.append({"times": t, "clusters": c, "span": [a, b]})
        witness[phase] = {"source": "fixture", "counts": legacy._region_counts(short.bin_panel(t, c, ids, [a, b]).coarse)}
    v2 = prior.prepare({"windows": spans, "panel": panel, "witness": witness}, {"phases": phases}, dev)
    result = short.evaluate(phases, panel, cfg["assay"])
    for b in (1000, 250):
        _, prediction = prior.neural_predictions(v2, b, 2)
        for h in (500, 5000):
            k = v2.horizons_ms.index(h)
            score = legacy._score(prediction[:, k], v2.targets_eval[:, k])
            assert result["arms"][str(b)][str(h)]["matched_mse_hz2"] == pytest.approx(score["matched_mse_hz2"], abs=1e-12)
            assert result["arms"][str(b)][str(h)]["n_origins"] == 151
    assert all(x["actual_events_held_out"] > 0 and all(v == 0.0 for v in x["prefix_max_abs_difference"].values())
               and all(v > 0.0 for v in x["past_event_positive_control_max_abs_difference"].values()) for x in result["causal_prefix"])


def test_later_eligibility_cannot_hide_an_earlier_unresolved_open_error():
    cfg = policy()
    pool = cfg["candidates_in_order"]
    rows = [{**a, "disposition": "eligible"} for a in pool[:7]]
    rows[0]["disposition"] = "io: transient S3 read failed"
    selected, valid = run.selected_gate({"screened": rows}, cfg)
    assert len(selected) == 6 and not valid
    rows[0]["disposition"] = "intake: passing: missing; wheel_t: ambiguous"
    assert run.selected_gate({"screened": rows}, cfg)[1]
    with pytest.raises(IntakeError, match="frozen prefix"):
        run.selected_gate({"screened": rows[1:]}, cfg)


def test_source_gate_rejects_unlisted_ranges_even_without_a_version_header(tmp_path, monkeypatch):
    cfg = policy()
    base = contract.pinned_json(cfg["sources"]["base"])
    url = base["sources"]["bucket"] + "data/frozen/passingSpikes.table.pqt"
    client = run.IBLClient(tmp_path, base, cfg["transport"], 1, 16, allowed={(url, "bytes=4-6"): '"frozen"'})

    def forbidden(*args, **kw):
        raise AssertionError("Unlisted request was sent")

    monkeypatch.setattr(run.http.client, "HTTPSConnection", forbidden)
    for headers in ({"Range": "bytes=4-6"}, {"Range": "bytes=0-3"}, {"Range": "bytes=4-6", "If-Match": '"changed"'}):
        with pytest.raises(IntakeError, match="outside the committed"):
            with client._open(Request(url, headers=headers)):
                raise AssertionError("Unlisted range reached decoder")
    assert client.request_count == 0
    with pytest.raises(IntakeError, match="sorted event payload"):
        run.metadata_receipts({"transport": {"objects": [{"url": url, "byte_range_half_open": [4, 7], "purpose": "times"}]}})


def test_preregistered_repeat_direction_and_guard_are_separate_from_sign_evidence():
    cfg = policy()
    m = lambda val: {"matched_mse_hz2": val}
    rows = [{"subject": f"mouse-{i}", "engineering_pass": True,
             "assay": {"arms": {"1000": {"500": m(100.), "5000": m(100.)},
                                "250": {"500": m(90. if i < 5 else 101.), "5000": m(111. if i == 0 else 100.)}}}}
            for i in range(6)]
    result = short.verdict(rows, cfg, True)
    assert result["primary_short_repeat_supported"] and not result["technical_5s_guard_pass"]
    assert result["endpoints"]["500"]["descriptive_one_sided_sign_p"] == .109375
    assert result["endpoints"]["5000"]["equal_mouse_mean_relative_gain"] > -.03
    assert result["decision"] == "short_repeat_only_keep_1s_for_5s"
    assert not short.verdict(rows, cfg, False)["primary_short_repeat_supported"]
    assert not short.verdict(rows[:-1], cfg, True)["primary_short_repeat_supported"]

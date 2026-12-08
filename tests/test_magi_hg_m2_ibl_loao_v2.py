"""M2 v2 enrollment uses first feasible clock/behavior pair, never spike values."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.magi_hg_round import m2_ibl_loao_v2 as v2
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def _config():
    return json.loads(v2.PROTOCOL.read_bytes())


def _audit(trials, wheel=True):
    return dict(complete_trials=trials, wheel_coverage_pass=wheel, task_coverage_pass=trials >= 20)


def test_screen_selects_first_eligible_pair_not_most_trials():
    candidates = v2._candidate_windows(_config()["enrollment"], "CSH_ZAD_019")[:4]
    assert candidates[0] == [[2803, 2983], [2983, 3163]]
    assert candidates[1][0][0] == 2833
    cover = {tuple(w): _audit(50) for pair in candidates for w in pair}
    cover[tuple(candidates[0][1])] = _audit(19)
    cover[tuple(candidates[1][0])] = _audit(20)
    cover[tuple(candidates[1][1])] = _audit(20)
    layout = v2.Layout([(2600, 3000), (3001, 3400)], [30, 50], 4)
    attempts, found = v2._select(candidates, cover, [2600, 3400], True, layout, 84)
    assert len(attempts) == 2 and not attempts[0]["eligible"]
    assert found["windows_s_half_open"] == candidates[1]
    assert found["row_groups_per_window"] == [[0, 1], [1]] and found["projected_bytes"] == 84


@pytest.mark.parametrize("case", ["bpod", "wheel", "anchor", "footer", "bytes"])
def test_no_neural_selection_when_a_required_support_gate_fails(case):
    pair = [[2080, 2260], [2260, 2440]]
    groups = [(2000, 2430 if case == "footer" else 2480)]
    layout = v2.Layout(groups, [100], 5)
    cover = {tuple(w): _audit(40, wheel=case != "wheel") for w in pair}
    tested, found = v2._select([pair], cover, [2000, 2439 if case == "anchor" else 2500], case != "bpod",
                              layout, 104 if case == "bytes" else 105)
    assert found is None and len(tested) == 1 and not tested[0]["eligible"]


def test_local_footer_reads_only_footer_and_does_not_require_valid_event_pages(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "events.pqt"
    pq.write_table(pa.table({"times": [1., 2., 3., 4.], "samples": [1, 2, 3, 4], "clusters": [1, 2, 3, 4]}),
                   path, row_group_size=2)
    expected_size = path.stat().st_size
    layout, footer = v2._local_footer(path, expected_size, 65536)
    with path.open("r+b") as file:
        file.seek(4)
        file.write(bytes(expected_size-footer["bytes_read"]))
    again, same = v2._local_footer(path, expected_size, 65536)
    assert layout == again and footer == same
    assert layout.bounds == [(1., 2.), (3., 4.)] and footer["bytes_read"] < expected_size
    with pytest.raises(IntakeError, match="Wrong size"):
        v2._local_footer(path, expected_size + 1, 65536)


def test_split_fails_closed_on_replacement_transport_or_missing_target():
    cfg = _config()
    proto, old = v2._bound_v1(cfg)
    targets = [dict(t, fixed_panel=f["fixed_panel"]) for t, f in zip(proto["targets"], old["folds"], strict=True)]
    records = []
    for pin in targets:
        pair = v2._candidate_windows(cfg["enrollment"], pin["subject"])[0]
        candidate = {"windows_s_half_open": pair, "eligible": True, "behavior_coverage": [_audit(20)]*2,
                     "ap_anchors_cover": True, "projected_bytes": 84, "row_groups_per_window": [[0], [1]]}
        records.append(dict(pin, selected=candidate, candidates=[candidate], bpod={"bpod_pass": True}))
    split = {"schema": v2.SPLIT_SCHEMA, "protocol_sha256": v2.PROTOCOL_SHA256,
             "runner_sha256": v2.temporal._sha(Path(v2.__file__)), "complete": True, "targets": records,
             "local_http_gets": 0, "screen_http_gets": 3, "screen_remote_bytes": 6,
             "screen_remote_objects": [dict(purpose=p, bytes=2) for p in ("header", "trailer", "footer")]}
    assert len(v2._admitted(split, cfg, targets)) == 3
    broken = deepcopy(split)
    replacement = v2._candidate_windows(cfg["enrollment"], "CSH_ZAD_019")[1]
    broken["targets"][2]["selected"]["windows_s_half_open"] = replacement
    with pytest.raises(IntakeError, match="first qualified"):
        v2._admitted(broken, cfg, targets)
    with pytest.raises(IntakeError, match="metadata-only"):
        v2._admitted(dict(split, screen_remote_objects=[{"purpose": "times", "bytes": 6}]), cfg, targets)
    with pytest.raises(IntakeError, match="incomplete"):
        v2._admitted(dict(split, targets=records[:2]), cfg, targets)


def test_execution_rejects_changed_sidecar_coverage():
    phases = [[2080, 2260], [2260, 2440]]
    counts = [_audit(20), _audit(26)]
    bpod = {"bpod_pass": True}
    frozen = {"selected": {"windows_s_half_open": phases, "row_groups_per_window": [[0], [1]], "behavior_coverage": counts},
              "bpod": bpod}
    fold = {"bpod": bpod, "windows": [{**a, "session_s_half_open": w, "row_groups": [i]}
                                      for i, (a, w) in enumerate(zip(counts, phases, strict=True))]}
    v2._verify_recheck(fold, frozen)
    fold["windows"][1]["complete_trials"] += 1
    with pytest.raises(IntakeError, match="coverage.*changed"):
        v2._verify_recheck(fold, frozen)

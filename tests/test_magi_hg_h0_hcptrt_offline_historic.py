"""Exact immutable object matching before accessing older acquisition metadata."""
from experiments.magi_hg_round import h0_hcptrt_offline_historic as historic


def fixture(count):
    base, old, archived = {}, {}, {"sessions": [], "runs": []}
    for i in range(count):
        s = f"ses-{i+1:03}"
        root = f"sub-01/{s}/sub-01_{s}"
        scan = f"{root}_scans.tsv"
        stem = root.replace(f"/{s}/", f"/{s}/func/") + "_task-motor_run-01"
        path = stem + "_bold.nii.gz"
        archived["sessions"].append({"scans_path": scan, "status": "http_404"})
        archived["runs"].append({"subject": "sub-01", "session": s, "task": "motor", "run": 1, "path": path})
        base[scan] = (f"primary_scans_{i}", "120000")
        base[path] = old[path] = (f"common_bold_{i}", "120000")
        old[scan] = (f"old_scans_{i}", "120000")
        old[stem + "_bold.json"] = ("sidecar", "100644")
        old[stem + "_events.tsv"] = ("sidecar", "100644")
    return base, archived, old


def test_known_404_changed_bold_and_missing_scan_reduce_optimistic_support():
    base, archived, old = fixture(7)
    scan, bod = [x["scans_path"] for x in archived["sessions"]], [x["path"] for x in archived["runs"]]
    old[scan[1]] = base[scan[0]]
    del old[scan[2]]
    old[bod[3]] = ("not_same_annex", "120000")
    old[bod[4]] = (base[bod[4]][0], "100644")
    rows, groups, support = historic.screen(base, archived, old)
    assert rows[1]["status"] == "same_blob_as_primary_404_not_retried"
    assert rows[2]["status"] == "no_scans_blob"
    assert rows[3]["identical_raw_bold_blobs"] == rows[4]["identical_raw_bold_blobs"] == 0
    assert list(groups) == [("sub-01", "ses-001"), ("sub-01", "ses-006"), ("sub-01", "ses-007")]
    assert len(support["sub-01", "motor"]) == 3


def test_five_old_sessions_do_not_trigger_lookups(monkeypatch):
    base, archived, old = fixture(5)

    def unexpected(*_, **__):
        raise AssertionError("No table GET authorized below the full-K upper bound")

    monkeypatch.setattr(historic.offline, "_read_session", unexpected)
    result = historic.audit_axis({"revision": "pinned-old-axis"}, base, archived, old, {},
                                 {"history_days_k": [0, 1, 2, 4], "reserved_target_days": 2})
    assert result["max_potential_sessions_for_one_subject_task"] == 5
    assert result["date_tables_attempted"] == [] and result["nominated"] is None

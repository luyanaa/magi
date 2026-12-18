"""No human data access: exact BIDS chronology, support and failure cases."""
from datetime import datetime
import json

import pytest

from experiments.magi_hg_round import h0_hcptrt_offline_longitudinal as h0


def item(session=1, subject="sub-01", task="motor", run=1, events=True):
    ses = f"ses-{session:03}"
    return {"subject": subject, "session": ses, "task": task, "run": run,
            "path": f"{subject}/{ses}/func/{subject}_{ses}_task-{task}_run-{run:02}_bold.nii.gz",
            "listed_bold_sidecar": True, "listed_events": events}


def test_exact_rows_reject_other_filename_duplicate_time_only_and_impossible_date():
    raw = b"\xef\xbb\xbffilename\tacq_time\nfunc/a.nii.gz\t2030-01-05T14:00:00\nfunc/b.nii.gz\t05:15:00\n" \
          b"func/c.nii.gz\t2030-02-30T00:00:00\nfunc/d.nii.gz\t2030-01-07T14:00:00\n" \
          b"func/d.nii.gz\t2030-01-07T14:00:00\n./func/e.nii.gz\t2030-01-08T00:00:00\n"
    result = h0.scan_rows(raw, {f"func/{v}.nii.gz" for v in "abcde"})
    assert [v[0] for v in result.values()] == ["exact_dated_row", "time_only", "missing_or_invalid_full_time",
                                              "duplicate_exact_row", "no_exact_row"]
    assert result["func/a.nii.gz"][1] == datetime(2030, 1, 5, 14)
    with pytest.raises(ValueError, match="ambiguous"):
        h0.scan_rows(b"filename\tacq_time\tacq_time\n", {"a"})
    with pytest.raises(ValueError, match="width"):
        h0.scan_rows(b"filename\tacq_time\na\n", {"a"})


def test_cohort_uses_true_days_not_session_order_same_day_or_missing_events():
    entries = [(item(i), "exact_dated_row", datetime(2030, 1, 9-i, 13)) for i in range(1, 8)]
    entries += [(item(8), "exact_dated_row", datetime(2030, 1, 8, 17)),
                (item(9, events=False), "exact_dated_row", datetime(2030, 1, 9, 10)),
                (item(10, run=2), "exact_dated_row", datetime(2030, 1, 10, 10)),
                (item(11), "http_404", None)]
    redacted = h0.redact_days(entries)
    support, cohort = h0.choose_cohort(redacted, [0, 1, 2, 4], 2)
    assert support[0]["distinct_date_sessions"] == 7
    assert [v["session"] for v in cohort["history"]] == ["ses-006", "ses-005", "ses-004", "ses-003"]
    assert [v["session"] for v in cohort["targets"]] == ["ses-002", "ses-001"]
    assert "2030" not in json.dumps(redacted)


def test_cohort_never_merges_time_axes_or_replaces_full_k_with_partial():
    dates = [f"2030-01-0{i}T13:00:00" + ("+09:00" if i % 2 else "") for i in range(1, 7)]
    redacted = h0.redact_days([(item(i), "exact_dated_row", datetime.fromisoformat(d)) for i, d in enumerate(dates, 1)])
    support, chosen = h0.choose_cohort(redacted, [0, 1, 2, 4], 2)
    assert support[0]["mixed_axis"] and chosen is None
    naive = h0.redact_days([(item(i), "exact_dated_row", datetime(2030, 1, i)) for i in range(1, 5)])
    support, chosen = h0.choose_cohort(naive, [0, 1, 2, 4], 2)
    assert support[0]["metadata_support_by_k"] == {"0": True, "1": True, "2": True, "4": False}
    assert chosen is None


def test_roster_fails_closed_on_unknown_subject_duplicate_or_missing_bold():
    cfg = {"public_subjects": ["sub-01"], "expected_subject_sessions": 2, "expected_canonical_bold_runs": 2}
    assert list(h0.roster({"runs": [item(2), item()]}, cfg)) == [("sub-01", "ses-001"), ("sub-01", "ses-002")]
    for runs in ([item(subject="sub-04"), item(2)], [item(), item()], [item(2)]):
        with pytest.raises(ValueError):
            h0.roster({"runs": runs}, cfg)


@pytest.mark.parametrize("http,status", [(404, "http_404"), (429, "non_404_transport_or_integrity"),
                                          (200, "scans_table_read")])
def test_reader_only_requests_exact_scans_not_bold_and_records_failures(http, status):
    target = item()

    class FakeReader:
        def __init__(self, limits):
            assert limits == {"max_gets": 3}
            self.ledger = []

        def metadata_file(self, source, path):
            assert source == {"revision": "fixed"}
            assert path == "sub-01/ses-001/sub-01_ses-001_scans.tsv"
            self.gets += 1
            self.ledger.append({"status": http})
            if http != 200:
                raise h0.prior.HttpMiss(http)
            return f"filename\tacq_time\nfunc/{target['path'].split('/')[-1]}\t2030-01-08T12:00:00\n".encode()

    record, rows = h0._read_session({"revision": "fixed"}, {"max_gets": 3},
                                   (("sub-01", "ses-001"), [target]), reader=FakeReader)
    assert record["gets"] == 1 and record["status"] == status
    assert h0.redact_days(rows)[0]["chronology_status"] == ("exact_dated_row" if http == 200 else status)
    assert "2030" not in json.dumps(record)

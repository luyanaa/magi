from datetime import datetime
from pathlib import PurePosixPath

import pytest

from experiments.magi_hg_round import h0_hcptrt_admission_evidence as audit


PAIR = [{"session": "ses-001", "path": "sub-01/ses-001/func/sub-01_ses-001_task-motor_run-01_bold.nii.gz",
         "bytes": 123, "sha256": "a" * 64},
        {"session": "ses-002", "path": "sub-01/ses-002/func/sub-01_ses-002_task-motor_run-01_bold.nii.gz",
         "bytes": 124, "sha256": "b" * 64}]


def test_an_alternate_release_cannot_return_either_run_date_until_both_raw_ids_match():
    class Reader:
        def git(self, source, path):
            if path == PAIR[0]["path"]:
                key = "SHA256E-s123--" + "a" * 64 + ".nii.gz"
            elif path == PAIR[1]["path"]:
                key = "SHA256E-s124--" + "c" * 64 + ".nii.gz"
            else:
                raise AssertionError("Historical axis read outside the nominations")
            return f"../../.git/annex/objects/aa/bb/{key}/{key}".encode()

        def metadata_file(self, source, path):
            raise AssertionError("Timestamp metadata opened before the second object matched")

    axis = audit.historical_axis(Reader(), {}, PAIR)
    assert not axis["decision"]["pass"] and not axis["date_rows_attempted"]
    assert [r["same_raw_bold_object"] for r in axis["bindings"]] == [True, False]


def axis(tag, dates):
    return {"tag": tag, "runs": [{"exact_timestamp_row": t is not None} for t in dates],
            "decision": audit.prior.chronology([datetime.fromisoformat(x) if x else None for x in dates])}


def test_disjoint_time_rows_do_not_establish_cross_day_and_complete_axes_must_agree():
    a = "1803-02-01T08:08:00"
    b = "1803-02-02T10:00:00"
    c = "1803-02-01T10:00:00"
    assert not audit.decide_days([axis("a", (a, None)), axis("b", (None, b))])["pass"]
    assert audit.decide_days([axis("a", (a, b)), axis("b", (a, c))])["reason"] == "complete_released_axes_disagree"
    assert audit.decide_days([axis("a", (a, b)), axis("b", (None, c))])["release_axis_day_difference"] == 1


@pytest.mark.parametrize("path", ["func/sub-01_ses-001_task-motor_run-02_bold.nii.gz",
                                  "bids::sub-01/ses-002/func/sub-01_ses-001_task-motor_run-01_bold.nii.gz"])
def test_fieldmap_file_association_does_not_match_by_bare_basename_or_task(path):
    target = PAIR[0]["path"]
    assert audit.association(target, {}, {"IntendedFor": path}) is None
    assert audit.association(target, {}, {"IntendedFor": [f"bids::{target}"]}) == "exact_IntendedFor"
    assert audit.association(target, {"B0FieldSource": "pepolar_A"}, {"B0FieldIdentifier": ["pepolar_A"]}) == "exact_B0_field_source"


def test_acquisition_timestamps_are_not_a_receiver_clock_even_with_every_frame():
    f = audit.timing_fields({"RepetitionTime": 1.49, "VolumeTiming": [0, 1.49, 2.98],
                             "AcquisitionDateTime": "never write this value"}, 3, 1.49)
    assert f == {"tr_matches_frozen_header": True, "slice_timing_entries": 0,
                 "volume_acquisition_onsets_present": True, "volume_acquisition_onsets_valid": True,
                 "scan_time_field_present": True}
    assert not audit.timing_fields({"VolumeTiming": [0, 0, 1]}, 3, 1.49)["volume_acquisition_onsets_valid"]


def test_known_unavailable_metadata_remains_distinct_and_image_requests_are_blocked():
    url = "https://sftp.conp.ca/users/cneuromod/missing.tsv"
    reader = audit.MetadataReader({}, {"transport": {"receipts": [{"status": 404, "url": url}]}})
    with pytest.raises(audit.prior.HttpMiss) as err:
        reader.get(url, 128)
    assert err.value.status == 404
    assert reader.inherited_misses == {url}
    with pytest.raises(audit.prior.AuditError, match="No annex image"):
        reader.get("https://sftp.conp.ca/users/cneuromod/brain.nii.gz", 128)
    assert reader.gets == reader.bytes == 0


def test_fieldmap_scanner_order_is_only_a_comparison_of_bound_run_starts():
    target = PurePosixPath(PAIR[0]["path"])

    class Scans:
        def metadata_file(self, raw, path):
            if path.endswith("_scans.json"):
                return b'{"acq_time":{"Description":"Acquisition started on the released axis"}}'
            return (f"filename\tacq_time\nfunc/{target.name}\t1803-02-01T08:08:00\n"
                    "fmap/earlier_epi.nii.gz\t1803-02-01T08:03:00\n"
                    "fmap/later_epi.nii.gz\t1803-02-01T08:09:00\n"
                    "fmap/wrong_axis_epi.nii.gz\t1803-02-01T08:01:00Z\n").encode()

    rows = [{"name": f"{which}_epi.json", "acquisition_start_before_bold": None}
            for which in ("earlier", "later", "wrong_axis", "missing")]
    audit.fieldmap_order(Scans(), {}, target, rows)
    assert [r["acquisition_start_before_bold"] for r in rows] == [True, False, None, None]
    assert rows[2]["acquisition_order_issue"] == {"state": "unaligned_acquisition_offsets"}
    assert rows[3]["acquisition_order_issue"]["state"] == "inadmissible"

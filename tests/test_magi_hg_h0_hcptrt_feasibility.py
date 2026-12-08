from datetime import datetime, timezone
import gzip
from io import BytesIO

import nibabel as nib
import numpy as np
import pytest

from experiments.magi_hg_round import h0_hcptrt_feasibility as h0
from experiments.magi_hg_round import h0_hcptrt_projection as roi
from experiments.magi_hg_round.launch_contract import pinned_json


@pytest.fixture
def cfg():
    return pinned_json(h0.PROTOCOL)


def test_chronology_uses_exact_run_not_another_file_or_session_number():
    raw = b"filename\tacq_time\nfunc/b.nii.gz\t2024-09-21T09:00:00\nfunc/a.nii.gz\t2024-09-13T10:00:00\n"
    chosen = h0.locked_time(raw, "func/a.nii.gz")
    later = h0.locked_time(raw, "func/b.nii.gz")
    gap = h0.chronology([chosen, later])
    assert gap["pass"] and gap["release_axis_day_difference"] == 8
    assert not h0.chronology([later, chosen])["pass"]
    assert not h0.chronology([chosen, datetime(2024, 9, 13, 17)])["pass"]
    assert not h0.chronology([None, later])["pass"]
    assert not h0.chronology([chosen, later.replace(tzinfo=timezone.utc)])["pass"]


@pytest.mark.parametrize("times", [b"10:22:11", b"n/a", b"2024-02-31T12:00:00",
                                   b"2024-04-01T12:00:00\nfunc/a.nii.gz\t2024-04-02T12:00:00"])
def test_bad_or_ambiguous_acquisition_time_does_not_leak_into_receipt(times):
    table = b"filename\tacq_time\nfunc/a.nii.gz\t" + times
    with pytest.raises(roi.AuditError) as error:
        h0.locked_time(table, "func/a.nii.gz")
    assert times.decode() not in str(error.value)


def test_static_public_container_requires_a_valid_annex_link():
    name = "MD5E-s77904--4eaf4c144a8ccae1b9000c4368d977bd.nii.gz"
    key = h0.AnnexKey.parse(f"../../.git/annex/objects/w6/w4/{name}/{name}".encode())
    first, second = list(key.urls("https://sftp.conp.ca/prefix/"))
    assert key.bytes == 77904 and key.algorithm == "md5"
    assert first.endswith(f"/{name}/{name}") and "/w6/w4/" in second
    with pytest.raises(roi.AuditError):
        h0.AnnexKey.parse(f"../../.git/annex/objects/w6/w4/{name}/different".encode())


def test_native_millisecond_header_and_tolerance_checks(tmp_path, cfg):
    image = nib.Nifti1Image(np.ones((3, 5, 7, 44), dtype=np.int16), np.eye(4))
    image.header.set_xyzt_units("mm", "msec")
    image.header.set_zooms((1, 1, 1, 800.0))
    full = tmp_path / "native.nii.gz"
    nib.save(image, full)
    clock = roi.native_header(full.read_bytes(), cfg["transport"])
    assert clock["frames"] == 44 and clock["tr_s"] == .8
    assert clock["frame_coverage_s"] == pytest.approx(35.2)
    rows = [{"session": f"ses-{i}", "derivative_header": dict(clock), "native_header": clock,
             "raw_sidecar": {"RepetitionTime": .8, "PhaseEncodingDirection": "j-"}} for i in (1, 2)]
    tolerance = cfg["checks"]["clocks"]["max_abs_tr_difference_s"]
    assert h0.clock_match(rows, tolerance)["pass"]
    rows[1]["raw_sidecar"]["PhaseEncodingDirection"] = "j"
    rows[0]["derivative_header"]["frames"] -= 1
    assert len(h0.clock_match(rows, tolerance)["issues"]) == 2
    with pytest.raises(roi.AuditError, match="NIfTI header"):
        roi.native_header(gzip.compress(b"short"), cfg["transport"])


def setup_atlas(cfg):
    spec = cfg["checks"]["projection"]
    # A geometry whose LR flip is analytically verifiable, with 12 voxels per label.
    atlas_labels = np.repeat(np.arange(101, dtype=np.int16)[:, None, None], 4, axis=1)
    atlas_labels = np.repeat(atlas_labels, 3, axis=2)
    atlas = nib.Nifti1Image(atlas_labels, np.eye(4))
    flipped = np.eye(4)
    flipped[0, 0], flipped[0, 3] = -1, atlas.shape[0] - 1
    flipped_image = nib.Nifti1Image(np.zeros(atlas.shape, np.int16), flipped)
    return spec, atlas_labels, roi.build_readout(atlas, flipped_image, spec)


def test_nearest_neighbor_affine_and_per_frame_support(cfg):
    _, labels, readout = setup_atlas(cfg)
    frame = np.flip(labels + 1., axis=0)
    np.testing.assert_array_equal(readout.project(frame), np.arange(2, 102))
    frame[0] = np.nan
    got = readout.project(frame)
    assert np.isnan(got[-1])
    np.testing.assert_array_equal(got[:-1], np.arange(2, 101))
    assert roi.longest_true_run([1, 1, 1, 0, 1, 0, 1, 1]) == 3
    assert roi.longest_true_run([]) == 0


def test_prefix_and_undelivered_volume_invariance(cfg):
    spec, labels, readout = setup_atlas(cfg)
    def frame_at(i):
        return np.flip(labels + 1. + i, axis=0)
    witness = roi.prefix_audit(frame_at, readout, spec, 32)
    assert witness["pass"]
    assert [x["finite_parcel_values_in_prefix"] for x in witness["tests"]] == [300, 1500]
    assert [x["max_absolute_difference"] for x in witness["tests"]] == [0., 0.]
    seen = []
    def using_only_available(i):
        seen.append(i)
        return frame_at(i)
    projected = roi.series(using_only_available, readout, np.array([True, False, True]))
    assert seen == [0, 2]
    assert np.isnan(projected[1]).all() and projected[2, 0] == 4


class FakeBody(BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


def fake_transport(monkeypatch, response):
    class FakeConnection:
        def __init__(self, *_args, **_kwargs): pass
        def request(self, method, path, headers):
            assert method == "GET"
            assert "Cookie" not in headers and "Authorization" not in headers
        def getresponse(self): return response
        def close(self): pass
    monkeypatch.setattr(h0.http.client, "HTTPSConnection", FakeConnection)


def test_native_range_refuses_the_whole_source_without_reading_it(monkeypatch, cfg):
    body = FakeBody(b"full", 200, {"Content-Length": "4"})
    fake_transport(monkeypatch, body)
    client = h0.PublicReader(cfg["transport"])
    with pytest.raises(h0.HttpMiss) as error:
        client.get("https://sftp.conp.ca/anchor", 2, size=2, first_bytes_of=4)
    assert error.value.status == 200 and client.ledger[0]["received_bytes"] == 0


def test_transport_requires_the_locked_object_digest(monkeypatch, cfg, tmp_path):
    body = FakeBody(b"bad!", 200, {"Content-Length": "4"})
    fake_transport(monkeypatch, body)
    client = h0.PublicReader(cfg["transport"])
    with pytest.raises(roi.AuditError, match="digest mismatch"):
        client.get("https://sftp.conp.ca/anchor", 4, size=4, dest=tmp_path / "data",
                   expected=("sha256", "a" * 64))
    assert client.ledger[0]["received_bytes"] == 4 and "object_digest_verified" not in client.ledger[0]

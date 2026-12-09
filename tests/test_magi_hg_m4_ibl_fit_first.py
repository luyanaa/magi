"""Real Parquet byte extents, mocked read-only S3, and no holdout decoding."""
from contextlib import contextmanager
from dataclasses import asdict
from io import BytesIO
import re
from urllib.request import Request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.magi_hg_round import m4_ibl_fit_first as m4


LIMITS = {"max_sorted_range_bytes": 65536, "max_sort_logical_object_bytes": 65536, "max_footer_bytes": 65536,
          "max_projected_bytes_per_target": 65536, "max_projected_row_groups_per_target": 4,
          "socket_timeout_s": 1, "max_fit_gets_per_mouse": 20}
PHASES = [[1, 4], [8, 12], [12, 14]]


def test_single_whole_session_group_never_qualifies_by_logical_clipping():
    layout = m4.layout_api.Layout([(0., 20.)], [400], 12)
    fit, audit = m4.projections(layout, [PHASES], LIMITS)
    assert not fit and audit["otherwise_projectable"] == 1
    assert audit["fit_groups_cross_fit_stop"] == audit["fit_groups_share_calibration_or_evaluation"] == 1


def test_half_open_fit_stop_rejects_even_an_embargo_only_spike():
    geometry = [(0., 4.), (4.1, 7.), (8., 11.), (12., 15.)]
    for outside in (4., 4.05):
        bounds = [(0., outside), *geometry[1:]]
        fit, audit = m4.projections(m4.layout_api.Layout(bounds, [100] * 4, 12), [PHASES], LIMITS)
        assert not fit and audit["fit_groups_cross_fit_stop"] == 1
        assert audit["fit_groups_share_calibration_or_evaluation"] == 0
    bounds = [(0., 3.99), *geometry[1:]]
    fit, _ = m4.projections(m4.layout_api.Layout(bounds, [100] * 4, 12), [PHASES], LIMITS)
    assert fit[0]["row_groups_per_window"] == [[0], [2], [3]]


@pytest.fixture
def source():
    output = pa.BufferOutputStream()
    counts = [5, 10, 10, 20, *([99] * 12)]
    pq.write_table(pa.table({"times": pa.array(np.arange(16, dtype=np.float64)),
                             "samples": pa.array(np.arange(16, dtype=np.uint64) * 10),
                             "clusters": pa.array(counts, type=pa.uint16())}), output, row_group_size=4)
    raw = output.getvalue().to_pybytes()
    asset = m4.src.Asset("registered/alf/passingSpikes.table.pqt", len(raw), '"frozen"')
    opened = []

    class MemoryClient:
        def __init__(self, directory=None, base=None, limits=None, gets=None, sizes=None, *, allowed=None):
            self.bucket = "https://official.invalid/"
            self.allowed = allowed
            self.ledger, self.opens = [], []
            self.request_count = self.bytes_received = 0

        @contextmanager
        def _open(self, request):
            headers = {k.lower(): v for k, v in request.header_items()}
            url, extent = request.full_url, headers["range"]
            assert url == self.bucket + asset.key and headers["if-match"] == asset.etag
            if self.allowed is not None:
                assert self.allowed.get((url, extent)) == asset.etag
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", extent)
            left, right = map(int, match.groups())
            opened.append((left, right + 1))
            self.request_count += 1
            self.opens.append({"url": url, "range": extent, "status": 206})
            data = BytesIO(raw[left:right + 1])
            data.headers = {"ETag": asset.etag, "Content-Range": f"bytes {left}-{right}/{len(raw)}"}
            data.status = 206
            data.geturl = lambda: url
            with data:
                yield data

        def _read(self, stream, length):
            body = stream.read()
            assert len(body) == length
            self.bytes_received += len(body)
            yield body

    return asset, MemoryClient, opened


def test_footer_probe_never_opens_numerical_rows(source):
    asset, client, opened = source
    remote = client()
    view = m4.FooterProbe(remote, asset, BytesIO(), LIMITS)
    assert [receipt["purpose"] for receipt in remote.ledger] == ["header", "trailer", "footer"]
    assert opened == [tuple(receipt["byte_range_half_open"]) for receipt in remote.ledger]
    assert len(m4._metadata_view(view, m4.layout_api._layout(view.metadata, view.received))) == 4
    with pytest.raises(m4.src.IntakeError, match="metadata only"):
        view._fetch(*view.groups[0]["times"], purpose="times", group=0)
    assert len(opened) == 3


def test_fit_worker_reads_only_certified_train_groups_and_discards_padding(source, monkeypatch, tmp_path):
    asset, client, opened = source
    screen = client()
    view = m4.FooterProbe(screen, asset, BytesIO(), LIMITS)
    layout = m4.layout_api._layout(view.metadata, view.received)
    allowed, _ = m4.projections(layout, [PHASES], LIMITS)
    plan = allowed[0]
    plan["planned_ranges"] = m4.screening._planned_ranges(view, plan["row_groups_per_window"])
    selected = {"sorted_asset": asdict(asset), "selected": plan, "ap_anchor_span_s": [0., 15.],
                "qualified_units": {"Isocortex": [5, 10], "TH": [20]},
                "footer": {"sha256": view.footer_sha256, "upper_bytes": view.upper_bytes,
                           "metadata_bytes": view.metadata_bytes}}
    parent = {"enrollment": {"regions": ["Isocortex", "TH"], "units_per_region": 1, "fit_min_spikes_per_unit": 1}}
    base = {"sources": {"bucket": screen.bucket}, "clock_gate": {"ap_map_checks": 3, "min_ap_map_checks": 3,
            "max_ap_map_p99_error_s": 1e-6, "max_ap_map_worst_s": 1e-6}}
    meta, sync = tmp_path / "probe.meta", tmp_path / "clock.npy"
    meta.write_text("imSampRate=10\n", encoding="utf-8")
    np.save(sync, [[0., 0.], [15., 15.]])
    monkeypatch.setattr(m4.ingress, "IBLClient", client)
    monkeypatch.setattr(m4.replay, "_clock_recheck", lambda *_: None)
    fit = {}
    opened.clear()
    m4._fit_only(selected, base, parent, LIMITS, screen.ledger, tmp_path, {"ap_meta": meta, "sync": sync}, fit)
    assert fit["panel"] == [[10], [20]]
    assert fit["decoded_spike_rows"] == 4 and fit["counted_half_open_fit_rows"] == 3
    assert fit["decoded_at_or_after_fit_stop"] == 0 and fit["discarded_earlier_rows"] == 1
    assert opened[3:] == [view.groups[0][key] for key in m4.temporal.SORT_FIELDS]
    assert all(view.groups[g][col] not in opened for g in (1, 2, 3) for col in m4.temporal.SORT_FIELDS)
    # A declared interval across a row-group seam cannot expand the capability.
    selected["selected"] = {**plan, "windows_s_half_open": [[1, 4.1], PHASES[1], PHASES[2]]}
    opened.clear()
    with pytest.raises(m4.src.IntakeError, match="certificate does not replay"):
        m4._fit_only(selected, base, parent, LIMITS, screen.ledger, tmp_path, {"ap_meta": meta, "sync": sync}, {})
    assert len(opened) == 3


def test_range_capabilities_reject_overlap_and_future_request(tmp_path):
    with pytest.raises(m4.src.IntakeError, match="overlapping"):
        m4._capabilities("https://official.invalid/p", '"frozen"', [[80, 101], [100, 120]])
    url = "https://official.invalid/p"
    allowed = m4._capabilities(url, '"frozen"', [[80, 101]])
    client = m4.ingress.IBLClient(tmp_path, {"sources": {"bucket": "https://official.invalid/"}, "budget": {}},
                                 LIMITS, 3, 500, allowed=allowed)
    with pytest.raises(m4.src.IntakeError, match="outside the committed"):
        with client._open(Request(url, headers={"Range": "bytes=120-140", "If-Match": '"frozen"'})):
            pytest.fail("A forbidden range was opened")
    assert client.request_count == 0


def test_training_admission_never_scores_a_partial_cohort_or_opens_holdout():
    accepted = [{"subject": str(k), "status": "fit_admitted"} for k in range(6)]
    for count, status in ((5, "unscored_incomplete_fit_admission"), (6, "ready_to_lock_outcome_split")):
        result = m4.decision(accepted[:count], 6)
        assert result["status"] == status and result["prediction_scores"] is None
        assert not result["outcome_split_created"] and not result["calibration_or_test_capability_granted"]

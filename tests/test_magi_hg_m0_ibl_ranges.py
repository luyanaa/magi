"""Check the bounded reader against the same complete sorted-clock contract."""
from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from experiments.magi_hg_round import m0_ibl as v1
from experiments.magi_hg_round.m0_ibl_ranges import SpikeProjection
from experiments.magi_hg_round.m0_ibl_sources import Asset, IntakeError, PublicSources


class _RangeSource(PublicSources):
    def __init__(self, tmp_path, data, failure=None):
        super().__init__(tmp_path, "https://test.invalid/", {"max_total_bytes": len(data)})
        self.asset_metadata = Asset("released.pqt", len(data), '"immutable"')
        self.data, self.failure = data, failure

    def _open(self, req):
        a, b = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        assert req.get_header("If-match") == self.asset_metadata.etag
        body = self.data[a:b+1]
        stream = BytesIO(body[:-1] if self.failure == "truncated" else body)
        stream.status = 200 if self.failure == "full" else 206
        stream.headers = {"ETag": '"other"' if self.failure == "etag" else self.asset_metadata.etag,
                          "Content-Range": f"bytes {a}-{b}/{len(self.data)}"}
        stream.geturl = lambda: req.full_url
        return stream


@pytest.fixture
def published():
    samples = np.arange(7200, dtype=np.uint64) * 300
    times = samples / 30000 + 1.25
    ids = (np.arange(len(samples)) % 9).astype(np.uint16)
    f = BytesIO()
    pq.write_table(pa.table({"times": times, "samples": samples, "unused": np.arange(len(samples)), "clusters": ids}),
                   f, row_group_size=1200)
    data = f.getvalue()
    footer = int.from_bytes(data[-8:-4], "little") + 8
    metadata = pq.read_metadata(pa.BufferReader(data))
    upper = 4 + footer
    for group in range(metadata.num_row_groups):
        for col in range(metadata.num_columns):
            chunk = metadata.row_group(group).column(col)
            if chunk.path_in_schema != "unused":
                upper += chunk.total_compressed_size
    return data, times, samples, ids, hashlib.sha256(data[-footer:]).hexdigest(), upper


def test_projection_keeps_the_full_clock_gate_but_downloads_ids_only_for_window(tmp_path, published):
    data, t, samples, ids, sha, upper = published
    client = _RangeSource(tmp_path, data)
    with (tmp_path / "projected").open("w+b") as file:
        view = SpikeProjection(client, client.asset_metadata, file,
                               {"max_sorted_range_bytes": upper, "max_footer_bytes": 65536}, sha, upper)
        pt, ps = view.read_clocks()
        np.testing.assert_array_equal(pt, t)
        np.testing.assert_array_equal(ps, samples)
        anchor = np.array([[0., 1.25], [70., 71.25]])
        gate = v1.load_protocol()["clock_gate"]
        assert v1._ap_alignment(pt, ps, 30000, anchor, gate) == v1._ap_alignment(t, samples, 30000, anchor, gate)
        # The upper endpoint is the first record in the next group and must not fetch it.
        np.testing.assert_array_equal(view.read_clusters(1198, 3600), ids[1198:3600])
        assert {e["row_group"] for e in client.ledger if e["purpose"] == "clusters"} == {0, 1, 2}
        assert {e["purpose"] for e in client.ledger} == {"header", "trailer", "footer", "times", "samples", "clusters"}
        assert view.received == client.bytes_received < upper < len(data)
        with pytest.raises(IntakeError, match="No valid sorted spike rows"):
            view.read_clusters(3600, 3600)


@pytest.mark.parametrize("failure", ["full", "etag", "truncated"])
def test_rejects_full_response_different_etag_and_short_body(tmp_path, published, failure):
    data, *_, sha, upper = published
    client = _RangeSource(tmp_path, data, failure=failure)
    with (tmp_path / "projected").open("w+b") as file, pytest.raises(IntakeError, match="Range GET"):
        SpikeProjection(client, client.asset_metadata, file,
                        {"max_sorted_range_bytes": upper, "max_footer_bytes": 65536}, sha, upper)
    assert not client.ledger


@pytest.mark.parametrize("wrong_hash", [False, True])
def test_budget_or_footer_drift_never_reads_a_spike_row(tmp_path, published, wrong_hash):
    data, *_, sha, upper = published
    client = _RangeSource(tmp_path, data)
    limit = upper if wrong_hash else upper - 1
    if wrong_hash:
        sha = "0" * 64
    with (tmp_path / "projected").open("w+b") as file, pytest.raises(IntakeError, match="footer SHA|byte ceiling"):
        SpikeProjection(client, client.asset_metadata, file,
                        {"max_sorted_range_bytes": limit, "max_footer_bytes": 65536}, sha, upper)
    assert {e["purpose"] for e in client.ledger} == {"header", "trailer", "footer"}
